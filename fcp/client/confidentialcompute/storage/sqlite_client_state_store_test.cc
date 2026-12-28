/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "fcp/client/confidentialcompute/storage/sqlite_client_state_store.h"

#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "fcp/client/confidentialcompute/storage/client_state_store.h"
#include "fcp/client/confidentialcompute/storage/privacy_id_seed.h"
#include "fcp/client/confidentialcompute/storage/sqlite_test_util.h"
#include "fcp/client/confidentialcompute/storage/sqlite_util.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/client/diagnostics/test_diagnostic_loggers.h"
#include "fcp/testing/testing.h"
#include "sqlite3.h"

namespace fcp::client::confidentialcompute {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::fcp::client::confidentialcompute::internal::CountRows;
using ::fcp::client::confidentialcompute::internal::Exec;
using ::fcp::client::confidentialcompute::internal::GetOrCreatePrivacyIdSeed;
using ::fcp::client::confidentialcompute::internal::kPrivacyIdSeedSize;
using ::fcp::client::confidentialcompute::internal::kSqliteBusyTimeout;
using ::fcp::client::confidentialcompute::internal::OpenInMemory;
using ::fcp::client::confidentialcompute::internal::OpenSqliteForTest;
using ::fcp::client::confidentialcompute::internal::PrepareStatement;
using ::fcp::client::confidentialcompute::internal::ScopedSqlite;
using ::fcp::client::confidentialcompute::internal::ScopedSqliteStmt;
using ::fcp::client::confidentialcompute::internal::TransactionOpen;
using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::NoDiagnostics;
using ::fcp::client::diagnostics::RecordingDiagnosticLogger;
using ::testing::_;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Optional;

// A binary seed, with a NUL byte.
const std::string& SampleSeed() {
  static const std::string* const kSeed = new std::string("se\0ed", 5);
  return *kSeed;
}

// Returns the store's current state, read without writing.
absl::StatusOr<ClientState> ReadState(ClientStateStore& store) {
  return store.Read();
}

// Writes a state with the sample seed.
absl::StatusOr<ClientState> WriteSampleState(ClientStateStore& store) {
  return store.Update(
      [](ClientState& state) { state.privacy_id_seed = SampleSeed(); },
      NoDiagnostics());
}

// Returns the SQLite type of the stored seed, e.g. "blob" or "text", or "" if
// there's no row for it.
std::string StoredSeedType(sqlite3* db) {
  absl::StatusOr<ScopedSqliteStmt> stmt = PrepareStatement(
      db,
      "SELECT typeof(value) FROM client_state WHERE key = 'privacy_id_seed';");
  if (!stmt.ok() || sqlite3_step(stmt->get()) != SQLITE_ROW) {
    return "";
  }
  return reinterpret_cast<const char*>(sqlite3_column_text(stmt->get(), 0));
}

// Returns a path in the test's temporary directory.
std::string TempPath(absl::string_view name) {
  return absl::StrCat(testing::TempDir(), "/", name);
}

// Makes every write to the store's table fail.
void FailAllWrites(sqlite3* db) {
  for (absl::string_view event : {"INSERT", "UPDATE", "DELETE"}) {
    Exec(db, absl::StrCat("CREATE TRIGGER fail_", event, " BEFORE ", event,
                          " ON client_state BEGIN SELECT RAISE(ABORT, "
                          "'injected failure'); END;"));
  }
}

// Undoes FailAllWrites().
void AllowWrites(sqlite3* db) {
  for (absl::string_view event : {"INSERT", "UPDATE", "DELETE"}) {
    Exec(db, absl::StrCat("DROP TRIGGER fail_", event, ";"));
  }
}

TEST(SqliteClientStateStoreTest, NewStoreIsEmpty) {
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> store,
                           SqliteClientStateStore::Create(":memory:"));
  FCP_ASSERT_OK_AND_ASSIGN(ClientState state, ReadState(*store));
  EXPECT_EQ(state.privacy_id_seed, std::nullopt);
}

TEST(SqliteClientStateStoreTest, RoundTripsThePrivacyIdSeed) {
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> store,
                           SqliteClientStateStore::Create(":memory:"));
  FCP_ASSERT_OK_AND_ASSIGN(ClientState written, WriteSampleState(*store));
  EXPECT_THAT(written.privacy_id_seed, Optional(SampleSeed()));
  FCP_ASSERT_OK_AND_ASSIGN(ClientState state, ReadState(*store));
  EXPECT_THAT(state.privacy_id_seed, Optional(SampleSeed()));

  ASSERT_THAT(
      store->Update([](ClientState& state) { state.privacy_id_seed.reset(); },
                    NoDiagnostics()),
      IsOk());
  FCP_ASSERT_OK_AND_ASSIGN(state, ReadState(*store));
  EXPECT_EQ(state.privacy_id_seed, std::nullopt);
}

TEST(SqliteClientStateStoreTest, PersistsAcrossReopeningWithTheSameSchema) {
  const std::string path = TempPath("state.db");
  std::string seed;
  {
    FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> store,
                             SqliteClientStateStore::Create(path));
    FCP_ASSERT_OK_AND_ASSIGN(seed,
                             GetOrCreatePrivacyIdSeed(*store, NoDiagnostics()));
  }

  // Creating the schema again leaves the existing table and row alone.
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> reopened,
                           SqliteClientStateStore::Create(path));
  EXPECT_THAT(GetOrCreatePrivacyIdSeed(*reopened, NoDiagnostics()),
              IsOkAndHolds(seed));
}

TEST(SqliteClientStateStoreTest, CreateFailsForAnUnopenablePath) {
  EXPECT_THAT(SqliteClientStateStore::Create("/nonexistent/directory/state.db"),
              StatusIs(absl::StatusCode::kInternal));
}

TEST(SqliteClientStateStoreTest, ReadWritesNothing) {
  ScopedSqlite db = OpenInMemory();
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> store,
                           SqliteClientStateStore::Create(db.get()));
  Exec(db.get(),
       "INSERT INTO client_state (key, value) "
       "VALUES ('privacy_id_seed', 'not a blob');");
  FailAllWrites(db.get());

  // The corrupt seed reads as unset, but isn't replaced.
  FCP_ASSERT_OK_AND_ASSIGN(ClientState state, store->Read());
  EXPECT_EQ(state.privacy_id_seed, std::nullopt);
  EXPECT_FALSE(TransactionOpen(db.get()));
  EXPECT_EQ(StoredSeedType(db.get()), "text");
}

TEST(SqliteClientStateStoreTest, UpdateAlwaysWrites) {
  ScopedSqlite db = OpenInMemory();
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> store,
                           SqliteClientStateStore::Create(db.get()));
  ASSERT_THAT(WriteSampleState(*store), IsOk());
  FailAllWrites(db.get());
  // Even an update that changes nothing writes (and fails here).
  EXPECT_THAT(
      store->Update([](ClientState&) {}, NoDiagnostics()),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("injected failure")));
  EXPECT_FALSE(TransactionOpen(db.get()));
}

TEST(SqliteClientStateStoreTest, ReadNeedsNoWriteLock) {
  const std::string path = TempPath("read_lock.db");
  ScopedSqlite store_connection = OpenSqliteForTest(path);
  ScopedSqlite other_connection = OpenSqliteForTest(path);
  ASSERT_NE(store_connection, nullptr);
  ASSERT_NE(other_connection, nullptr);
  // The store's connection gives up on a lock after 10 ms.
  ASSERT_EQ(sqlite3_busy_timeout(store_connection.get(), 10), SQLITE_OK);
  FCP_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SqliteClientStateStore> store,
      SqliteClientStateStore::Create(store_connection.get()));
  ASSERT_THAT(WriteSampleState(*store), IsOk());

  // Another connection holds the write lock: reads still work, writes don't.
  Exec(other_connection.get(), "BEGIN IMMEDIATE;");
  FCP_ASSERT_OK_AND_ASSIGN(ClientState state, store->Read());
  EXPECT_THAT(state.privacy_id_seed, Optional(SampleSeed()));
  EXPECT_FALSE(TransactionOpen(store_connection.get()));
  EXPECT_THAT(WriteSampleState(*store), testing::Not(IsOk()));
  Exec(other_connection.get(), "ROLLBACK;");
}

TEST(SqliteClientStateStoreTest, RejectsInvalidArguments) {
  for (absl::string_view prefix : {"bad-prefix", "1a_", "sqlite_"}) {
    EXPECT_THAT(SqliteClientStateStore::Create(":memory:", prefix),
                StatusIs(absl::StatusCode::kInvalidArgument))
        << prefix;
  }
  EXPECT_THAT(SqliteClientStateStore::Create(static_cast<sqlite3*>(nullptr)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(SqliteClientStateStoreSharedConnectionTest, TablePrefixesIsolateStores) {
  ScopedSqlite db = OpenInMemory();
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> first,
                           SqliteClientStateStore::Create(db.get(), "first_"));
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> second,
                           SqliteClientStateStore::Create(db.get(), "second_"));
  ASSERT_THAT(WriteSampleState(*first), IsOk());

  FCP_ASSERT_OK_AND_ASSIGN(ClientState state, ReadState(*second));
  EXPECT_EQ(state.privacy_id_seed, std::nullopt);
  EXPECT_EQ(CountRows(db.get(), "first_client_state"), 1);
  EXPECT_EQ(CountRows(db.get(), "second_client_state"), 0);
}

TEST(SqliteClientStateStoreSharedConnectionTest,
     InstancesWithTheSamePrefixShareTheState) {
  ScopedSqlite db = OpenInMemory();
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> first,
                           SqliteClientStateStore::Create(db.get()));
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> second,
                           SqliteClientStateStore::Create(db.get()));
  ASSERT_THAT(WriteSampleState(*first), IsOk());
  FCP_ASSERT_OK_AND_ASSIGN(ClientState state, ReadState(*second));
  EXPECT_THAT(state.privacy_id_seed, Optional(SampleSeed()));
  // The instances don't close the connection they don't own.
  first.reset();
  second.reset();
  EXPECT_EQ(CountRows(db.get(), "client_state"), 1);
}

TEST(SqliteClientStateStoreSharedConnectionTest, KeepsTheConnectionsSettings) {
  ScopedSqlite db = OpenInMemory();
  ASSERT_EQ(sqlite3_busy_timeout(db.get(), 1234), SQLITE_OK);
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> store,
                           SqliteClientStateStore::Create(db.get()));
  ASSERT_THAT(WriteSampleState(*store), IsOk());
  FCP_ASSERT_OK_AND_ASSIGN(ScopedSqliteStmt stmt,
                           PrepareStatement(db.get(), "PRAGMA busy_timeout;"));
  ASSERT_EQ(sqlite3_step(stmt.get()), SQLITE_ROW);
  EXPECT_EQ(sqlite3_column_int(stmt.get(), 0), 1234);
}

TEST(SqliteClientStateStoreSharedConnectionTest,
     WritesFailWhileTheClientHasATransactionOpen) {
  ScopedSqlite db = OpenInMemory();
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> store,
                           SqliteClientStateStore::Create(db.get()));
  ASSERT_THAT(WriteSampleState(*store), IsOk());

  Exec(db.get(), "BEGIN;");
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      store
          ->Update([](ClientState& state) { state.privacy_id_seed = "other"; },
                   logger)
          .status(),
      StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorSqliteTransactionOpen));
  // The schema setup is a write too (it doesn't log: Create() has no logger).
  EXPECT_THAT(SqliteClientStateStore::Create(db.get(), "other_"),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  Exec(db.get(), "COMMIT;");

  // Nothing was written, and it works again.
  FCP_ASSERT_OK_AND_ASSIGN(ClientState state, ReadState(*store));
  EXPECT_THAT(state.privacy_id_seed, Optional(SampleSeed()));
  EXPECT_THAT(logger.codes(), ElementsAre(_));
}

// Records the codes it gets, and reads `store` on each one.
class StoreReadingLogger : public diagnostics::DiagnosticLogger {
 public:
  explicit StoreReadingLogger(ClientStateStore& store) : store_(store) {}

  void LogCode(DiagnosticCode code) override {
    codes_.push_back(code);
    EXPECT_THAT(store_.Read(), IsOk());
  }

  const std::vector<DiagnosticCode>& codes() const { return codes_; }

 private:
  ClientStateStore& store_;
  std::vector<DiagnosticCode> codes_;
};

TEST(SqliteClientStateStoreTest, LoggerMayUseTheStore) {
  ScopedSqlite db = OpenInMemory();
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> store,
                           SqliteClientStateStore::Create(db.get()));
  StoreReadingLogger logger(*store);
  Exec(db.get(),
       "INSERT INTO client_state (key, value) "
       "VALUES ('privacy_id_seed', 'not a blob');");
  ASSERT_THAT(store->Update([](ClientState&) {}, logger), IsOk());
  Exec(db.get(), "BEGIN;");
  EXPECT_THAT(store->Update([](ClientState&) {}, logger),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  Exec(db.get(), "COMMIT;");
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kInfoCorruptPrivacyIdSeedReplaced,
                          DiagnosticCode::kErrorSqliteTransactionOpen));
}

TEST(SqliteClientStateStoreTest, FailedWriteKeepsTheStoredState) {
  ScopedSqlite db = OpenInMemory();
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> store,
                           SqliteClientStateStore::Create(db.get()));
  ASSERT_THAT(WriteSampleState(*store), IsOk());
  FailAllWrites(db.get());
  EXPECT_THAT(
      store->Update([](ClientState& state) { state.privacy_id_seed = "other"; },
                    NoDiagnostics()),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("injected failure")));
  EXPECT_FALSE(TransactionOpen(db.get()));

  AllowWrites(db.get());
  FCP_ASSERT_OK_AND_ASSIGN(ClientState state, ReadState(*store));
  EXPECT_THAT(state.privacy_id_seed, Optional(SampleSeed()));
}

TEST(SqliteClientStateStoreCorruptionTest, CorruptSeedIsReplaced) {
  ScopedSqlite db = OpenInMemory();
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> store,
                           SqliteClientStateStore::Create(db.get()));
  ASSERT_THAT(WriteSampleState(*store), IsOk());
  Exec(db.get(), "UPDATE client_state SET value = 'not a blob';");

  // Even an update that changes nothing replaces it, with no row here.
  RecordingDiagnosticLogger logger;
  FCP_ASSERT_OK_AND_ASSIGN(ClientState state,
                           store->Update([](ClientState&) {}, logger));
  EXPECT_EQ(state.privacy_id_seed, std::nullopt);
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kInfoCorruptPrivacyIdSeedReplaced));
  EXPECT_EQ(StoredSeedType(db.get()), "");

  // The store works normally again.
  ASSERT_THAT(WriteSampleState(*store), IsOk());
  FCP_ASSERT_OK_AND_ASSIGN(state, store->Read());
  EXPECT_THAT(state.privacy_id_seed, Optional(SampleSeed()));
  EXPECT_THAT(logger.codes(), ElementsAre(_));
}

TEST(SqliteClientStateStoreCorruptionTest,
     CorruptionIsLoggedOnlyOnceTheReplacementIsStored) {
  ScopedSqlite db = OpenInMemory();
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> store,
                           SqliteClientStateStore::Create(db.get()));
  Exec(db.get(),
       "INSERT INTO client_state (key, value) "
       "VALUES ('privacy_id_seed', 'not a blob');");
  FailAllWrites(db.get());

  // The replacement fails here: logs the update error, not corruption.
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      store->Update([](ClientState&) {}, logger),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("injected failure")));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorClientStateUpdate));
  EXPECT_FALSE(TransactionOpen(db.get()));
  EXPECT_EQ(StoredSeedType(db.get()), "text");

  // Once the replacement can be written, it's logged.
  AllowWrites(db.get());
  FCP_ASSERT_OK_AND_ASSIGN(ClientState state,
                           store->Update([](ClientState&) {}, logger));
  EXPECT_EQ(state.privacy_id_seed, std::nullopt);
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorClientStateUpdate,
                          DiagnosticCode::kInfoCorruptPrivacyIdSeedReplaced));
}

TEST(SqliteClientStateStoreTest, UpdateSqliteErrorLogsClientStateUpdate) {
  ScopedSqlite db = OpenInMemory();
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> store,
                           SqliteClientStateStore::Create(db.get()));
  Exec(db.get(), "DROP TABLE client_state;");

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      store->Update([](ClientState& state) { state.privacy_id_seed = "seed"; },
                    logger),
      StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorClientStateUpdate));
}

TEST(SqliteClientStateStoreCorruptionTest, WrongSizeSeedIsReplaced) {
  ScopedSqlite db = OpenInMemory();
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> store,
                           SqliteClientStateStore::Create(db.get()));
  // A BLOB, so the store reads it; GetOrCreatePrivacyIdSeed() rejects its size.
  Exec(db.get(),
       "INSERT INTO client_state (key, value) "
       "VALUES ('privacy_id_seed', X'0102');");
  RecordingDiagnosticLogger logger;
  FCP_ASSERT_OK_AND_ASSIGN(std::string seed,
                           GetOrCreatePrivacyIdSeed(*store, logger));
  EXPECT_EQ(seed.size(), kPrivacyIdSeedSize);
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kInfoCorruptPrivacyIdSeedReplaced));
  FCP_ASSERT_OK_AND_ASSIGN(ClientState state, ReadState(*store));
  EXPECT_THAT(state.privacy_id_seed, Optional(seed));
}

TEST(SqliteClientStateStoreCorruptionTest, CorruptSeedGetsANewSeed) {
  ScopedSqlite db = OpenInMemory();
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> store,
                           SqliteClientStateStore::Create(db.get()));
  Exec(db.get(),
       "INSERT INTO client_state (key, value) "
       "VALUES ('privacy_id_seed', 'not a blob');");

  // A new seed replaces the corrupt one, which is logged once.
  RecordingDiagnosticLogger logger;
  FCP_ASSERT_OK_AND_ASSIGN(std::string seed,
                           GetOrCreatePrivacyIdSeed(*store, logger));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kInfoCorruptPrivacyIdSeedReplaced));
  EXPECT_THAT(GetOrCreatePrivacyIdSeed(*store, logger), IsOkAndHolds(seed));
  EXPECT_THAT(logger.codes(), ElementsAre(_));
}

TEST(SqliteClientStateStoreTest, NullOrMissingSeedIsUnset) {
  ScopedSqlite db = OpenInMemory();
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> store,
                           SqliteClientStateStore::Create(db.get()));
  ASSERT_THAT(WriteSampleState(*store), IsOk());
  // Unsetting the seed removes its row.
  ASSERT_THAT(
      store->Update([](ClientState& state) { state.privacy_id_seed.reset(); },
                    NoDiagnostics()),
      IsOk());
  EXPECT_EQ(CountRows(db.get(), "client_state"), 0);
  FCP_ASSERT_OK_AND_ASSIGN(ClientState state, ReadState(*store));
  EXPECT_EQ(state.privacy_id_seed, std::nullopt);
  // A NULL value reads the same.
  Exec(db.get(),
       "INSERT INTO client_state (key, value) "
       "VALUES ('privacy_id_seed', NULL);");
  FCP_ASSERT_OK_AND_ASSIGN(state, ReadState(*store));
  EXPECT_EQ(state.privacy_id_seed, std::nullopt);
}

TEST(SqliteClientStateStoreTest, RowsWithOtherKeysAreKept) {
  ScopedSqlite db = OpenInMemory();
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> store,
                           SqliteClientStateStore::Create(db.get()));
  Exec(db.get(),
       "INSERT INTO client_state (key, value) VALUES ('other_key', X'01');");

  ASSERT_THAT(WriteSampleState(*store), IsOk());
  EXPECT_EQ(CountRows(db.get(), "client_state"), 2);
  ASSERT_THAT(
      store->Update([](ClientState& state) { state.privacy_id_seed.reset(); },
                    NoDiagnostics()),
      IsOk());
  EXPECT_EQ(CountRows(db.get(), "client_state"), 1);
}

TEST(SqliteClientStateStoreTest, ConcurrentUpdatesAreSerialized) {
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> store,
                           SqliteClientStateStore::Create(":memory:"));
  constexpr int kThreads = 8;
  constexpr int kUpdatesPerThread = 25;

  // Each update appends a byte to the seed. A lost update (two
  // read-modify-write cycles interleaving) would leave it short.
  std::vector<std::thread> threads;
  for (int thread_index = 0; thread_index < kThreads; ++thread_index) {
    threads.emplace_back([&store] {
      for (int i = 0; i < kUpdatesPerThread; ++i) {
        EXPECT_THAT(store->Update(
                        [](ClientState& state) {
                          state.privacy_id_seed =
                              state.privacy_id_seed.value_or("") + "x";
                        },
                        NoDiagnostics()),
                    IsOk());
      }
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }

  FCP_ASSERT_OK_AND_ASSIGN(ClientState state, ReadState(*store));
  EXPECT_THAT(state.privacy_id_seed,
              Optional(std::string(kThreads * kUpdatesPerThread, 'x')));
}

TEST(SqliteClientStateStoreTest, OwnedConnectionsWaitForEachOthersLocks) {
  // Two connections the store opens itself, to the same file.
  const std::string path = TempPath("busy.db");
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> holder_store,
                           SqliteClientStateStore::Create(path, "holder_"));
  FCP_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SqliteClientStateStore> waiter_store,
                           SqliteClientStateStore::Create(path, "waiter_"));

  // One store holds its write transaction for a while; the other's write
  // waits for it instead of failing with SQLITE_BUSY.
  constexpr absl::Duration kHoldTime = absl::Milliseconds(100);
  absl::Notification locked;
  std::thread holder([&] {
    EXPECT_THAT(holder_store->Update(
                    [&](ClientState&) {
                      locked.Notify();
                      absl::SleepFor(kHoldTime);
                    },
                    NoDiagnostics()),
                IsOk());
  });
  locked.WaitForNotification();
  const absl::Time start = absl::Now();
  EXPECT_THAT(WriteSampleState(*waiter_store), IsOk());
  const absl::Duration waited = absl::Now() - start;
  holder.join();
  // It had to wait (the lock was held), but not for the whole timeout.
  EXPECT_GT(waited, kHoldTime / 2);
  EXPECT_LT(waited, kSqliteBusyTimeout);
}

}  // namespace
}  // namespace fcp::client::confidentialcompute
