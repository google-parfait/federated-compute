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
#include <string>
#include <utility>

#include "absl/functional/function_ref.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "fcp/client/confidentialcompute/storage/client_state_store.h"
#include "fcp/client/confidentialcompute/storage/sqlite_connection_mutex.h"
#include "fcp/client/confidentialcompute/storage/sqlite_util.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "sqlite3.h"

namespace fcp::client::confidentialcompute {
namespace {

using ::fcp::client::confidentialcompute::internal::BindBlob;
using ::fcp::client::confidentialcompute::internal::CheckNoTransactionOpen;
using ::fcp::client::confidentialcompute::internal::ColumnBlob;
using ::fcp::client::confidentialcompute::internal::ExecuteSql;
using ::fcp::client::confidentialcompute::internal::GetOrCreateConnectionMutex;
using ::fcp::client::confidentialcompute::internal::OpenSqliteDatabase;
using ::fcp::client::confidentialcompute::internal::PrepareStatement;
using ::fcp::client::confidentialcompute::internal::ScopedSqliteConnectionLock;
using ::fcp::client::confidentialcompute::internal::ScopedSqliteStmt;
using ::fcp::client::confidentialcompute::internal::ScopedSqliteTransaction;
using ::fcp::client::confidentialcompute::internal::SqliteErrorStatus;
using ::fcp::client::confidentialcompute::internal::StepToDone;
using ::fcp::client::confidentialcompute::internal::ValidateTablePrefix;
using ::fcp::client::diagnostics::DiagnosticCode;

// The key of ClientState::privacy_id_seed.
constexpr absl::string_view kPrivacyIdSeedKey = "privacy_id_seed";

}  // namespace

absl::StatusOr<std::unique_ptr<SqliteClientStateStore>>
SqliteClientStateStore::Create(absl::string_view db_path,
                               absl::string_view table_prefix) {
  ABSL_RETURN_IF_ERROR(ValidateTablePrefix(table_prefix));

  ABSL_ASSIGN_OR_RETURN(sqlite3 * db, OpenSqliteDatabase(db_path));

  auto store = absl::WrapUnique(new SqliteClientStateStore(
      db, /*owns_db=*/true, std::make_shared<absl::Mutex>(), table_prefix));
  {
    absl::MutexLock lock(*store->mutex_);
    ScopedSqliteConnectionLock conn_lock(store->db_);
    ABSL_RETURN_IF_ERROR(store->InitializeSchema());
  }
  return store;
}

absl::StatusOr<std::unique_ptr<SqliteClientStateStore>>
SqliteClientStateStore::Create(sqlite3* db, absl::string_view table_prefix) {
  if (db == nullptr) {
    return absl::InvalidArgumentError(
        "SQLite database connection must not be null");
  }
  ABSL_RETURN_IF_ERROR(ValidateTablePrefix(table_prefix));

  auto store = absl::WrapUnique(new SqliteClientStateStore(
      db, /*owns_db=*/false, GetOrCreateConnectionMutex(db), table_prefix));
  {
    absl::MutexLock lock(*store->mutex_);
    ScopedSqliteConnectionLock conn_lock(store->db_);
    ABSL_RETURN_IF_ERROR(store->InitializeSchema());
  }
  return store;
}

SqliteClientStateStore::SqliteClientStateStore(
    sqlite3* db, bool owns_db, std::shared_ptr<absl::Mutex> mutex,
    absl::string_view table_prefix)
    : mutex_(std::move(mutex)),
      db_(db),
      owns_db_(owns_db),
      table_(absl::StrCat(table_prefix, "client_state")) {}

SqliteClientStateStore::~SqliteClientStateStore() {
  absl::MutexLock lock(*mutex_);
  if (owns_db_) {
    sqlite3_close_v2(db_);
  }
  db_ = nullptr;
}

absl::StatusOr<ClientState> SqliteClientStateStore::Read() {
  absl::MutexLock lock(*mutex_);
  ScopedSqliteConnectionLock conn_lock(db_);
  ABSL_ASSIGN_OR_RETURN(ReadResult read, ReadState());
  return std::move(read.state);
}

absl::StatusOr<ClientState> SqliteClientStateStore::Update(
    absl::FunctionRef<void(ClientState&)> update,
    diagnostics::DiagnosticLogger& logger) {
  // The codes are logged once the locks are released, since `logger` may use
  // a store on the same connection.
  bool transaction_open = false;
  bool seed_corrupt = false;
  absl::StatusOr<ClientState> state = [&]() -> absl::StatusOr<ClientState> {
    absl::MutexLock lock(*mutex_);
    ScopedSqliteConnectionLock conn_lock(db_);
    diagnostics::NoOpDiagnosticLogger no_diagnostics;
    if (absl::Status status = CheckNoTransactionOpen(db_, no_diagnostics);
        !status.ok()) {
      transaction_open = absl::IsFailedPrecondition(status);
      return status;
    }
    ABSL_ASSIGN_OR_RETURN(ScopedSqliteTransaction transaction,
                          ScopedSqliteTransaction::Begin(db_));
    ABSL_ASSIGN_OR_RETURN(ReadResult read, ReadState());
    seed_corrupt = read.seed_corrupt;
    ClientState updated = std::move(read.state);
    update(updated);
    ABSL_RETURN_IF_ERROR(WriteState(updated));
    ABSL_RETURN_IF_ERROR(transaction.Commit());
    return updated;
  }();
  if (transaction_open) {
    logger.LogCode(DiagnosticCode::kErrorSqliteTransactionOpen);
  } else if (!state.ok()) {
    logger.LogCode(DiagnosticCode::kErrorClientStateUpdate);
  }
  // Only once the update is stored is the corrupt seed replaced.
  if (state.ok() && seed_corrupt) {
    logger.LogCode(DiagnosticCode::kInfoCorruptPrivacyIdSeedReplaced);
  }
  return state;
}

absl::Status SqliteClientStateStore::InitializeSchema() {
  const std::string create_schema_sql =
      absl::StrCat("CREATE TABLE IF NOT EXISTS ", table_, R"sql( (
        key TEXT PRIMARY KEY,
        value BLOB
      );)sql");
  diagnostics::NoOpDiagnosticLogger no_diagnostics;
  ABSL_RETURN_IF_ERROR(CheckNoTransactionOpen(db_, no_diagnostics));
  return ExecuteSql(db_, create_schema_sql.c_str());
}

absl::StatusOr<SqliteClientStateStore::ReadResult>
SqliteClientStateStore::ReadState() {
  ReadResult result;
  const std::string select_sql = absl::StrCat(
      "SELECT value FROM ", table_, " WHERE key = '", kPrivacyIdSeedKey, "';");
  ABSL_ASSIGN_OR_RETURN(ScopedSqliteStmt stmt,
                        PrepareStatement(db_, select_sql));
  const int rc = sqlite3_step(stmt.get());
  if (rc == SQLITE_ROW) {
    switch (sqlite3_column_type(stmt.get(), 0)) {
      case SQLITE_NULL:
        break;
      case SQLITE_BLOB:
        result.state.privacy_id_seed = ColumnBlob(stmt.get(), 0);
        break;
      default:
        // Reads as unset, which Update() then writes.
        result.seed_corrupt = true;
    }
  } else if (rc != SQLITE_DONE) {
    return SqliteErrorStatus(db_, "Failed to read the client state");
  }
  return result;
}

absl::Status SqliteClientStateStore::WriteState(const ClientState& state) {
  if (!state.privacy_id_seed.has_value()) {
    ABSL_ASSIGN_OR_RETURN(
        ScopedSqliteStmt stmt,
        PrepareStatement(db_,
                         absl::StrCat("DELETE FROM ", table_, " WHERE key = '",
                                      kPrivacyIdSeedKey, "';")));
    return StepToDone(db_, stmt.get(), "Failed to write the client state");
  }
  ABSL_ASSIGN_OR_RETURN(
      ScopedSqliteStmt stmt,
      PrepareStatement(db_, absl::StrCat("INSERT OR REPLACE INTO ", table_,
                                         " (key, value) VALUES ('",
                                         kPrivacyIdSeedKey, "', ?1);")));
  ABSL_RETURN_IF_ERROR(BindBlob(db_, stmt.get(), 1, *state.privacy_id_seed));
  return StepToDone(db_, stmt.get(), "Failed to write the client state");
}

}  // namespace fcp::client::confidentialcompute
