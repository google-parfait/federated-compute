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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_STORAGE_SQLITE_CLIENT_STATE_STORE_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_STORAGE_SQLITE_CLIENT_STATE_STORE_H_

#include <memory>
#include <string>

#include "absl/base/thread_annotations.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "fcp/client/confidentialcompute/storage/client_state_store.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"

struct sqlite3;

namespace fcp::client::confidentialcompute {

// A ClientStateStore that persists the ClientState in SQLite. Thread-safe.
//
// The table name starts with `table_prefix` (empty by default), so that
// several instances can share one database.
//
//   <prefix>client_state: one row per set field of the ClientState.
//   +-------+------+-------------+
//   | key   | TEXT | PRIMARY KEY |
//   | value | BLOB |             |
//   +-------+------+-------------+
//
//   Key "privacy_id_seed": ClientState::privacy_id_seed.
//
// A missing row or a NULL value means unset, and a value of the wrong type is
// corrupt. Rows with other keys are kept.
class SqliteClientStateStore : public ClientStateStore {
 public:
  // Opens (or creates) the SQLite database at `db_path` (":memory:" for an
  // in-memory database) and creates the table. The returned instance owns
  // the connection and closes it on destruction.
  static absl::StatusOr<std::unique_ptr<SqliteClientStateStore>> Create(
      absl::string_view db_path, absl::string_view table_prefix = "");

  // Uses the open connection `db` and creates the table. Doesn't take
  // ownership of `db`, which must outlive the instance. The caller must not
  // keep a transaction open on `db` while the store is used: writes then fail
  // with FAILED_PRECONDITION.
  static absl::StatusOr<std::unique_ptr<SqliteClientStateStore>> Create(
      sqlite3* db, absl::string_view table_prefix = "");

  ~SqliteClientStateStore() override;

  SqliteClientStateStore(const SqliteClientStateStore&) = delete;
  SqliteClientStateStore& operator=(const SqliteClientStateStore&) = delete;

  absl::StatusOr<ClientState> Read() override;

  // `update` must not use this or any other store on the same connection.
  absl::StatusOr<ClientState> Update(
      absl::FunctionRef<void(ClientState&)> update,
      diagnostics::DiagnosticLogger& logger) override;

 private:
  // The stored state, with a corrupt seed read as unset.
  struct ReadResult {
    ClientState state;
    // Whether the stored seed is corrupt, to log once the replacement is
    // stored.
    bool seed_corrupt = false;
  };

  SqliteClientStateStore(sqlite3* db, bool owns_db,
                         std::shared_ptr<absl::Mutex> mutex,
                         absl::string_view table_prefix);

  absl::Status InitializeSchema() ABSL_EXCLUSIVE_LOCKS_REQUIRED(*mutex_);
  // Reads the stored state. Returns an error only if SQLite itself fails.
  absl::StatusOr<ReadResult> ReadState() ABSL_EXCLUSIVE_LOCKS_REQUIRED(*mutex_);
  // Stores `state`, keeping rows with other keys.
  absl::Status WriteState(const ClientState& state)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(*mutex_);

  std::shared_ptr<absl::Mutex> mutex_;
  sqlite3* db_ ABSL_GUARDED_BY(*mutex_) = nullptr;
  // Whether this store opened the connection and closes it on destruction.
  const bool owns_db_;
  const std::string table_;
};

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_STORAGE_SQLITE_CLIENT_STATE_STORE_H_
