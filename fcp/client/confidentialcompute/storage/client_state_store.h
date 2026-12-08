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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_STORAGE_CLIENT_STATE_STORE_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_STORAGE_CLIENT_STATE_STORE_H_

#include <optional>
#include <string>

#include "absl/functional/function_ref.h"
#include "absl/status/statusor.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"

namespace fcp::client::confidentialcompute {

// The device state the FCP client keeps across uploads and process restarts.
struct ClientState {
  // A random per-device seed for deriving privacy IDs, created on first use
  // (see GetOrCreatePrivacyIdSeed()).
  std::optional<std::string> privacy_id_seed;
};

// Persists the ClientState. The state must survive process restarts, so that
// the privacy ID seed stays the same. See SqliteClientStateStore for a
// persistent implementation, and InMemoryClientStateStore for a
// non-persistent one.
class ClientStateStore {
 public:
  virtual ~ClientStateStore() = default;

  // Returns the current state without writing anything. A corrupt seed reads
  // as unset.
  virtual absl::StatusOr<ClientState> Read() = 0;

  // Reads the state, applies `update` to it and writes the result back, as
  // one atomic step with respect to other calls, even if `update` changes
  // nothing. Returns the updated state.
  //
  // `update` may run while the implementation holds locks (and, for a SQLite
  // store, a write transaction on a connection shared with other stores), so
  // it must be short and must not call this store or any other store that may
  // share its connection, directly or through a DiagnosticLogger.
  //
  // A corrupt seed reads as unset, and Update() replaces it rather than
  // failing.
  virtual absl::StatusOr<ClientState> Update(
      absl::FunctionRef<void(ClientState&)> update,
      diagnostics::DiagnosticLogger& logger) = 0;
};

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_STORAGE_CLIENT_STATE_STORE_H_
