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
#include "fcp/client/confidentialcompute/storage/privacy_id_seed.h"

#include <cstdint>
#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "fcp/client/confidentialcompute/storage/client_state_store.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "openssl/rand.h"

namespace fcp::client::confidentialcompute::internal {

using ::fcp::client::diagnostics::DiagnosticCode;

absl::StatusOr<std::string> GetOrCreatePrivacyIdSeed(
    ClientStateStore& store, diagnostics::DiagnosticLogger& logger) {
  // Usually the seed exists, and a read suffices. If the read fails, the
  // update below reports the failure.
  if (absl::StatusOr<ClientState> read = store.Read();
      read.ok() && read->privacy_id_seed.has_value() &&
      read->privacy_id_seed->size() == kPrivacyIdSeedSize) {
    return *std::move(read->privacy_id_seed);
  }
  // Generated before the update, so that a failure changes nothing and the
  // store's locks aren't held meanwhile.
  std::string new_seed(kPrivacyIdSeedSize, '\0');
  if (RAND_bytes(reinterpret_cast<uint8_t*>(new_seed.data()),
                 new_seed.size()) != 1) {
    logger.LogCode(DiagnosticCode::kErrorPrivacyIdSeedCreation);
    return absl::InternalError("Failed to generate a privacy ID seed");
  }
  bool replaced_corrupt_seed = false;
  ABSL_ASSIGN_OR_RETURN(
      ClientState state,
      store.Update(
          [&replaced_corrupt_seed, &new_seed](ClientState& state) {
            if (state.privacy_id_seed.has_value() &&
                state.privacy_id_seed->size() == kPrivacyIdSeedSize) {
              return;
            }
            // A seed of the wrong size (including empty) is replaced.
            replaced_corrupt_seed = state.privacy_id_seed.has_value();
            state.privacy_id_seed = new_seed;
          },
          logger));
  if (!state.privacy_id_seed.has_value() ||
      state.privacy_id_seed->size() != kPrivacyIdSeedSize) {
    logger.LogCode(DiagnosticCode::kErrorPrivacyIdSeedCreation);
    return absl::InternalError("The store returned no valid privacy ID seed");
  }
  if (replaced_corrupt_seed) {
    logger.LogCode(DiagnosticCode::kInfoCorruptPrivacyIdSeedReplaced);
  }
  return *std::move(state.privacy_id_seed);
}

}  // namespace fcp::client::confidentialcompute::internal
