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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_STORAGE_PRIVACY_ID_SEED_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_STORAGE_PRIVACY_ID_SEED_H_

#include <cstddef>
#include <string>

#include "absl/status/statusor.h"
#include "fcp/client/confidentialcompute/storage/client_state_store.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"

// A privacy ID is a pseudonymous per-device, per-workload-set identifier placed
// only in the encrypted part of an upload, so it is visible only inside
// attested TEEs. It lets a differentially private pipeline group and bound a
// device's contributions across multiple upload sessions within a processing
// window. The client derives it from a random per-device seed and the workload
// set name (two rounds of SHA-256, truncated to 16 bytes), so IDs for different
// workload sets cannot be linked even inside a TEE. The seed must persist
// across restarts, stay out of device backups (so restored backups do not share
// a seed), and never leave the device. Never log the seed or derived IDs.

namespace fcp::client::confidentialcompute::internal {

// The size of a privacy ID seed, in bytes.
inline constexpr size_t kPrivacyIdSeedSize = 32;

// Returns the device's privacy ID seed from `store`. If there's none yet, or
// the stored one isn't kPrivacyIdSeedSize bytes long, creates a new random
// seed and stores it.
absl::StatusOr<std::string> GetOrCreatePrivacyIdSeed(
    ClientStateStore& store, diagnostics::DiagnosticLogger& logger);

}  // namespace fcp::client::confidentialcompute::internal

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_STORAGE_PRIVACY_ID_SEED_H_
