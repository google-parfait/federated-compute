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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_ENCODE_PAYLOAD_ENCODER_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_ENCODE_PAYLOAD_ENCODER_H_

#include <string>

#include "absl/status/statusor.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "fcp/client/confidentialcompute/encode/encoded_payload.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"

namespace fcp::client::confidentialcompute {

// A single input record paired with its event timestamp.
struct TimestampedInput {
  absl::Time timestamp;
  std::string value;
};

// Serializes and encrypts timestamped inputs for a workload set.
class PayloadEncoder {
 public:
  virtual ~PayloadEncoder() = default;

  // Builds a checkpoint from `inputs`, verifies `workload_set`'s encryption
  // key material, and encrypts the checkpoint to the verified key. Blocking.
  //
  // Implementations must fail without encrypting if key verification fails,
  // and log diagnostic codes on failure.
  virtual absl::StatusOr<EncodedPayload> Encode(
      const WorkloadSet& workload_set,
      absl::Span<const TimestampedInput> inputs) = 0;
};

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_ENCODE_PAYLOAD_ENCODER_H_
