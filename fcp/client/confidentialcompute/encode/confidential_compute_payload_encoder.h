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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_ENCODE_CONFIDENTIAL_COMPUTE_PAYLOAD_ENCODER_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_ENCODE_CONFIDENTIAL_COMPUTE_PAYLOAD_ENCODER_H_

#include <memory>
#include <optional>

#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "fcp/client/confidentialcompute/common/verification_record_logger.h"
#include "fcp/client/confidentialcompute/encode/encoded_payload.h"
#include "fcp/client/confidentialcompute/encode/payload_encoder.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"
#include "fcp/client/confidentialcompute/storage/client_state_store.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/protos/confidentialcompute/access_policy_endorsement_options.pb.h"

namespace fcp::client::confidentialcompute {

// PayloadEncoder implementation for confidential aggregation. Verifies the
// workload set's encryption key and pipeline configuration against the
// endorsement options, builds a compressed FCv1 checkpoint (including a static
// privacy ID when requested by the workload set), and encrypts it into a
// confidential aggregation payload. Thread-safe if its injected dependencies
// are thread-safe.
class ConfidentialComputePayloadEncoder : public PayloadEncoder {
 public:
  struct Params {
    // Required. Policy and verifying keys used for attestation verification.
    std::optional<fcp::confidentialcompute::AccessPolicyEndorsementOptions>
        endorsement_options;
    // Required. Persists the device's privacy ID seed.
    std::shared_ptr<ClientStateStore> client_state_store;
    // Optional. Receives serialized verification records after successful
    // attestation verification.
    std::shared_ptr<VerificationRecordLogger> verification_record_logger;
    // Optional. Defaults to a no-op logger when null.
    std::shared_ptr<diagnostics::DiagnosticLogger> diagnostic_logger;
  };

  // If `endorsement_options` or `client_state_store` is missing, Encode() fails
  // with FAILED_PRECONDITION.
  explicit ConfidentialComputePayloadEncoder(Params params);

  // Verifies `workload_set`'s key material, builds and compresses the
  // checkpoint from `inputs`, and encrypts it to the verified key. Fails with
  // FAILED_PRECONDITION if required dependencies are missing, `inputs` is
  // empty, or `inputs` has fewer elements than
  // `workload_set.min_output_row_count()`.
  absl::StatusOr<EncodedPayload> Encode(
      const WorkloadSet& workload_set,
      absl::Span<const TimestampedInput> inputs) override;

 private:
  Params params_;
};

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_ENCODE_CONFIDENTIAL_COMPUTE_PAYLOAD_ENCODER_H_
