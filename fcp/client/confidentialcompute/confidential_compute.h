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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_CONFIDENTIAL_COMPUTE_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_CONFIDENTIAL_COMPUTE_H_

#include <memory>
#include <optional>
#include <string>

#include "absl/status/statusor.h"
#include "fcp/client/confidentialcompute/common/attestation_measurement_provider.h"
#include "fcp/client/confidentialcompute/common/verification_record_logger.h"
#include "fcp/client/confidentialcompute/encode/payload_encoder.h"
#include "fcp/client/confidentialcompute/fetch/workload_set_fetcher.h"
#include "fcp/client/confidentialcompute/http/http_client_factory.h"
#include "fcp/client/confidentialcompute/storage/client_state_store.h"
#include "fcp/client/confidentialcompute/upload/payload_uploader.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/protos/confidentialcompute/access_policy_endorsement_options.pb.h"

namespace fcp::client::confidentialcompute {

// Configuration for constructing the default confidential compute pipeline
// stages. Only fields needed by the default stages being constructed are
// required.
struct ConfidentialComputeConfig {
  // Base URI for eligibility check-in. Required by the default fetcher; must
  // use `https://` (or `http://localhost` when `allow_localhost` is true)
  // without `?` or `#`.
  std::string server_uri;
  // Required non-empty when constructing the default fetcher or uploader unless
  // `allow_localhost` is true. Sent as `x-goog-api-key` by both default stages.
  std::string api_key;
  // Optional client version string sent with check-in and task assignment.
  std::string client_version;
  // Whether to permit `http://localhost` endpoints (for local tests). Applies
  // to both the default fetcher and the default uploader.
  bool allow_localhost = false;
  // Optional. Used by the default fetcher for task assignment requests.
  std::shared_ptr<AttestationMeasurementProvider>
      attestation_measurement_provider;
  // Policy and verifying keys for attestation. Required by the default encoder.
  std::optional<fcp::confidentialcompute::AccessPolicyEndorsementOptions>
      endorsement_options;
  // Required by the default fetcher and uploader.
  std::shared_ptr<HttpClientFactory> http_client_factory;
  // Persists device state (privacy ID seed). Required by the default encoder.
  std::shared_ptr<ClientStateStore> client_state_store;
  // Optional. Receives serialized verification records from the default
  // encoder.
  std::shared_ptr<VerificationRecordLogger> verification_record_logger;
  // Optional. Shared by all default stages; defaults to a no-op logger when
  // null.
  std::shared_ptr<diagnostics::DiagnosticLogger> diagnostic_logger;
};

// The three stages of the confidential compute upload pipeline.
struct ConfidentialComputeStages {
  std::shared_ptr<WorkloadSetFetcher> fetcher;
  std::shared_ptr<PayloadEncoder> encoder;
  std::shared_ptr<PayloadUploader> uploader;
};

// Builds a complete set of confidential compute stages from `config`, keeping
// any non-null stage provided in `overrides` unchanged and constructing the
// default implementation for each null stage. The returned default stages are
// thread-safe if their injected dependencies in `config` are thread-safe.
//
// Fails with INVALID_ARGUMENT (without logging to `config.diagnostic_logger`)
// if any field required by a default stage being built is missing or invalid.
absl::StatusOr<ConfidentialComputeStages> CreateConfidentialComputeStages(
    ConfidentialComputeConfig config, ConfidentialComputeStages overrides = {});

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_CONFIDENTIAL_COMPUTE_H_
