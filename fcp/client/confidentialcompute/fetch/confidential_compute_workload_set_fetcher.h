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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_FETCH_CONFIDENTIAL_COMPUTE_WORKLOAD_SET_FETCHER_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_FETCH_CONFIDENTIAL_COMPUTE_WORKLOAD_SET_FETCHER_H_

#include <memory>
#include <string>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "fcp/client/confidentialcompute/common/attestation_measurement_provider.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"
#include "fcp/client/confidentialcompute/fetch/workload_set_fetcher.h"
#include "fcp/client/confidentialcompute/http/http_client_factory.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"

namespace fcp::client::confidentialcompute {

// WorkloadSetFetcher implementation for confidential aggregation over the
// Federated Compute HTTP protocol. Performs eligibility check-in, multiple task
// assignment, plan validation, endorsement download, and upload session start.
// Implements the minimal confidential-compute HTTP flow directly rather than
// reusing legacy HttpFederatedProtocol to avoid pulling in legacy TensorFlow,
// SecAgg, and OpStats dependencies and to keep stages decoupled.
// Does not verify encryption keys or endorsements; callers must verify them
// before encrypting. Thread-safe if its injected dependencies are thread-safe.
class ConfidentialComputeWorkloadSetFetcher : public WorkloadSetFetcher {
 public:
  struct Params {
    // Required. Base URI for eligibility check-in; subsequent endpoints come
    // from server forwarding info.
    std::string server_uri;
    // Optional. Sent in the x-goog-api-key header when non-empty.
    std::string api_key;
    // Optional client version string sent with check-in and task assignment.
    std::string client_version;
    // Optional. When non-null, called once per task assignment request with
    // `log_source_name`, the check-in session ID as `content_binding`, and
    // `token`.
    std::shared_ptr<AttestationMeasurementProvider>
        attestation_measurement_provider;
    // Required. Called once per Fetch().
    std::shared_ptr<HttpClientFactory> http_client_factory;
    // Optional. Defaults to a no-op logger when null.
    std::shared_ptr<diagnostics::DiagnosticLogger> diagnostic_logger;
    // Whether to permit http://localhost endpoints (for local tests).
    bool allow_localhost = false;
  };

  // If `server_uri` or `http_client_factory` is missing, Fetch() fails with
  // FAILED_PRECONDITION.
  explicit ConfidentialComputeWorkloadSetFetcher(Params params);

  // Checks in and prepares all multiple-assignment workload sets for
  // `log_source_name`. Canceling `token` interrupts in-flight requests and
  // operation polling; sessions already opened before cancellation are left to
  // expire on the server.
  absl::StatusOr<FetchResult> Fetch(absl::string_view log_source_name,
                                    const CancellationToken& token) override;

 private:
  Params params_;
};

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_FETCH_CONFIDENTIAL_COMPUTE_WORKLOAD_SET_FETCHER_H_
