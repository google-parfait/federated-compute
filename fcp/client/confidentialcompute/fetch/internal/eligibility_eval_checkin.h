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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_FETCH_INTERNAL_ELIGIBILITY_EVAL_CHECKIN_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_FETCH_INTERNAL_ELIGIBILITY_EVAL_CHECKIN_H_

#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/http/http_client.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/protos/federatedcompute/common.pb.h"

namespace fcp::client::confidentialcompute::internal {

struct EligibilityEvalCheckinParams {
  absl::string_view server_uri;
  absl::string_view api_key;
  absl::string_view client_version;
  bool allow_localhost = false;
};

struct EligibilityEvalResult {
  std::string session_id;
  google::internal::federatedcompute::v1::ForwardingInfo forwarding_info;
  std::vector<std::string> multiple_task_names;
};

// Performs the eligibility evaluation check-in for `population_name` and parses
// the population eligibility spec to extract deduplicated multiple-assignment
// task names.
//
// On a rejected check-in, logs `kInfoCheckinRejected` and returns an empty
// `EligibilityEvalResult` (empty `session_id`; retry windows are ignored). On a
// non-rejected OK return, `session_id` and
// `forwarding_info.target_uri_prefix()` are guaranteed non-empty.
// Non-cancellation failures log at most one diagnostic code; cancellation
// returns CANCELLED without logging.
absl::StatusOr<EligibilityEvalResult> PerformEligibilityEvalCheckin(
    const EligibilityEvalCheckinParams& params, HttpClient& http_client,
    absl::string_view population_name, const CancellationToken& token,
    diagnostics::DiagnosticLogger& logger);

}  // namespace fcp::client::confidentialcompute::internal

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_FETCH_INTERNAL_ELIGIBILITY_EVAL_CHECKIN_H_
