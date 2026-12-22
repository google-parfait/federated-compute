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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_FETCH_INTERNAL_PLAN_PARSER_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_FETCH_INTERNAL_PLAN_PARSER_H_

#include <cstdint>
#include <string>

#include "absl/container/btree_map.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"

namespace fcp::client::confidentialcompute::internal {

// Validated metadata extracted from a task's ClientOnlyPlan.
struct PlanInfo {
  absl::btree_map<std::string, std::string> output_vector_names;
  int64_t min_output_row_count = 0;
  PrivacyIdMode privacy_id_mode = PrivacyIdMode::kNone;
};

// Parses and validates a serialized ClientOnlyPlan for confidential
// aggregation. Logs a diagnostic code on failure; returns UNIMPLEMENTED for
// unsupported rotating privacy IDs and INVALID_ARGUMENT for malformed or
// unsupported plans.
absl::StatusOr<PlanInfo> ExtractPlanInfo(absl::string_view serialized_plan,
                                         diagnostics::DiagnosticLogger& logger);

}  // namespace fcp::client::confidentialcompute::internal

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_FETCH_INTERNAL_PLAN_PARSER_H_
