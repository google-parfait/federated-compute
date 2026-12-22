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
#include "fcp/client/confidentialcompute/fetch/internal/plan_parser.h"

#include <algorithm>
#include <cstdint>
#include <string>

#include "absl/container/btree_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/confidentialcompute/constants.h"
#include "fcp/protos/data_type.pb.h"
#include "fcp/protos/plan.pb.h"

namespace fcp::client::confidentialcompute::internal {
namespace {

using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::DiagnosticLogger;
using ::google::internal::federated::plan::ClientOnlyPlan;
using ::google::internal::federated::plan::DataType;
using ::google::internal::federated::plan::ExampleQuerySpec;

absl::Status UnsupportedWorkloadSetError(absl::string_view message,
                                         DiagnosticLogger& logger) {
  logger.LogCode(DiagnosticCode::kErrorUnsupportedWorkloadSet);
  return absl::InvalidArgumentError(message);
}

bool IsColumn(absl::string_view vector_name, absl::string_view column_name) {
  return vector_name == column_name ||
         absl::EndsWith(vector_name, absl::StrCat("/", column_name));
}

bool HasEntryColumn(
    const absl::btree_map<std::string, std::string>& output_vector_names) {
  for (const auto& [output_name, vector_name] : output_vector_names) {
    if (IsColumn(vector_name,
                 fcp::confidential_compute::kPrivateLoggerEntryKey)) {
      return true;
    }
  }
  return false;
}

}  // namespace

absl::StatusOr<PlanInfo> ExtractPlanInfo(absl::string_view serialized_plan,
                                         DiagnosticLogger& logger) {
  ClientOnlyPlan client_plan;
  if (!client_plan.ParseFromString(serialized_plan)) {
    logger.LogCode(DiagnosticCode::kErrorInvalidResponse);
    return absl::InvalidArgumentError("Failed to parse ClientOnlyPlan");
  }
  if (!client_plan.phase().has_example_query_spec()) {
    return UnsupportedWorkloadSetError(
        "ClientOnlyPlan does not contain an ExampleQuerySpec", logger);
  }
  const ExampleQuerySpec& example_query_spec =
      client_plan.phase().example_query_spec();
  PlanInfo plan_info;
  if (example_query_spec.has_privacy_id_config()) {
    if (example_query_spec.privacy_id_config().has_windowing_schedule()) {
      logger.LogCode(DiagnosticCode::kErrorPrivacyIdsUnsupported);
      return absl::UnimplementedError(
          "Rotating privacy IDs (windowing_schedule) are not supported");
    }
    plan_info.privacy_id_mode = PrivacyIdMode::kStatic;
  }
  if (example_query_spec.example_queries_size() == 0) {
    return UnsupportedWorkloadSetError(
        "ExampleQuerySpec contains no example queries", logger);
  }

  // Direct example queries and client-side SQL example queries are not
  // supported.
  for (const auto& example_query : example_query_spec.example_queries()) {
    if (!example_query.direct_output_tensor_name().empty()) {
      return UnsupportedWorkloadSetError(
          "Direct example queries are not supported", logger);
    }
    plan_info.min_output_row_count = std::max<int64_t>(
        plan_info.min_output_row_count, example_query.min_output_row_count());
    for (const auto& [output_name, output_vector_spec] :
         example_query.output_vector_specs()) {
      if (output_name.empty()) {
        return UnsupportedWorkloadSetError(
            "Output vector tensor name must not be empty", logger);
      }
      if (plan_info.privacy_id_mode == PrivacyIdMode::kStatic &&
          output_name == fcp::confidential_compute::kPrivacyIdColumnName) {
        return UnsupportedWorkloadSetError(
            "Output vector name conflicts with reserved privacy ID tensor name",
            logger);
      }
      if (output_vector_spec.data_type() != DataType::STRING &&
          output_vector_spec.data_type() != DataType::BYTES) {
        return UnsupportedWorkloadSetError(
            "Only STRING or BYTES output vectors are supported", logger);
      }
      const std::string& vector_name = output_vector_spec.vector_name();
      if (!IsColumn(vector_name,
                    fcp::confidential_compute::kPrivateLoggerEntryKey) &&
          !IsColumn(vector_name,
                    fcp::confidential_compute::kEventTimeColumnName)) {
        logger.LogCode(DiagnosticCode::kErrorPlanUnknownColumn);
        return absl::InvalidArgumentError(
            absl::StrCat("Unsupported output vector name: ", vector_name));
      }
      if (!plan_info.output_vector_names.try_emplace(output_name, vector_name)
               .second) {
        return UnsupportedWorkloadSetError(
            absl::StrCat("Duplicate output vector tensor name: ", output_name),
            logger);
      }
    }
  }
  if (!HasEntryColumn(plan_info.output_vector_names)) {
    logger.LogCode(DiagnosticCode::kErrorPlanMissingEntryColumn);
    return absl::InvalidArgumentError(
        "The plan has no output vectors or no entry column");
  }
  return plan_info;
}

}  // namespace fcp::client::confidentialcompute::internal
