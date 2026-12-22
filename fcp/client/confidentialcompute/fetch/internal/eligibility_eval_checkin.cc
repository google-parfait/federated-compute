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
#include "fcp/client/confidentialcompute/fetch/internal/eligibility_eval_checkin.h"

#include <memory>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/http/http_client.h"
#include "fcp/client/confidentialcompute/internal/http/http_util.h"
#include "fcp/client/confidentialcompute/internal/http/protocol.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/client/http/http_client_util.h"
#include "fcp/protos/federatedcompute/common.pb.h"
#include "fcp/protos/federatedcompute/eligibility_eval_tasks.pb.h"
#include "fcp/protos/population_eligibility_spec.pb.h"

namespace fcp::client::confidentialcompute::internal {
namespace {

using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::DiagnosticLogger;
using ::fcp::client::http::EncodeUriSinglePathSegment;
using ::google::internal::federated::plan::PopulationEligibilitySpec;
using ::google::internal::federatedcompute::v1::EligibilityEvalTaskRequest;
using ::google::internal::federatedcompute::v1::EligibilityEvalTaskResponse;
using ::google::internal::federatedcompute::v1::ForwardingInfo;
using ::google::internal::federatedcompute::v1::Resource;

absl::StatusOr<EligibilityEvalTaskResponse> RequestEligibilityEvalTask(
    const EligibilityEvalCheckinParams& params, HttpClient& http_client,
    const ProtocolRequestCreator& request_creator,
    absl::string_view population_name,
    absl::string_view encoded_population_name, const CancellationToken& token,
    DiagnosticLogger& logger) {
  EligibilityEvalTaskRequest request;
  request.set_population_name(population_name);
  request.mutable_client_version()->set_version_code(params.client_version);
  AddSupportedResourceCompressionFormats(
      *request.mutable_resource_capabilities());
  request.mutable_resource_capabilities()
      ->set_supports_confidential_aggregation(true);
  request.mutable_resource_capabilities()
      ->set_supports_attestation_transparency_verifier(true);
  request.mutable_eligibility_eval_task_capabilities()
      ->set_supports_multiple_task_assignment(true);
  request.mutable_eligibility_eval_task_capabilities()
      ->set_supports_native_eets(true);

  std::string uri_suffix = absl::Substitute(
      "/v1/eligibilityevaltasks/$0:request", encoded_population_name);
  ABSL_ASSIGN_OR_RETURN(
      BufferedResponse http_response,
      PerformProtocolRequest(
          http_client, params.allow_localhost, request_creator, uri_suffix, {},
          HttpRequest::Method::kPost, request.SerializeAsString(),
          /*is_protobuf_encoded=*/true, token, logger));

  EligibilityEvalTaskResponse response_proto;
  if (!response_proto.ParseFromString(http_response.body)) {
    return InvalidResponseError("Failed to parse EligibilityEvalTaskResponse",
                                logger);
  }
  return response_proto;
}

absl::StatusOr<PopulationEligibilitySpec> FetchPopulationEligibilitySpec(
    HttpClient& http_client, bool allow_localhost,
    absl::string_view population_name, const Resource& spec_resource,
    const CancellationToken& token, DiagnosticLogger& logger) {
  ABSL_ASSIGN_OR_RETURN(std::string serialized_spec,
                        FetchResource(http_client, allow_localhost,
                                      spec_resource, token, logger));
  if (serialized_spec.empty()) {
    return MissingFieldError(
        absl::StrCat("Empty population eligibility spec for population ",
                     population_name),
        logger);
  }
  PopulationEligibilitySpec pop_spec;
  if (!pop_spec.ParseFromString(serialized_spec)) {
    return InvalidResponseError("Failed to parse PopulationEligibilitySpec",
                                logger);
  }
  return pop_spec;
}

std::vector<std::string> ExtractMultipleTaskNames(
    const PopulationEligibilitySpec& pop_spec) {
  std::vector<std::string> task_names;
  absl::flat_hash_set<std::string> seen_task_names;
  for (const PopulationEligibilitySpec::TaskInfo& task_info :
       pop_spec.task_info()) {
    // Single task assignment does not support confidential aggregation.
    if (task_info.task_assignment_mode() !=
            PopulationEligibilitySpec::TaskInfo::
                TASK_ASSIGNMENT_MODE_MULTIPLE ||
        task_info.task_name().empty()) {
      continue;
    }
    if (seen_task_names.insert(task_info.task_name()).second) {
      task_names.push_back(task_info.task_name());
    }
  }
  return task_names;
}

}  // namespace

absl::StatusOr<EligibilityEvalResult> PerformEligibilityEvalCheckin(
    const EligibilityEvalCheckinParams& params, HttpClient& http_client,
    absl::string_view population_name, const CancellationToken& token,
    DiagnosticLogger& logger) {
  if (population_name.empty() || population_name == "." ||
      population_name == "..") {
    logger.LogCode(DiagnosticCode::kErrorRequestCreation);
    return absl::InvalidArgumentError(
        "population_name must be a non-empty path segment");
  }
  ForwardingInfo base_forwarding_info;
  base_forwarding_info.set_target_uri_prefix(params.server_uri);
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<ProtocolRequestCreator> request_creator,
      CheckRequestCreation(
          ProtocolRequestCreator::Create(params.api_key, base_forwarding_info),
          logger));
  ABSL_ASSIGN_OR_RETURN(
      std::string encoded_population_name,
      CheckRequestCreation(EncodeUriSinglePathSegment(population_name),
                           logger));

  ABSL_ASSIGN_OR_RETURN(
      EligibilityEvalTaskResponse response_proto,
      RequestEligibilityEvalTask(params, http_client, *request_creator,
                                 population_name, encoded_population_name,
                                 token, logger));

  EligibilityEvalResult result;
  if (response_proto.has_rejection_info()) {
    logger.LogCode(DiagnosticCode::kInfoCheckinRejected);
    return result;
  }
  if (response_proto.has_no_eligibility_eval_configured()) {
    logger.LogCode(DiagnosticCode::kErrorNoEligibilityEvalConfigured);
    return absl::FailedPreconditionError(absl::StrCat(
        "Server returned no_eligibility_eval_configured for population ",
        population_name,
        "; multiple task assignment requires a population eligibility spec"));
  }
  if (!response_proto.has_eligibility_eval_task()) {
    return MissingFieldError(
        absl::StrCat(
            "EligibilityEvalTaskResponse has no result set for population ",
            population_name),
        logger);
  }
  if (!response_proto.eligibility_eval_task()
           .has_population_eligibility_spec()) {
    return MissingFieldError(
        absl::StrCat(
            "EligibilityEvalTask has no population eligibility spec for "
            "population ",
            population_name),
        logger);
  }
  if (response_proto.session_id().empty()) {
    return MissingFieldError(
        absl::StrCat(
            "EligibilityEvalTaskResponse missing session_id for population ",
            population_name),
        logger);
  }

  result.session_id = response_proto.session_id();
  ABSL_ASSIGN_OR_RETURN(
      result.forwarding_info,
      ResolveForwardingInfo(params.server_uri,
                            response_proto.task_assignment_forwarding_info(),
                            logger));

  ABSL_ASSIGN_OR_RETURN(
      PopulationEligibilitySpec pop_spec,
      FetchPopulationEligibilitySpec(
          http_client, params.allow_localhost, population_name,
          response_proto.eligibility_eval_task().population_eligibility_spec(),
          token, logger));
  // Client-side eligibility policies (including SWOR) are not evaluated because
  // confidential compute uses privacy IDs instead, and :reportresult is omitted
  // because the server treats it as a no-op.
  result.multiple_task_names = ExtractMultipleTaskNames(pop_spec);
  return result;
}

}  // namespace fcp::client::confidentialcompute::internal
