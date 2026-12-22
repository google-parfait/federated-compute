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
#include "fcp/client/confidentialcompute/fetch/confidential_compute_workload_set_fetcher.h"

#include <memory>
#include <string>
#include <utility>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/fetch/internal/eligibility_eval_checkin.h"
#include "fcp/client/confidentialcompute/fetch/internal/plan_parser.h"
#include "fcp/client/confidentialcompute/fetch/internal/start_data_upload.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"
#include "fcp/client/confidentialcompute/http/http_client.h"
#include "fcp/client/confidentialcompute/internal/http/http_util.h"
#include "fcp/client/confidentialcompute/internal/http/protocol.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/client/http/http_client_util.h"
#include "fcp/protos/confidentialcompute/signed_endorsements.pb.h"
#include "fcp/protos/federatedcompute/common.pb.h"
#include "fcp/protos/federatedcompute/task_assignments.pb.h"

namespace fcp::client::confidentialcompute {
namespace {

using ::fcp::client::confidentialcompute::internal::BufferedResponse;
using ::fcp::client::confidentialcompute::internal::CheckRequestCreation;
using ::fcp::client::confidentialcompute::internal::
    EligibilityEvalCheckinParams;
using ::fcp::client::confidentialcompute::internal::EligibilityEvalResult;
using ::fcp::client::confidentialcompute::internal::ExtractPlanInfo;
using ::fcp::client::confidentialcompute::internal::FetchResource;
using ::fcp::client::confidentialcompute::internal::InvalidResponseError;
using ::fcp::client::confidentialcompute::internal::MissingFieldError;
using ::fcp::client::confidentialcompute::internal::
    PerformEligibilityEvalCheckin;
using ::fcp::client::confidentialcompute::internal::PerformProtocolRequest;
using ::fcp::client::confidentialcompute::internal::PlanInfo;
using ::fcp::client::confidentialcompute::internal::ProtocolRequestCreator;
using ::fcp::client::confidentialcompute::internal::ResolveForwardingInfo;
using ::fcp::client::confidentialcompute::internal::StartDataUpload;
using ::fcp::client::confidentialcompute::internal::StartDataUploadParams;
using ::fcp::client::confidentialcompute::internal::UploadSession;
using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::DiagnosticLogger;
using ::fcp::client::diagnostics::NoOpDiagnosticLogger;
using ::fcp::client::http::EncodeUriSinglePathSegment;
using ::google::internal::federatedcompute::v1::ForwardingInfo;
using ::google::internal::federatedcompute::v1::
    PerformMultipleTaskAssignmentsRequest;
using ::google::internal::federatedcompute::v1::
    PerformMultipleTaskAssignmentsResponse;
using ::google::internal::federatedcompute::v1::TaskAssignment;

using Params = ConfidentialComputeWorkloadSetFetcher::Params;

absl::StatusOr<WorkloadSet> ResolveWorkloadSet(
    const Params& params, HttpClient& http_client,
    absl::string_view log_source_name,
    absl::string_view task_assignment_base_uri,
    const TaskAssignment& task_assignment, const CancellationToken& token,
    DiagnosticLogger& logger) {
  if (!task_assignment.has_confidential_aggregation_info()) {
    logger.LogCode(DiagnosticCode::kErrorNotConfidentialAggregation);
    return absl::InvalidArgumentError(
        "TaskAssignment does not use confidential aggregation");
  }
  if (task_assignment.aggregation_id().empty() ||
      task_assignment.authorization_token().empty()) {
    return MissingFieldError(
        "TaskAssignment is missing aggregation_id or authorization_token",
        logger);
  }

  // Validate the plan and endorsements before opening an upload session so
  // failures here don't leave an open session behind.
  ABSL_ASSIGN_OR_RETURN(std::string serialized_plan,
                        FetchResource(http_client, params.allow_localhost,
                                      task_assignment.plan(), token, logger));
  ABSL_ASSIGN_OR_RETURN(PlanInfo plan_info,
                        ExtractPlanInfo(serialized_plan, logger));
  ABSL_ASSIGN_OR_RETURN(
      std::string serialized_signed_endorsements,
      FetchResource(
          http_client, params.allow_localhost,
          task_assignment.confidential_aggregation_info().signed_endorsements(),
          token, logger));
  fcp::confidentialcompute::SignedEndorsements signed_endorsements;
  if (!signed_endorsements.ParseFromString(serialized_signed_endorsements)) {
    return InvalidResponseError("Failed to parse SignedEndorsements", logger);
  }
  if (!signed_endorsements.has_pipeline_configuration()) {
    return MissingFieldError(
        "SignedEndorsements missing pipeline_configuration", logger);
  }
  ABSL_ASSIGN_OR_RETURN(
      ForwardingInfo aggregation_data_forwarding_info,
      ResolveForwardingInfo(task_assignment_base_uri,
                            task_assignment.aggregation_data_forwarding_info(),
                            logger));

  ABSL_ASSIGN_OR_RETURN(
      UploadSession session,
      StartDataUpload(
          StartDataUploadParams{.api_key = params.api_key,
                                .allow_localhost = params.allow_localhost},
          http_client, task_assignment.aggregation_id(),
          task_assignment.authorization_token(),
          aggregation_data_forwarding_info, token, logger));

  return WorkloadSet(
      std::string(log_source_name), task_assignment.task_name(),
      std::move(plan_info.output_vector_names), plan_info.min_output_row_count,
      UnverifiedEncryptionKey{
          .signed_encryption_key =
              std::move(*session.encryption_config.mutable_encryption_key()),
          .signed_pipeline_configuration =
              std::move(*signed_endorsements.mutable_pipeline_configuration()),
      },
      std::move(session.tokens), plan_info.privacy_id_mode);
}

absl::StatusOr<FetchResult> PerformMultipleTaskAssignments(
    const Params& params, HttpClient& http_client,
    absl::string_view population_name,
    const EligibilityEvalResult& eligibility_result,
    absl::Span<const std::string> task_names, const CancellationToken& token,
    DiagnosticLogger& logger) {
  if (token.IsCanceled()) {
    return absl::CancelledError("Fetch canceled");
  }
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<ProtocolRequestCreator> request_creator,
      CheckRequestCreation(
          ProtocolRequestCreator::Create(params.api_key,
                                         eligibility_result.forwarding_info),
          logger));

  PerformMultipleTaskAssignmentsRequest request;
  request.set_population_name(population_name);
  request.set_session_id(eligibility_result.session_id);
  request.mutable_client_version()->set_version_code(params.client_version);
  if (params.attestation_measurement_provider != nullptr) {
    // Bound to the check-in session ID so it cannot be replayed across
    // sessions.
    absl::StatusOr<std::string> measurement =
        params.attestation_measurement_provider->GetMeasurement(
            population_name, eligibility_result.session_id, token);
    if (!measurement.ok()) {
      if (token.IsCanceled()) {
        return absl::CancelledError("Fetch canceled");
      }
      logger.LogCode(DiagnosticCode::kErrorAttestationMeasurement);
      return absl::Status(
          measurement.status().code(),
          absl::StrCat("Attestation measurement provider failed: ",
                       measurement.status().message()));
    }
    if (!measurement->empty()) {
      request.mutable_attestation_measurement()->set_value(
          *std::move(measurement));
    }
  }
  internal::AddSupportedResourceCompressionFormats(
      *request.mutable_resource_capabilities());
  request.mutable_resource_capabilities()
      ->set_supports_confidential_aggregation(true);
  request.mutable_resource_capabilities()
      ->set_supports_attestation_transparency_verifier(true);
  for (const std::string& task_name : task_names) {
    request.add_task_names(task_name);
  }

  ABSL_ASSIGN_OR_RETURN(
      std::string encoded_population_name,
      CheckRequestCreation(EncodeUriSinglePathSegment(population_name),
                           logger));
  ABSL_ASSIGN_OR_RETURN(
      std::string encoded_session_id,
      CheckRequestCreation(
          EncodeUriSinglePathSegment(eligibility_result.session_id), logger));
  std::string uri_suffix =
      absl::Substitute("/v1/populations/$0/taskassignments/$1:performmultiple",
                       encoded_population_name, encoded_session_id);

  ABSL_ASSIGN_OR_RETURN(
      BufferedResponse http_response,
      PerformProtocolRequest(
          http_client, params.allow_localhost, *request_creator, uri_suffix, {},
          HttpRequest::Method::kPost, request.SerializeAsString(),
          /*is_protobuf_encoded=*/true, token, logger));

  PerformMultipleTaskAssignmentsResponse response_proto;
  if (!response_proto.ParseFromString(http_response.body)) {
    return InvalidResponseError(
        "Failed to parse PerformMultipleTaskAssignmentsResponse", logger);
  }

  FetchResult result;
  const absl::flat_hash_set<absl::string_view> requested_task_names(
      task_names.begin(), task_names.end());
  absl::flat_hash_set<std::string> assigned_task_names;
  auto skip = [&](const TaskAssignment& task_assignment, DiagnosticCode code,
                  absl::string_view reason) {
    logger.LogCode(code);
    result.failed_workload_sets.push_back(
        {.name = task_assignment.task_name(),
         .status = absl::InvalidArgumentError(reason)});
  };
  for (const TaskAssignment& task_assignment :
       response_proto.task_assignments()) {
    const std::string& task_name = task_assignment.task_name();
    if (task_name.empty()) {
      skip(task_assignment, DiagnosticCode::kErrorTaskAssignmentEmptyName,
           "Task assignment without a task name");
      continue;
    }
    if (!requested_task_names.contains(task_name)) {
      skip(task_assignment, DiagnosticCode::kErrorTaskAssignmentNotRequested,
           absl::StrCat("Task assignment for task '", task_name,
                        "', which wasn't requested"));
      continue;
    }
    if (!assigned_task_names.insert(task_name).second) {
      skip(
          task_assignment, DiagnosticCode::kErrorTaskAssignmentDuplicate,
          absl::StrCat("Duplicate task assignment for task '", task_name, "'"));
      continue;
    }
    if (token.IsCanceled()) {
      result.failed_workload_sets.push_back(
          {.name = task_assignment.task_name(),
           .status = absl::CancelledError("Fetch canceled")});
      continue;
    }
    absl::StatusOr<WorkloadSet> workload_set = ResolveWorkloadSet(
        params, http_client, population_name,
        eligibility_result.forwarding_info.target_uri_prefix(), task_assignment,
        token, logger);
    if (workload_set.ok()) {
      result.workload_sets.push_back(*std::move(workload_set));
    } else {
      result.failed_workload_sets.push_back(
          {.name = task_assignment.task_name(),
           .status = workload_set.status()});
    }
  }
  return result;
}

}  // namespace

ConfidentialComputeWorkloadSetFetcher::ConfidentialComputeWorkloadSetFetcher(
    Params params)
    : params_(std::move(params)) {
  if (params_.diagnostic_logger == nullptr) {
    params_.diagnostic_logger = std::make_shared<NoOpDiagnosticLogger>();
  }
}

absl::StatusOr<FetchResult> ConfidentialComputeWorkloadSetFetcher::Fetch(
    absl::string_view log_source_name, const CancellationToken& token) {
  DiagnosticLogger& logger = *params_.diagnostic_logger;
  if (params_.server_uri.empty() || params_.http_client_factory == nullptr) {
    logger.LogCode(DiagnosticCode::kErrorFetcherMissingDependency);
    return absl::FailedPreconditionError(
        "ConfidentialComputeWorkloadSetFetcher requires server_uri and "
        "http_client_factory");
  }
  if (token.IsCanceled()) {
    return absl::CancelledError("Fetch canceled");
  }
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<HttpClient> client,
      internal::CreateHttpClient(*params_.http_client_factory, logger));
  ABSL_ASSIGN_OR_RETURN(EligibilityEvalResult eligibility_result,
                        PerformEligibilityEvalCheckin(
                            EligibilityEvalCheckinParams{
                                .server_uri = params_.server_uri,
                                .api_key = params_.api_key,
                                .client_version = params_.client_version,
                                .allow_localhost = params_.allow_localhost,
                            },
                            *client, log_source_name, token, logger));

  FetchResult result;
  if (!eligibility_result.multiple_task_names.empty()) {
    // Only check-in failure fails Fetch(); a failed task assignment request is
    // reported as an unnamed failed workload set.
    absl::StatusOr<FetchResult> assignment_result =
        PerformMultipleTaskAssignments(
            params_, *client, log_source_name, eligibility_result,
            eligibility_result.multiple_task_names, token, logger);
    if (assignment_result.ok()) {
      result = *std::move(assignment_result);
    } else {
      result.failed_workload_sets.push_back(
          {.name = "", .status = assignment_result.status()});
    }
  }
  return result;
}

}  // namespace fcp::client::confidentialcompute
