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
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "google/longrunning/operations.pb.h"
#include "google/protobuf/any.pb.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "fcp/client/confidentialcompute/common/attestation_measurement_provider.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"
#include "fcp/client/confidentialcompute/http/http_client.h"
#include "fcp/client/confidentialcompute/http/http_client_factory.h"
#include "fcp/client/confidentialcompute/internal/http/fake_http_server.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/client/diagnostics/test_diagnostic_loggers.h"
#include "fcp/confidentialcompute/constants.h"
#include "fcp/protos/confidentialcompute/signed_endorsements.pb.h"
#include "fcp/protos/data_type.pb.h"
#include "fcp/protos/federatedcompute/confidential_aggregations.pb.h"
#include "fcp/protos/federatedcompute/confidential_encryption_config.pb.h"
#include "fcp/protos/federatedcompute/eligibility_eval_tasks.pb.h"
#include "fcp/protos/federatedcompute/task_assignments.pb.h"
#include "fcp/protos/plan.pb.h"
#include "fcp/protos/population_eligibility_spec.pb.h"

namespace fcp::client::confidentialcompute {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::fcp::client::confidentialcompute::internal::FakeHttpServer;
using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::RecordingDiagnosticLogger;
using ::fcp::confidentialcompute::SignedEndorsements;
using ::google::internal::federated::plan::ClientOnlyPlan;
using ::google::internal::federated::plan::DataType;
using ::google::internal::federated::plan::ExampleQuerySpec;
using ::google::internal::federated::plan::PopulationEligibilitySpec;
using ::google::internal::federatedcompute::v1::ConfidentialEncryptionConfig;
using ::google::internal::federatedcompute::v1::EligibilityEvalTaskResponse;
using ::google::internal::federatedcompute::v1::
    PerformMultipleTaskAssignmentsRequest;
using ::google::internal::federatedcompute::v1::
    PerformMultipleTaskAssignmentsResponse;
using ::google::internal::federatedcompute::v1::
    StartConfidentialAggregationDataUploadResponse;
using ::google::internal::federatedcompute::v1::TaskAssignment;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Pair;
using ::testing::SizeIs;

class FakeAttestationMeasurementProvider
    : public AttestationMeasurementProvider {
 public:
  explicit FakeAttestationMeasurementProvider(
      absl::AnyInvocable<absl::StatusOr<std::string>(
          absl::string_view, absl::string_view, const CancellationToken&) const>
          callback)
      : callback_(std::move(callback)) {}

  absl::StatusOr<std::string> GetMeasurement(
      absl::string_view log_source_name, absl::string_view content_binding,
      const CancellationToken& token) const override {
    return callback_(log_source_name, content_binding, token);
  }

 private:
  absl::AnyInvocable<absl::StatusOr<std::string>(
      absl::string_view, absl::string_view, const CancellationToken&) const>
      callback_;
};

class NullHttpClientFactory : public HttpClientFactory {
 public:
  std::unique_ptr<HttpClient> CreateHttpClient() const override {
    return nullptr;
  }
};

std::vector<FakeHttpServer::Request> RequestsTo(const FakeHttpServer& server,
                                                absl::string_view uri_part) {
  std::vector<FakeHttpServer::Request> matching;
  for (const FakeHttpServer::Request& request : server.requests()) {
    if (absl::StrContains(request.uri, uri_part)) {
      matching.push_back(request);
    }
  }
  return matching;
}

ClientOnlyPlan MakePlan(bool with_privacy_id_config = false) {
  ClientOnlyPlan plan;
  ExampleQuerySpec* spec = plan.mutable_phase()->mutable_example_query_spec();
  ExampleQuerySpec::ExampleQuery* query = spec->add_example_queries();
  query->set_min_output_row_count(5);
  ExampleQuerySpec::OutputVectorSpec output;
  output.set_vector_name(fcp::confidential_compute::kPrivateLoggerEntryKey);
  output.set_data_type(DataType::STRING);
  (*query->mutable_output_vector_specs())["out"] = output;
  if (with_privacy_id_config) {
    spec->mutable_privacy_id_config();
  }
  return plan;
}

TaskAssignment MakeTaskAssignment(
    absl::string_view task_name, const ClientOnlyPlan& plan,
    const SignedEndorsements& signed_endorsements,
    absl::string_view base_uri = "https://server") {
  TaskAssignment assignment;
  assignment.set_task_name(task_name);
  assignment.set_aggregation_id(absl::StrCat("agg-", task_name));
  assignment.set_authorization_token(absl::StrCat("auth-", task_name));
  assignment.mutable_plan()->mutable_inline_resource()->set_data(
      plan.SerializeAsString());
  assignment.mutable_confidential_aggregation_info()
      ->mutable_signed_endorsements()
      ->mutable_inline_resource()
      ->set_data(signed_endorsements.SerializeAsString());
  assignment.mutable_aggregation_data_forwarding_info()->set_target_uri_prefix(
      base_uri);
  return assignment;
}

EligibilityEvalTaskResponse MakeCheckInResponse(
    const std::vector<std::string>& multiple_task_names,
    absl::string_view forwarding_prefix = "/assign") {
  PopulationEligibilitySpec spec;
  for (const std::string& name : multiple_task_names) {
    PopulationEligibilitySpec::TaskInfo* task_info = spec.add_task_info();
    task_info->set_task_name(name);
    task_info->set_task_assignment_mode(
        PopulationEligibilitySpec::TaskInfo::TASK_ASSIGNMENT_MODE_MULTIPLE);
  }
  EligibilityEvalTaskResponse check_in;
  check_in.set_session_id("session");
  check_in.mutable_task_assignment_forwarding_info()->set_target_uri_prefix(
      forwarding_prefix);
  check_in.mutable_eligibility_eval_task()
      ->mutable_population_eligibility_spec()
      ->mutable_inline_resource()
      ->set_data(spec.SerializeAsString());
  return check_in;
}

ConfidentialEncryptionConfig DefaultEncryptionConfig() {
  ConfidentialEncryptionConfig config;
  config.mutable_encryption_key()->set_payload("test-key");
  return config;
}

SignedEndorsements DefaultSignedEndorsements() {
  SignedEndorsements endorsements;
  endorsements.mutable_pipeline_configuration()->set_payload("pipeline-config");
  return endorsements;
}

std::string MakeDoneStartOperation(
    const ConfidentialEncryptionConfig& encryption_config =
        DefaultEncryptionConfig(),
    absl::string_view base_uri = "https://server") {
  StartConfidentialAggregationDataUploadResponse start_response;
  start_response.set_client_token("client_token");
  start_response.mutable_resource()->set_resource_name("resource");
  start_response.mutable_resource()
      ->mutable_data_upload_forwarding_info()
      ->set_target_uri_prefix(base_uri);
  start_response.mutable_aggregation_protocol_forwarding_info()
      ->set_target_uri_prefix(base_uri);
  start_response.mutable_encryption_config()
      ->mutable_inline_resource()
      ->set_data(encryption_config.SerializeAsString());
  google::longrunning::Operation operation;
  operation.set_done(true);
  operation.mutable_response()->PackFrom(start_response);
  return operation.SerializeAsString();
}

std::shared_ptr<FakeHttpServer> ServerWithAssignments(
    const std::vector<std::string>& eligible_tasks,
    const PerformMultipleTaskAssignmentsResponse& assignments,
    const ConfidentialEncryptionConfig& encryption_config =
        DefaultEncryptionConfig(),
    absl::string_view base_uri = "https://server") {
  std::string check_in =
      MakeCheckInResponse(eligible_tasks, base_uri).SerializeAsString();
  std::string assignments_body = assignments.SerializeAsString();
  std::string start_operation =
      MakeDoneStartOperation(encryption_config, base_uri);
  return std::make_shared<FakeHttpServer>(
      [check_in = std::move(check_in),
       assignments_body = std::move(assignments_body),
       start_operation =
           std::move(start_operation)](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        if (absl::StrContains(request.uri, ":performmultiple")) {
          return FakeHttpServer::Response{.code = 200,
                                          .body = assignments_body};
        }
        if (absl::StrContains(request.uri, ":startdataupload")) {
          return FakeHttpServer::Response{.code = 200, .body = start_operation};
        }
        return FakeHttpServer::Response{.code = 200, .body = check_in};
      });
}

class ConfidentialComputeWorkloadSetFetcherTest : public ::testing::Test {
 protected:
  std::unique_ptr<ConfidentialComputeWorkloadSetFetcher> CreateFetcher(
      std::shared_ptr<FakeHttpServer> server,
      std::shared_ptr<AttestationMeasurementProvider>
          attestation_measurement_provider = nullptr,
      std::string server_uri = "https://server", bool allow_localhost = false,
      std::string client_version = "v1") {
    return std::make_unique<ConfidentialComputeWorkloadSetFetcher>(
        ConfidentialComputeWorkloadSetFetcher::Params{
            .server_uri = std::move(server_uri),
            .api_key = "api_key",
            .client_version = std::move(client_version),
            .attestation_measurement_provider =
                std::move(attestation_measurement_provider),
            .http_client_factory =
                FakeHttpServer::CreateClientFactory(std::move(server)),
            .diagnostic_logger = logger_,
            .allow_localhost = allow_localhost,
        });
  }

  std::shared_ptr<RecordingDiagnosticLogger> logger_ =
      std::make_shared<RecordingDiagnosticLogger>();
};

TEST_F(ConfidentialComputeWorkloadSetFetcherTest,
       MissingDependencyFailsWithFailedPrecondition) {
  ConfidentialComputeWorkloadSetFetcher missing_factory(
      ConfidentialComputeWorkloadSetFetcher::Params{
          .server_uri = "https://server", .diagnostic_logger = logger_});
  EXPECT_THAT(missing_factory.Fetch("population", CancellationToken::Never()),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorFetcherMissingDependency));

  logger_ = std::make_shared<RecordingDiagnosticLogger>();
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  ConfidentialComputeWorkloadSetFetcher missing_uri(
      ConfidentialComputeWorkloadSetFetcher::Params{
          .http_client_factory = FakeHttpServer::CreateClientFactory(server),
          .diagnostic_logger = logger_});
  EXPECT_THAT(missing_uri.Fetch("population", CancellationToken::Never()),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorFetcherMissingDependency));

  logger_ = std::make_shared<RecordingDiagnosticLogger>();
  ConfidentialComputeWorkloadSetFetcher null_client(
      ConfidentialComputeWorkloadSetFetcher::Params{
          .server_uri = "https://server",
          .http_client_factory = std::make_shared<NullHttpClientFactory>(),
          .diagnostic_logger = logger_});
  EXPECT_THAT(null_client.Fetch("population", CancellationToken::Never()),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorHttpClientUnavailable));
}

TEST_F(ConfidentialComputeWorkloadSetFetcherTest, CheckInFailureFailsFetch) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 503};
      });
  EXPECT_THAT(
      CreateFetcher(server)->Fetch("population", CancellationToken::Never()),
      StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorHttpServerError));
}

TEST_F(ConfidentialComputeWorkloadSetFetcherTest,
       RejectedCheckInReturnsEmptyResult) {
  EligibilityEvalTaskResponse response;
  response.mutable_rejection_info();
  auto server = std::make_shared<FakeHttpServer>(
      [body = response.SerializeAsString()](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200, .body = body};
      });
  absl::StatusOr<FetchResult> result =
      CreateFetcher(server)->Fetch("population", CancellationToken::Never());
  ASSERT_THAT(result, IsOk());
  EXPECT_THAT(result->workload_sets, IsEmpty());
  EXPECT_THAT(result->failed_workload_sets, IsEmpty());
  EXPECT_THAT(RequestsTo(*server, ":performmultiple"), IsEmpty());
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kInfoCheckinRejected));
}

TEST_F(ConfidentialComputeWorkloadSetFetcherTest,
       ZeroMultipleAssignmentTasksSkipsTaskAssignment) {
  PopulationEligibilitySpec spec;
  PopulationEligibilitySpec::TaskInfo* single_task = spec.add_task_info();
  single_task->set_task_name("single_only");
  single_task->set_task_assignment_mode(
      PopulationEligibilitySpec::TaskInfo::TASK_ASSIGNMENT_MODE_SINGLE);
  EligibilityEvalTaskResponse check_in;
  check_in.set_session_id("session");
  check_in.mutable_task_assignment_forwarding_info()->set_target_uri_prefix(
      "https://server");
  check_in.mutable_eligibility_eval_task()
      ->mutable_population_eligibility_spec()
      ->mutable_inline_resource()
      ->set_data(spec.SerializeAsString());
  auto server = std::make_shared<FakeHttpServer>(
      [body = check_in.SerializeAsString()](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200, .body = body};
      });
  absl::StatusOr<FetchResult> result =
      CreateFetcher(server)->Fetch("population", CancellationToken::Never());
  ASSERT_THAT(result, IsOk());
  EXPECT_THAT(result->workload_sets, IsEmpty());
  EXPECT_THAT(result->failed_workload_sets, IsEmpty());
  EXPECT_THAT(RequestsTo(*server, ":performmultiple"), IsEmpty());
  EXPECT_THAT(logger_->codes(), IsEmpty());
}

TEST_F(ConfidentialComputeWorkloadSetFetcherTest,
       TaskAssignmentFailureReportedAsUnnamedFailedWorkloadSet) {
  std::string check_in =
      MakeCheckInResponse({"task"}, "https://server").SerializeAsString();
  auto server = std::make_shared<FakeHttpServer>(
      [check_in = std::move(check_in)](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        if (absl::StrContains(request.uri, ":performmultiple")) {
          return FakeHttpServer::Response{.code = 500};
        }
        return FakeHttpServer::Response{.code = 200, .body = check_in};
      });
  absl::StatusOr<FetchResult> result =
      CreateFetcher(server)->Fetch("population", CancellationToken::Never());
  ASSERT_THAT(result, IsOk());
  EXPECT_THAT(result->workload_sets, IsEmpty());
  ASSERT_THAT(result->failed_workload_sets, SizeIs(1));
  EXPECT_EQ(result->failed_workload_sets[0].name, "");
  EXPECT_THAT(result->failed_workload_sets[0].status,
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorHttpServerError));
}

TEST_F(ConfidentialComputeWorkloadSetFetcherTest,
       AttestationMeasurementAttachedToTaskAssignmentAndOmittedWhenEmpty) {
  PerformMultipleTaskAssignmentsResponse assignments;
  *assignments.add_task_assignments() =
      MakeTaskAssignment("task", MakePlan(), DefaultSignedEndorsements());

  std::vector<std::pair<std::string, std::string>> provider_calls;
  auto provider = std::make_shared<FakeAttestationMeasurementProvider>(
      [&provider_calls](
          absl::string_view log_source_name, absl::string_view content_binding,
          const CancellationToken&) -> absl::StatusOr<std::string> {
        provider_calls.emplace_back(std::string(log_source_name),
                                    std::string(content_binding));
        return "measurement";
      });
  std::shared_ptr<FakeHttpServer> server =
      ServerWithAssignments({"task"}, assignments);
  ASSERT_THAT(CreateFetcher(server, provider)
                  ->Fetch("population", CancellationToken::Never()),
              IsOk());
  EXPECT_THAT(provider_calls, ElementsAre(Pair("population", "session")));
  std::vector<FakeHttpServer::Request> requests =
      RequestsTo(*server, ":performmultiple");
  ASSERT_THAT(requests, SizeIs(1));
  PerformMultipleTaskAssignmentsRequest parsed;
  ASSERT_TRUE(parsed.ParseFromString(requests[0].body));
  EXPECT_EQ(parsed.population_name(), "population");
  EXPECT_EQ(parsed.session_id(), "session");
  EXPECT_EQ(parsed.client_version().version_code(), "v1");
  EXPECT_EQ(parsed.attestation_measurement().value(), "measurement");

  auto empty_provider = std::make_shared<FakeAttestationMeasurementProvider>(
      [](absl::string_view, absl::string_view,
         const CancellationToken&) -> absl::StatusOr<std::string> {
        return "";
      });
  std::shared_ptr<FakeHttpServer> server2 =
      ServerWithAssignments({"task"}, assignments);
  ASSERT_THAT(CreateFetcher(server2, empty_provider)
                  ->Fetch("population", CancellationToken::Never()),
              IsOk());
  std::vector<FakeHttpServer::Request> requests2 =
      RequestsTo(*server2, ":performmultiple");
  ASSERT_THAT(requests2, SizeIs(1));
  PerformMultipleTaskAssignmentsRequest parsed2;
  ASSERT_TRUE(parsed2.ParseFromString(requests2[0].body));
  EXPECT_FALSE(parsed2.has_attestation_measurement());
}

TEST_F(ConfidentialComputeWorkloadSetFetcherTest,
       AttestationMeasurementErrorFailsTaskAssignment) {
  std::shared_ptr<FakeHttpServer> server =
      ServerWithAssignments({"task"}, PerformMultipleTaskAssignmentsResponse());
  auto provider = std::make_shared<FakeAttestationMeasurementProvider>(
      [](absl::string_view, absl::string_view,
         const CancellationToken&) -> absl::StatusOr<std::string> {
        return absl::UnavailableError("no measurement");
      });
  absl::StatusOr<FetchResult> result =
      CreateFetcher(server, provider)
          ->Fetch("population", CancellationToken::Never());
  ASSERT_THAT(result, IsOk());
  EXPECT_THAT(result->workload_sets, IsEmpty());
  ASSERT_THAT(result->failed_workload_sets, SizeIs(1));
  EXPECT_EQ(result->failed_workload_sets[0].name, "");
  EXPECT_THAT(result->failed_workload_sets[0].status,
              StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorAttestationMeasurement));
  EXPECT_THAT(RequestsTo(*server, ":performmultiple"), IsEmpty());
}

TEST_F(ConfidentialComputeWorkloadSetFetcherTest,
       TaskAssignmentFilteringRejectsEmptyUnrequestedAndDuplicateNames) {
  PerformMultipleTaskAssignmentsResponse assignments;
  for (absl::string_view name : {"task", "unknown", "task", ""}) {
    *assignments.add_task_assignments() =
        MakeTaskAssignment(name, MakePlan(), DefaultSignedEndorsements());
  }
  std::shared_ptr<FakeHttpServer> server =
      ServerWithAssignments({"task"}, assignments);
  absl::StatusOr<FetchResult> result =
      CreateFetcher(server)->Fetch("population", CancellationToken::Never());
  ASSERT_THAT(result, IsOk());
  EXPECT_THAT(RequestsTo(*server, ":startdataupload"), SizeIs(1));
  ASSERT_THAT(result->workload_sets, SizeIs(1));
  EXPECT_EQ(result->workload_sets[0].name(), "task");

  auto failed = [](absl::string_view name, absl::string_view reason) {
    return AllOf(
        Field(&FailedWorkloadSet::name, std::string(name)),
        Field(&FailedWorkloadSet::status,
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr(reason))));
  };
  EXPECT_THAT(result->failed_workload_sets,
              ElementsAre(failed("unknown", "wasn't requested"),
                          failed("task", "Duplicate"),
                          failed("", "without a task name")));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorTaskAssignmentNotRequested,
                          DiagnosticCode::kErrorTaskAssignmentDuplicate,
                          DiagnosticCode::kErrorTaskAssignmentEmptyName));
}

TEST_F(ConfidentialComputeWorkloadSetFetcherTest,
       ResolveWorkloadSetValidatesConfidentialFieldsAndIsolatesFailures) {
  PerformMultipleTaskAssignmentsResponse assignments;
  // 1. Non-confidential task.
  TaskAssignment* non_conf = assignments.add_task_assignments();
  *non_conf =
      MakeTaskAssignment("non_conf", MakePlan(), DefaultSignedEndorsements());
  non_conf->clear_confidential_aggregation_info();
  // 2. Missing aggregation_id.
  TaskAssignment* no_agg_id = assignments.add_task_assignments();
  *no_agg_id =
      MakeTaskAssignment("no_agg_id", MakePlan(), DefaultSignedEndorsements());
  no_agg_id->clear_aggregation_id();
  // 3. Invalid SignedEndorsements.
  TaskAssignment* bad_endorsements = assignments.add_task_assignments();
  *bad_endorsements = MakeTaskAssignment("bad_endorsements", MakePlan(),
                                         DefaultSignedEndorsements());
  bad_endorsements->mutable_confidential_aggregation_info()
      ->mutable_signed_endorsements()
      ->mutable_inline_resource()
      ->set_data("not a proto");
  // 4. Unset SignedEndorsements resource.
  TaskAssignment* unset_endorsements = assignments.add_task_assignments();
  *unset_endorsements = MakeTaskAssignment("unset_endorsements", MakePlan(),
                                           DefaultSignedEndorsements());
  unset_endorsements->mutable_confidential_aggregation_info()
      ->clear_signed_endorsements();
  // 5. SignedEndorsements missing pipeline_configuration.
  TaskAssignment* missing_pipeline = assignments.add_task_assignments();
  *missing_pipeline =
      MakeTaskAssignment("missing_pipeline", MakePlan(), SignedEndorsements());
  // 6. Valid task (must still succeed despite earlier failures).
  *assignments.add_task_assignments() =
      MakeTaskAssignment("good", MakePlan(), DefaultSignedEndorsements());

  std::shared_ptr<FakeHttpServer> server =
      ServerWithAssignments({"non_conf", "no_agg_id", "bad_endorsements",
                             "unset_endorsements", "missing_pipeline", "good"},
                            assignments);
  absl::StatusOr<FetchResult> result =
      CreateFetcher(server)->Fetch("population", CancellationToken::Never());
  ASSERT_THAT(result, IsOk());
  ASSERT_THAT(result->workload_sets, SizeIs(1));
  EXPECT_EQ(result->workload_sets[0].name(), "good");
  EXPECT_THAT(RequestsTo(*server, ":startdataupload"), SizeIs(1));

  ASSERT_THAT(result->failed_workload_sets, SizeIs(5));
  EXPECT_EQ(result->failed_workload_sets[0].name, "non_conf");
  EXPECT_EQ(result->failed_workload_sets[1].name, "no_agg_id");
  EXPECT_EQ(result->failed_workload_sets[2].name, "bad_endorsements");
  EXPECT_EQ(result->failed_workload_sets[3].name, "unset_endorsements");
  EXPECT_EQ(result->failed_workload_sets[4].name, "missing_pipeline");
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorNotConfidentialAggregation,
                          DiagnosticCode::kErrorResponseMissingField,
                          DiagnosticCode::kErrorInvalidResponse,
                          DiagnosticCode::kErrorResponseMissingField,
                          DiagnosticCode::kErrorResponseMissingField));
}

TEST_F(ConfidentialComputeWorkloadSetFetcherTest,
       PreCanceledTokenReturnsCancelledWithoutCreatingHttpClient) {
  CancellationToken token;
  token.Cancel();
  ConfidentialComputeWorkloadSetFetcher fetcher(
      ConfidentialComputeWorkloadSetFetcher::Params{
          .server_uri = "https://server",
          .http_client_factory = std::make_shared<NullHttpClientFactory>(),
          .diagnostic_logger = logger_,
      });
  EXPECT_THAT(fetcher.Fetch("population", token),
              StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(logger_->codes(), IsEmpty());
}

TEST_F(ConfidentialComputeWorkloadSetFetcherTest,
       CancellationBeforeAndDuringGetMeasurementSkipsLogging) {
  // 1. Canceled right after check-in: GetMeasurement() is never called.
  {
    CancellationToken token;
    std::string check_in =
        MakeCheckInResponse({"task"}, "https://server").SerializeAsString();
    auto server = std::make_shared<FakeHttpServer>(
        [&](const FakeHttpServer::Request&)
            -> std::optional<FakeHttpServer::Response> {
          token.Cancel();
          return FakeHttpServer::Response{.code = 200, .body = check_in};
        });
    bool provider_called = false;
    auto provider = std::make_shared<FakeAttestationMeasurementProvider>(
        [&](absl::string_view, absl::string_view,
            const CancellationToken&) -> absl::StatusOr<std::string> {
          provider_called = true;
          return "measurement";
        });
    absl::StatusOr<FetchResult> result =
        CreateFetcher(server, provider)->Fetch("population", token);
    ASSERT_THAT(result, IsOk());
    EXPECT_FALSE(provider_called);
    EXPECT_THAT(result->workload_sets, IsEmpty());
    ASSERT_THAT(result->failed_workload_sets, SizeIs(1));
    EXPECT_EQ(result->failed_workload_sets[0].name, "");
    EXPECT_THAT(result->failed_workload_sets[0].status,
                StatusIs(absl::StatusCode::kCancelled));
    EXPECT_THAT(RequestsTo(*server, ":performmultiple"), IsEmpty());
    EXPECT_THAT(logger_->codes(), IsEmpty());
  }

  // 2. Canceled during a failing GetMeasurement(): returns CANCELLED without
  // logging kErrorAttestationMeasurement.
  {
    CancellationToken token;
    std::shared_ptr<FakeHttpServer> server = ServerWithAssignments(
        {"task"}, PerformMultipleTaskAssignmentsResponse());
    auto provider = std::make_shared<FakeAttestationMeasurementProvider>(
        [&](absl::string_view, absl::string_view,
            const CancellationToken&) -> absl::StatusOr<std::string> {
          token.Cancel();
          return absl::UnavailableError("interrupted");
        });
    absl::StatusOr<FetchResult> result =
        CreateFetcher(server, provider)->Fetch("population", token);
    ASSERT_THAT(result, IsOk());
    EXPECT_THAT(result->workload_sets, IsEmpty());
    ASSERT_THAT(result->failed_workload_sets, SizeIs(1));
    EXPECT_EQ(result->failed_workload_sets[0].name, "");
    EXPECT_THAT(result->failed_workload_sets[0].status,
                StatusIs(absl::StatusCode::kCancelled));
    EXPECT_THAT(RequestsTo(*server, ":performmultiple"), IsEmpty());
    EXPECT_THAT(logger_->codes(), IsEmpty());
  }
}

TEST_F(ConfidentialComputeWorkloadSetFetcherTest,
       CancellationBetweenTasksMarksRemainingTasksCanceled) {
  PerformMultipleTaskAssignmentsResponse assignments;
  *assignments.add_task_assignments() =
      MakeTaskAssignment("task1", MakePlan(), DefaultSignedEndorsements());
  *assignments.add_task_assignments() =
      MakeTaskAssignment("task2", MakePlan(), DefaultSignedEndorsements());

  CancellationToken token;
  std::string check_in =
      MakeCheckInResponse({"task1", "task2"}, "https://server")
          .SerializeAsString();
  std::string assignments_body = assignments.SerializeAsString();
  std::string start_operation = MakeDoneStartOperation();
  auto server = std::make_shared<FakeHttpServer>(
      [&](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        if (absl::StrContains(request.uri, ":performmultiple")) {
          return FakeHttpServer::Response{.code = 200,
                                          .body = assignments_body};
        }
        if (absl::StrContains(request.uri, ":startdataupload")) {
          token.Cancel();
          return FakeHttpServer::Response{.code = 200, .body = start_operation};
        }
        return FakeHttpServer::Response{.code = 200, .body = check_in};
      });

  absl::StatusOr<FetchResult> result =
      CreateFetcher(server)->Fetch("population", token);
  ASSERT_THAT(result, IsOk());
  ASSERT_THAT(result->workload_sets, SizeIs(1));
  EXPECT_EQ(result->workload_sets[0].name(), "task1");
  ASSERT_THAT(result->failed_workload_sets, SizeIs(1));
  EXPECT_EQ(result->failed_workload_sets[0].name, "task2");
  EXPECT_THAT(result->failed_workload_sets[0].status,
              StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(RequestsTo(*server, ":startdataupload"), SizeIs(1));
  EXPECT_THAT(logger_->codes(), IsEmpty());
}

TEST_F(ConfidentialComputeWorkloadSetFetcherTest,
       EndToEndFetchesMultipleWorkloadSetsIncludingStaticPrivacyId) {
  SignedEndorsements signed_endorsements;
  signed_endorsements.mutable_pipeline_configuration()->set_payload(
      "pipeline configuration");
  ConfidentialEncryptionConfig encryption_config;
  encryption_config.mutable_encryption_key()->set_payload("encryption key");

  PerformMultipleTaskAssignmentsResponse assignments;
  *assignments.add_task_assignments() = MakeTaskAssignment(
      "task_plain", MakePlan(/*with_privacy_id_config=*/false),
      signed_endorsements, "http://localhost:8080");
  *assignments.add_task_assignments() =
      MakeTaskAssignment("task_pid", MakePlan(/*with_privacy_id_config=*/true),
                         signed_endorsements, "http://localhost:8080");

  std::shared_ptr<FakeHttpServer> server =
      ServerWithAssignments({"task_plain", "task_pid"}, assignments,
                            encryption_config, "http://localhost:8080");

  absl::StatusOr<FetchResult> result =
      CreateFetcher(server, /*attestation_measurement_provider=*/nullptr,
                    "http://localhost:8080", /*allow_localhost=*/true)
          ->Fetch("population", CancellationToken::Never());
  ASSERT_THAT(result, IsOk());
  EXPECT_THAT(result->failed_workload_sets, IsEmpty());
  ASSERT_THAT(result->workload_sets, SizeIs(2));

  const WorkloadSet& plain = result->workload_sets[0];
  EXPECT_EQ(plain.log_source_name(), "population");
  EXPECT_EQ(plain.name(), "task_plain");
  EXPECT_THAT(plain.output_vector_names(),
              ElementsAre(Pair(
                  "out", fcp::confidential_compute::kPrivateLoggerEntryKey)));
  EXPECT_EQ(plain.min_output_row_count(), 5);
  EXPECT_EQ(plain.privacy_id_mode(), PrivacyIdMode::kNone);
  EXPECT_EQ(plain.unverified_encryption_key().signed_encryption_key.payload(),
            "encryption key");
  EXPECT_EQ(
      plain.unverified_encryption_key().signed_pipeline_configuration.payload(),
      "pipeline configuration");
  EXPECT_EQ(plain.upload_tokens().aggregation_id, "agg-task_plain");
  EXPECT_EQ(plain.upload_tokens().client_token, "client_token");
  EXPECT_EQ(plain.upload_tokens().resource_name, "resource");

  const WorkloadSet& pid = result->workload_sets[1];
  EXPECT_EQ(pid.name(), "task_pid");
  EXPECT_EQ(pid.privacy_id_mode(), PrivacyIdMode::kStatic);
  EXPECT_EQ(pid.upload_tokens().aggregation_id, "agg-task_pid");
  EXPECT_THAT(logger_->codes(), IsEmpty());
}

}  // namespace
}  // namespace fcp::client::confidentialcompute
