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
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/internal/http/fake_http_server.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/client/diagnostics/test_diagnostic_loggers.h"
#include "fcp/protos/federatedcompute/common.pb.h"
#include "fcp/protos/federatedcompute/eligibility_eval_tasks.pb.h"
#include "fcp/protos/population_eligibility_spec.pb.h"

namespace fcp::client::confidentialcompute::internal {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::RecordingDiagnosticLogger;
using ::google::internal::federated::plan::PopulationEligibilitySpec;
using ::google::internal::federatedcompute::v1::EligibilityEvalTaskRequest;
using ::google::internal::federatedcompute::v1::EligibilityEvalTaskResponse;
using ::google::internal::federatedcompute::v1::ResourceCompressionFormat;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::SizeIs;

EligibilityEvalCheckinParams DefaultParams() {
  return EligibilityEvalCheckinParams{
      .server_uri = "https://server",
      .api_key = "api_key",
      .client_version = "v1",
  };
}

TEST(EligibilityEvalCheckinTest,
     ChecksInResolvesForwardingAndFiltersMultipleTasks) {
  PopulationEligibilitySpec spec;
  auto* single = spec.add_task_info();
  single->set_task_name("single_task");
  single->set_task_assignment_mode(
      PopulationEligibilitySpec::TaskInfo::TASK_ASSIGNMENT_MODE_SINGLE);
  auto* multi1 = spec.add_task_info();
  multi1->set_task_name("task_a");
  multi1->set_task_assignment_mode(
      PopulationEligibilitySpec::TaskInfo::TASK_ASSIGNMENT_MODE_MULTIPLE);
  auto* multi_dup = spec.add_task_info();
  multi_dup->set_task_name("task_a");
  multi_dup->set_task_assignment_mode(
      PopulationEligibilitySpec::TaskInfo::TASK_ASSIGNMENT_MODE_MULTIPLE);
  auto* multi_empty = spec.add_task_info();
  multi_empty->set_task_name("");
  multi_empty->set_task_assignment_mode(
      PopulationEligibilitySpec::TaskInfo::TASK_ASSIGNMENT_MODE_MULTIPLE);
  auto* multi2 = spec.add_task_info();
  multi2->set_task_name("task_b");
  multi2->set_task_assignment_mode(
      PopulationEligibilitySpec::TaskInfo::TASK_ASSIGNMENT_MODE_MULTIPLE);

  EligibilityEvalTaskResponse response;
  response.set_session_id("session_1");
  response.mutable_task_assignment_forwarding_info()->set_target_uri_prefix(
      "/forwarded");
  response.mutable_eligibility_eval_task()
      ->mutable_population_eligibility_spec()
      ->mutable_inline_resource()
      ->set_data(spec.SerializeAsString());

  auto server = std::make_shared<FakeHttpServer>(
      [body = response.SerializeAsString()](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200, .body = body};
      });

  RecordingDiagnosticLogger logger;
  absl::StatusOr<EligibilityEvalResult> result = PerformEligibilityEvalCheckin(
      DefaultParams(), *FakeHttpServer::CreateClient(server), "pop/1",
      CancellationToken::Never(), logger);
  ASSERT_THAT(result, IsOk());
  EXPECT_EQ(result->session_id, "session_1");
  EXPECT_EQ(result->forwarding_info.target_uri_prefix(),
            "https://server/forwarded");
  EXPECT_THAT(result->multiple_task_names, ElementsAre("task_a", "task_b"));
  EXPECT_THAT(logger.codes(), IsEmpty());

  std::vector<FakeHttpServer::Request> requests = server->requests();
  ASSERT_THAT(requests, SizeIs(1));
  EXPECT_THAT(requests[0].uri,
              HasSubstr("/v1/eligibilityevaltasks/pop%2F1:request"));
  EligibilityEvalTaskRequest parsed;
  ASSERT_TRUE(parsed.ParseFromString(requests[0].body));
  EXPECT_EQ(parsed.population_name(), "pop/1");
  EXPECT_EQ(parsed.client_version().version_code(), "v1");
  EXPECT_TRUE(parsed.eligibility_eval_task_capabilities()
                  .supports_multiple_task_assignment());
  EXPECT_TRUE(
      parsed.eligibility_eval_task_capabilities().supports_native_eets());
  EXPECT_TRUE(
      parsed.resource_capabilities().supports_confidential_aggregation());
  EXPECT_TRUE(parsed.resource_capabilities()
                  .supports_attestation_transparency_verifier());
  EXPECT_THAT(
      parsed.resource_capabilities().supported_compression_formats(),
      ElementsAre(ResourceCompressionFormat::RESOURCE_COMPRESSION_FORMAT_GZIP));
}

TEST(EligibilityEvalCheckinTest, RejectedCheckInReturnsEmptyAndLogsInfo) {
  EligibilityEvalTaskResponse response;
  response.mutable_rejection_info();
  auto server = std::make_shared<FakeHttpServer>(
      [body = response.SerializeAsString()](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200, .body = body};
      });

  RecordingDiagnosticLogger logger;
  absl::StatusOr<EligibilityEvalResult> result = PerformEligibilityEvalCheckin(
      DefaultParams(), *FakeHttpServer::CreateClient(server), "population",
      CancellationToken::Never(), logger);
  ASSERT_THAT(result, IsOk());
  EXPECT_THAT(result->session_id, IsEmpty());
  EXPECT_THAT(result->multiple_task_names, IsEmpty());
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kInfoCheckinRejected));
}

TEST(EligibilityEvalCheckinTest, NoEligibilityEvalConfiguredFails) {
  EligibilityEvalTaskResponse response;
  response.mutable_no_eligibility_eval_configured();
  auto server = std::make_shared<FakeHttpServer>(
      [body = response.SerializeAsString()](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200, .body = body};
      });

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(PerformEligibilityEvalCheckin(
                  DefaultParams(), *FakeHttpServer::CreateClient(server),
                  "population", CancellationToken::Never(), logger),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorNoEligibilityEvalConfigured));
}

TEST(EligibilityEvalCheckinTest, UnparseableAndMissingFieldsFail) {
  auto run = [](std::string body, DiagnosticCode expected_code) {
    auto server = std::make_shared<FakeHttpServer>(
        [body = std::move(body)](const FakeHttpServer::Request&)
            -> std::optional<FakeHttpServer::Response> {
          return FakeHttpServer::Response{.code = 200, .body = body};
        });
    RecordingDiagnosticLogger logger;
    EXPECT_THAT(PerformEligibilityEvalCheckin(
                    DefaultParams(), *FakeHttpServer::CreateClient(server),
                    "population", CancellationToken::Never(), logger),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(logger.codes(), ElementsAre(expected_code));
  };

  run("not a proto", DiagnosticCode::kErrorInvalidResponse);

  EligibilityEvalTaskResponse no_result;
  no_result.set_session_id("s");
  no_result.mutable_task_assignment_forwarding_info()->set_target_uri_prefix(
      "https://server");
  run(no_result.SerializeAsString(),
      DiagnosticCode::kErrorResponseMissingField);

  EligibilityEvalTaskResponse no_spec = no_result;
  no_spec.mutable_eligibility_eval_task();
  run(no_spec.SerializeAsString(), DiagnosticCode::kErrorResponseMissingField);

  EligibilityEvalTaskResponse empty_spec = no_result;
  empty_spec.mutable_eligibility_eval_task()
      ->mutable_population_eligibility_spec()
      ->mutable_inline_resource()
      ->set_data("");
  run(empty_spec.SerializeAsString(),
      DiagnosticCode::kErrorResponseMissingField);

  EligibilityEvalTaskResponse bad_spec = no_result;
  bad_spec.mutable_eligibility_eval_task()
      ->mutable_population_eligibility_spec()
      ->mutable_inline_resource()
      ->set_data("not a spec");
  run(bad_spec.SerializeAsString(), DiagnosticCode::kErrorInvalidResponse);

  PopulationEligibilitySpec valid_spec;
  valid_spec.add_task_info()->set_task_name("task_a");
  EligibilityEvalTaskResponse missing_session = no_result;
  missing_session.clear_session_id();
  missing_session.mutable_eligibility_eval_task()
      ->mutable_population_eligibility_spec()
      ->mutable_inline_resource()
      ->set_data(valid_spec.SerializeAsString());
  run(missing_session.SerializeAsString(),
      DiagnosticCode::kErrorResponseMissingField);
}

TEST(EligibilityEvalCheckinTest,
     IgnoresEligibilityPoliciesAndDoesNotReportResult) {
  PopulationEligibilitySpec spec;
  spec.add_eligibility_policies();
  auto* task = spec.add_task_info();
  task->set_task_name("task_a");
  task->set_task_assignment_mode(
      PopulationEligibilitySpec::TaskInfo::TASK_ASSIGNMENT_MODE_MULTIPLE);

  EligibilityEvalTaskResponse response;
  response.set_session_id("session_2");
  response.mutable_task_assignment_forwarding_info()->set_target_uri_prefix(
      "https://server");
  response.mutable_eligibility_eval_task()
      ->mutable_population_eligibility_spec()
      ->mutable_inline_resource()
      ->set_data(spec.SerializeAsString());

  auto server = std::make_shared<FakeHttpServer>(
      [body = response.SerializeAsString()](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200, .body = body};
      });

  RecordingDiagnosticLogger logger;
  absl::StatusOr<EligibilityEvalResult> result = PerformEligibilityEvalCheckin(
      DefaultParams(), *FakeHttpServer::CreateClient(server), "population",
      CancellationToken::Never(), logger);
  ASSERT_THAT(result, IsOk());
  EXPECT_EQ(result->session_id, "session_2");
  EXPECT_THAT(result->multiple_task_names, ElementsAre("task_a"));
  EXPECT_THAT(server->requests(), SizeIs(1));
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(EligibilityEvalCheckinTest, RejectsInvalidPopulationNameAndServerUri) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200};
      });

  for (absl::string_view bad_population : {"", ".", ".."}) {
    RecordingDiagnosticLogger logger;
    EXPECT_THAT(PerformEligibilityEvalCheckin(
                    DefaultParams(), *FakeHttpServer::CreateClient(server),
                    bad_population, CancellationToken::Never(), logger),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(logger.codes(),
                ElementsAre(DiagnosticCode::kErrorRequestCreation));
  }

  for (absl::string_view bad_uri :
       {"", "https://server?query=1", "https://server#frag"}) {
    EligibilityEvalCheckinParams params = DefaultParams();
    params.server_uri = bad_uri;
    RecordingDiagnosticLogger logger;
    EXPECT_THAT(PerformEligibilityEvalCheckin(
                    params, *FakeHttpServer::CreateClient(server), "population",
                    CancellationToken::Never(), logger),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(logger.codes(),
                ElementsAre(DiagnosticCode::kErrorRequestCreation));
  }
  EXPECT_THAT(server->requests(), IsEmpty());
}

TEST(EligibilityEvalCheckinTest, PropagatesHttpAndCancellationErrors) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 503};
      });

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(PerformEligibilityEvalCheckin(
                  DefaultParams(), *FakeHttpServer::CreateClient(server),
                  "population", CancellationToken::Never(), logger),
              StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorHttpServerError));

  CancellationToken canceled;
  canceled.Cancel();
  RecordingDiagnosticLogger cancel_logger;
  EXPECT_THAT(PerformEligibilityEvalCheckin(
                  DefaultParams(), *FakeHttpServer::CreateClient(server),
                  "population", canceled, cancel_logger),
              StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(cancel_logger.codes(), IsEmpty());
}

}  // namespace
}  // namespace fcp::client::confidentialcompute::internal
