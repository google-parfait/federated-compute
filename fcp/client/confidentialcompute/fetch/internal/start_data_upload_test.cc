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
#include "fcp/client/confidentialcompute/fetch/internal/start_data_upload.h"

#include <memory>
#include <optional>
#include <string>

#include "google/longrunning/operations.pb.h"
#include "google/protobuf/any.pb.h"
#include "google/rpc/code.pb.h"
#include "google/rpc/status.pb.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/internal/http/fake_http_server.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/client/diagnostics/test_diagnostic_loggers.h"
#include "fcp/protos/federatedcompute/common.pb.h"
#include "fcp/protos/federatedcompute/confidential_aggregations.pb.h"
#include "fcp/protos/federatedcompute/confidential_encryption_config.pb.h"

namespace fcp::client::confidentialcompute::internal {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::RecordingDiagnosticLogger;
using ::google::internal::federatedcompute::v1::
    AbortConfidentialAggregationRequest;
using ::google::internal::federatedcompute::v1::ConfidentialEncryptionConfig;
using ::google::internal::federatedcompute::v1::ForwardingInfo;
using ::google::internal::federatedcompute::v1::
    StartConfidentialAggregationDataUploadRequest;
using ::google::internal::federatedcompute::v1::
    StartConfidentialAggregationDataUploadResponse;
using ::google::longrunning::Operation;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::SizeIs;

constexpr absl::string_view kApiKey = "test-api-key";
constexpr absl::string_view kBaseUri = "https://agg.example.com";

ForwardingInfo MakeForwardingInfo(absl::string_view prefix = kBaseUri) {
  ForwardingInfo info;
  info.set_target_uri_prefix(prefix);
  return info;
}

StartDataUploadParams MakeParams() {
  return StartDataUploadParams{.api_key = kApiKey};
}

ConfidentialEncryptionConfig MakeEncryptionConfig() {
  ConfidentialEncryptionConfig config;
  config.mutable_encryption_key()->set_payload("test-encryption-key");
  return config;
}

StartConfidentialAggregationDataUploadResponse MakeStartResponse() {
  StartConfidentialAggregationDataUploadResponse response;
  response.set_client_token("client-tok-1");
  response.mutable_aggregation_protocol_forwarding_info()
      ->set_target_uri_prefix("/protocol");
  response.mutable_resource()->set_resource_name("upload/resource-1");
  response.mutable_resource()
      ->mutable_data_upload_forwarding_info()
      ->set_target_uri_prefix("/upload");
  response.mutable_encryption_config()->mutable_inline_resource()->set_data(
      MakeEncryptionConfig().SerializeAsString());
  return response;
}

Operation MakeDoneOperation(
    const StartConfidentialAggregationDataUploadResponse& response) {
  Operation operation;
  operation.set_name("operations/start-1");
  operation.set_done(true);
  operation.mutable_response()->PackFrom(response);
  return operation;
}

FakeHttpServer::Response ProtoResponse(const std::string& serialized) {
  return FakeHttpServer::Response{.code = 200, .body = serialized};
}

TEST(StartDataUploadTest, SucceedsWithImmediateDoneOperation) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        EXPECT_EQ(request.uri,
                  "https://agg.example.com/v1/confidentialaggregations/"
                  "agg-1/clients/auth-1:startdataupload?%24alt=proto");
        StartConfidentialAggregationDataUploadRequest start_req;
        EXPECT_TRUE(start_req.ParseFromString(request.body));
        EXPECT_EQ(start_req.aggregation_id(), "agg-1");
        return ProtoResponse(
            MakeDoneOperation(MakeStartResponse()).SerializeAsString());
      });

  RecordingDiagnosticLogger logger;
  absl::StatusOr<UploadSession> session = StartDataUpload(
      MakeParams(), *FakeHttpServer::CreateClient(server), "agg-1", "auth-1",
      MakeForwardingInfo(), CancellationToken::Never(), logger);
  ASSERT_THAT(session, IsOk());
  EXPECT_EQ(session->tokens.aggregation_id, "agg-1");
  EXPECT_EQ(session->tokens.client_token, "client-tok-1");
  EXPECT_EQ(session->tokens.resource_name, "upload/resource-1");
  EXPECT_EQ(
      session->tokens.aggregation_protocol_forwarding_info.target_uri_prefix(),
      "https://agg.example.com/protocol");
  EXPECT_EQ(session->tokens.data_upload_forwarding_info.target_uri_prefix(),
            "https://agg.example.com/upload");
  EXPECT_EQ(session->encryption_config.encryption_key().payload(),
            "test-encryption-key");
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(StartDataUploadTest, PollsPendingOperationAndFetchesExternalConfig) {
  int poll_count = 0;
  auto server = std::make_shared<FakeHttpServer>(
      [&](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        if (absl::StrContains(request.uri, ":startdataupload")) {
          Operation pending;
          pending.set_name("operations/start-pending");
          pending.set_done(false);
          return ProtoResponse(pending.SerializeAsString());
        }
        if (absl::StrContains(request.uri, "/v1/operations/start-pending")) {
          ++poll_count;
          StartConfidentialAggregationDataUploadResponse start_resp =
              MakeStartResponse();
          start_resp.mutable_encryption_config()->set_uri(
              "https://cdn.example.com/enc-config");
          return ProtoResponse(
              MakeDoneOperation(start_resp).SerializeAsString());
        }
        if (request.uri == "https://cdn.example.com/enc-config") {
          return ProtoResponse(MakeEncryptionConfig().SerializeAsString());
        }
        return FakeHttpServer::Response{.code = 404};
      });

  RecordingDiagnosticLogger logger;
  absl::StatusOr<UploadSession> session = StartDataUpload(
      MakeParams(), *FakeHttpServer::CreateClient(server), "agg/1", "auth+1",
      MakeForwardingInfo(), CancellationToken::Never(), logger);
  ASSERT_THAT(session, IsOk());
  EXPECT_EQ(poll_count, 1);
  EXPECT_EQ(session->tokens.aggregation_id, "agg/1");
  EXPECT_EQ(session->encryption_config.encryption_key().payload(),
            "test-encryption-key");
  ASSERT_GE(server->requests().size(), 1);
  EXPECT_EQ(server->requests()[0].uri,
            "https://agg.example.com/v1/confidentialaggregations/"
            "agg%2F1/clients/auth%2B1:startdataupload?%24alt=proto");
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(StartDataUploadTest, RejectsInvalidForwardingInfoWithoutSending) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200};
      });

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      StartDataUpload(MakeParams(), *FakeHttpServer::CreateClient(server),
                      "agg-1", "auth-1", MakeForwardingInfo(""),
                      CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(server->requests(), IsEmpty());
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorRequestCreation));
}

TEST(StartDataUploadTest, RejectsEmptyAggregationIdOrAuthTokenWithoutSending) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200};
      });

  RecordingDiagnosticLogger empty_agg_logger;
  EXPECT_THAT(
      StartDataUpload(MakeParams(), *FakeHttpServer::CreateClient(server), "",
                      "auth-1", MakeForwardingInfo(),
                      CancellationToken::Never(), empty_agg_logger),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(empty_agg_logger.codes(),
              ElementsAre(DiagnosticCode::kErrorRequestCreation));

  RecordingDiagnosticLogger empty_auth_logger;
  EXPECT_THAT(
      StartDataUpload(MakeParams(), *FakeHttpServer::CreateClient(server),
                      "agg-1", "", MakeForwardingInfo(),
                      CancellationToken::Never(), empty_auth_logger),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(empty_auth_logger.codes(),
              ElementsAre(DiagnosticCode::kErrorRequestCreation));

  for (absl::string_view bad_agg_id : {".", ".."}) {
    RecordingDiagnosticLogger bad_agg_logger;
    EXPECT_THAT(
        StartDataUpload(MakeParams(), *FakeHttpServer::CreateClient(server),
                        bad_agg_id, "auth-1", MakeForwardingInfo(),
                        CancellationToken::Never(), bad_agg_logger),
        StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(bad_agg_logger.codes(),
                ElementsAre(DiagnosticCode::kErrorRequestCreation));
  }

  EXPECT_THAT(server->requests(), IsEmpty());
}

TEST(StartDataUploadTest, PreOpenHttpErrorDoesNotAbort) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 500, .body = "boom"};
      });

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      StartDataUpload(MakeParams(), *FakeHttpServer::CreateClient(server),
                      "agg-1", "auth-1", MakeForwardingInfo(),
                      CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(server->requests(), SizeIs(1));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorHttpServerError));
}

TEST(StartDataUploadTest, LroFailureDoesNotAbort) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        Operation failed;
        failed.set_name("operations/start-1");
        failed.set_done(true);
        failed.mutable_error()->set_code(google::rpc::Code::ABORTED);
        failed.mutable_error()->set_message("no longer needed");
        return ProtoResponse(failed.SerializeAsString());
      });

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      StartDataUpload(MakeParams(), *FakeHttpServer::CreateClient(server),
                      "agg-1", "auth-1", MakeForwardingInfo(),
                      CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kAborted));
  EXPECT_THAT(server->requests(), SizeIs(1));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorOperationFailed));
}

TEST(StartDataUploadTest, MalformedOperationLogsInvalidResponse) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return ProtoResponse("not a valid operation");
      });

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      StartDataUpload(MakeParams(), *FakeHttpServer::CreateClient(server),
                      "agg-1", "auth-1", MakeForwardingInfo(),
                      CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(server->requests(), SizeIs(1));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorInvalidResponse));
}

TEST(StartDataUploadTest, MalformedResponseUnpackLogsInvalidResponse) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        Operation wrong_type;
        wrong_type.set_name("operations/start-1");
        wrong_type.set_done(true);
        wrong_type.mutable_response()->PackFrom(MakeForwardingInfo());
        return ProtoResponse(wrong_type.SerializeAsString());
      });

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      StartDataUpload(MakeParams(), *FakeHttpServer::CreateClient(server),
                      "agg-1", "auth-1", MakeForwardingInfo(),
                      CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(server->requests(), SizeIs(1));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorInvalidResponse));
}

TEST(StartDataUploadTest, MissingClientTokenDoesNotAbort) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        StartConfidentialAggregationDataUploadResponse start_resp =
            MakeStartResponse();
        start_resp.clear_client_token();
        return ProtoResponse(MakeDoneOperation(start_resp).SerializeAsString());
      });

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      StartDataUpload(MakeParams(), *FakeHttpServer::CreateClient(server),
                      "agg-1", "auth-1", MakeForwardingInfo(),
                      CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(server->requests(), SizeIs(1));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorResponseMissingField));
}

TEST(StartDataUploadTest, MissingProtocolForwardingInfoDoesNotAbort) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        StartConfidentialAggregationDataUploadResponse start_resp =
            MakeStartResponse();
        start_resp.mutable_aggregation_protocol_forwarding_info()
            ->clear_target_uri_prefix();
        return ProtoResponse(MakeDoneOperation(start_resp).SerializeAsString());
      });

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      StartDataUpload(MakeParams(), *FakeHttpServer::CreateClient(server),
                      "agg-1", "auth-1", MakeForwardingInfo(),
                      CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(server->requests(), SizeIs(1));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorResponseMissingField));
}

TEST(StartDataUploadTest, MissingResourceNameTriggersAbort) {
  bool aborted = false;
  auto server = std::make_shared<FakeHttpServer>(
      [&](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        if (absl::StrContains(request.uri, ":abort")) {
          aborted = true;
          EXPECT_EQ(
              request.uri,
              "https://agg.example.com/protocol/v1/confidentialaggregations/"
              "agg-1/clients/client-tok-1:abort?%24alt=proto");
          AbortConfidentialAggregationRequest abort_req;
          EXPECT_TRUE(abort_req.ParseFromString(request.body));
          EXPECT_EQ(abort_req.status().code(),
                    google::rpc::Code::INVALID_ARGUMENT);
          return FakeHttpServer::Response{.code = 200};
        }
        StartConfidentialAggregationDataUploadResponse start_resp =
            MakeStartResponse();
        start_resp.mutable_resource()->clear_resource_name();
        return ProtoResponse(MakeDoneOperation(start_resp).SerializeAsString());
      });

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      StartDataUpload(MakeParams(), *FakeHttpServer::CreateClient(server),
                      "agg-1", "auth-1", MakeForwardingInfo(),
                      CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_TRUE(aborted);
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorResponseMissingField));
}

TEST(StartDataUploadTest, BadDataUploadForwardingInfoTriggersAbort) {
  bool aborted = false;
  auto server = std::make_shared<FakeHttpServer>(
      [&](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        if (absl::StrContains(request.uri, ":abort")) {
          aborted = true;
          return FakeHttpServer::Response{.code = 200};
        }
        StartConfidentialAggregationDataUploadResponse start_resp =
            MakeStartResponse();
        start_resp.mutable_resource()
            ->mutable_data_upload_forwarding_info()
            ->clear_target_uri_prefix();
        return ProtoResponse(MakeDoneOperation(start_resp).SerializeAsString());
      });

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      StartDataUpload(MakeParams(), *FakeHttpServer::CreateClient(server),
                      "agg-1", "auth-1", MakeForwardingInfo(),
                      CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_TRUE(aborted);
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorResponseMissingField));
}

TEST(StartDataUploadTest, EncryptionConfigFetchFailureTriggersAbort) {
  bool aborted = false;
  auto server = std::make_shared<FakeHttpServer>(
      [&](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        if (absl::StrContains(request.uri, ":startdataupload")) {
          StartConfidentialAggregationDataUploadResponse start_resp =
              MakeStartResponse();
          start_resp.mutable_encryption_config()->set_uri(
              "https://cdn.example.com/enc-config");
          return ProtoResponse(
              MakeDoneOperation(start_resp).SerializeAsString());
        }
        if (request.uri == "https://cdn.example.com/enc-config") {
          return FakeHttpServer::Response{.code = 503, .body = "down"};
        }
        if (absl::StrContains(request.uri, ":abort")) {
          aborted = true;
          AbortConfidentialAggregationRequest abort_req;
          EXPECT_TRUE(abort_req.ParseFromString(request.body));
          EXPECT_EQ(abort_req.status().code(), google::rpc::Code::UNAVAILABLE);
          return FakeHttpServer::Response{.code = 200};
        }
        return FakeHttpServer::Response{.code = 404};
      });

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      StartDataUpload(MakeParams(), *FakeHttpServer::CreateClient(server),
                      "agg-1", "auth-1", MakeForwardingInfo(),
                      CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_TRUE(aborted);
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorHttpServerError));
}

TEST(StartDataUploadTest, MalformedEncryptionConfigTriggersAbort) {
  bool aborted = false;
  auto server = std::make_shared<FakeHttpServer>(
      [&](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        if (absl::StrContains(request.uri, ":abort")) {
          aborted = true;
          return FakeHttpServer::Response{.code = 200};
        }
        StartConfidentialAggregationDataUploadResponse start_resp =
            MakeStartResponse();
        start_resp.mutable_encryption_config()
            ->mutable_inline_resource()
            ->set_data("not a valid config");
        return ProtoResponse(MakeDoneOperation(start_resp).SerializeAsString());
      });

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      StartDataUpload(MakeParams(), *FakeHttpServer::CreateClient(server),
                      "agg-1", "auth-1", MakeForwardingInfo(),
                      CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_TRUE(aborted);
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorInvalidResponse));
}

TEST(StartDataUploadTest, LegacyPublicKeyOnlyEncryptionConfigTriggersAbort) {
  bool aborted = false;
  auto server = std::make_shared<FakeHttpServer>(
      [&](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        if (absl::StrContains(request.uri, ":abort")) {
          aborted = true;
          return FakeHttpServer::Response{.code = 200};
        }
        ConfidentialEncryptionConfig legacy_config;
        legacy_config.set_public_key("legacy-public-key");
        StartConfidentialAggregationDataUploadResponse start_resp =
            MakeStartResponse();
        start_resp.mutable_encryption_config()
            ->mutable_inline_resource()
            ->set_data(legacy_config.SerializeAsString());
        return ProtoResponse(MakeDoneOperation(start_resp).SerializeAsString());
      });

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      StartDataUpload(MakeParams(), *FakeHttpServer::CreateClient(server),
                      "agg-1", "auth-1", MakeForwardingInfo(),
                      CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_TRUE(aborted);
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorResponseMissingField));
}

TEST(StartDataUploadTest, CallerCancellationDuringConfigFetchDoesNotAbort) {
  CancellationToken token;
  bool aborted = false;
  auto server = std::make_shared<FakeHttpServer>(
      [&](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        if (absl::StrContains(request.uri, ":startdataupload")) {
          StartConfidentialAggregationDataUploadResponse start_resp =
              MakeStartResponse();
          start_resp.mutable_encryption_config()->set_uri(
              "https://cdn.example.com/enc-config");
          token.Cancel();
          return ProtoResponse(
              MakeDoneOperation(start_resp).SerializeAsString());
        }
        if (absl::StrContains(request.uri, ":abort")) {
          aborted = true;
        }
        return FakeHttpServer::Response{.code = 500};
      });

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      StartDataUpload(MakeParams(), *FakeHttpServer::CreateClient(server),
                      "agg-1", "auth-1", MakeForwardingInfo(), token, logger),
      StatusIs(absl::StatusCode::kCancelled));
  EXPECT_FALSE(aborted);
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(StartDataUploadTest, UnsetOrEmptyEncryptionConfigTriggersAbort) {
  for (int mode = 0; mode < 3; ++mode) {
    SCOPED_TRACE(mode);
    bool aborted = false;
    auto server = std::make_shared<FakeHttpServer>(
        [&](const FakeHttpServer::Request& request)
            -> std::optional<FakeHttpServer::Response> {
          if (absl::StrContains(request.uri, ":abort")) {
            aborted = true;
            return FakeHttpServer::Response{.code = 200};
          }
          if (request.uri == "https://cdn.example.com/empty-config") {
            return FakeHttpServer::Response{.code = 200, .body = ""};
          }
          StartConfidentialAggregationDataUploadResponse start_resp =
              MakeStartResponse();
          if (mode == 0) {
            start_resp.clear_encryption_config();
          } else if (mode == 1) {
            start_resp.mutable_encryption_config()
                ->mutable_inline_resource()
                ->set_data("");
          } else {
            start_resp.mutable_encryption_config()->set_uri(
                "https://cdn.example.com/empty-config");
          }
          return ProtoResponse(
              MakeDoneOperation(start_resp).SerializeAsString());
        });

    RecordingDiagnosticLogger logger;
    EXPECT_THAT(
        StartDataUpload(MakeParams(), *FakeHttpServer::CreateClient(server),
                        "agg-1", "auth-1", MakeForwardingInfo(),
                        CancellationToken::Never(), logger),
        StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_TRUE(aborted);
    EXPECT_THAT(logger.codes(),
                ElementsAre(DiagnosticCode::kErrorResponseMissingField));
  }
}

TEST(StartDataUploadTest, ConcurrentCancellationOnPostOpenHttpErrorSkipsAbort) {
  CancellationToken token;
  bool aborted = false;
  auto server = std::make_shared<FakeHttpServer>(
      [&](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        if (absl::StrContains(request.uri, ":startdataupload")) {
          StartConfidentialAggregationDataUploadResponse start_resp =
              MakeStartResponse();
          start_resp.mutable_encryption_config()->set_uri(
              "https://cdn.example.com/enc-config");
          return ProtoResponse(
              MakeDoneOperation(start_resp).SerializeAsString());
        }
        if (request.uri == "https://cdn.example.com/enc-config") {
          token.Cancel();
          return FakeHttpServer::Response{.code = 500, .body = "boom"};
        }
        if (absl::StrContains(request.uri, ":abort")) {
          aborted = true;
        }
        return FakeHttpServer::Response{.code = 200};
      });

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      StartDataUpload(MakeParams(), *FakeHttpServer::CreateClient(server),
                      "agg-1", "auth-1", MakeForwardingInfo(), token, logger),
      StatusIs(absl::StatusCode::kInternal));
  EXPECT_FALSE(aborted);
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorHttpServerError));
}

}  // namespace
}  // namespace fcp::client::confidentialcompute::internal
