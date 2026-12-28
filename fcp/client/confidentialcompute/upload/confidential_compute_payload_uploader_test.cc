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
#include "fcp/client/confidentialcompute/upload/confidential_compute_payload_uploader.h"

#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/encode/encoded_payload.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"
#include "fcp/client/confidentialcompute/http/http_client.h"
#include "fcp/client/confidentialcompute/http/http_client_factory.h"
#include "fcp/client/confidentialcompute/http/http_helpers.h"
#include "fcp/client/confidentialcompute/internal/http/fake_http_server.h"
#include "fcp/client/confidentialcompute/upload/payload_upload_result.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/client/diagnostics/test_diagnostic_loggers.h"
#include "fcp/protos/federatedcompute/common.pb.h"
#include "fcp/protos/federatedcompute/confidential_aggregations.pb.h"

namespace fcp::client::confidentialcompute {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::fcp::client::confidentialcompute::internal::FakeHttpServer;
using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::RecordingDiagnosticLogger;
using ::google::internal::federatedcompute::v1::ForwardingInfo;
using ::google::internal::federatedcompute::v1::
    SubmitConfidentialAggregationResultRequest;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Optional;
using ::testing::SizeIs;

class NullHttpClientFactory : public HttpClientFactory {
 public:
  std::unique_ptr<HttpClient> CreateHttpClient() const override {
    return nullptr;
  }
};

bool HasEncodingHeader(const HeaderList& headers) {
  for (const auto& [name, value] : headers) {
    if (absl::EqualsIgnoreCase(name, "Content-Encoding") ||
        absl::EqualsIgnoreCase(name, "Accept-Encoding")) {
      return true;
    }
  }
  return false;
}

bool HasAbort(const std::vector<FakeHttpServer::Request>& requests) {
  for (const FakeHttpServer::Request& request : requests) {
    if (absl::StrContains(request.uri, ":abort")) {
      return true;
    }
  }
  return false;
}

ForwardingInfo Forwarding(absl::string_view prefix = "https://server") {
  ForwardingInfo info;
  info.set_target_uri_prefix(prefix);
  return info;
}

EncodedPayload Payload(absl::string_view prefix = "https://server") {
  return EncodedPayload(
      WorkloadSet(
          "population", "workload_set", /*output_vector_names=*/{},
          /*min_output_row_count=*/0, UnverifiedEncryptionKey{},
          UploadTokens{
              .aggregation_id = "aggregation",
              .client_token = "client",
              .resource_name = "resource",
              .data_upload_forwarding_info = Forwarding(prefix),
              .aggregation_protocol_forwarding_info = Forwarding(prefix),
          }),
      "encrypted payload");
}

class ConfidentialComputePayloadUploaderTest : public ::testing::Test {
 protected:
  std::unique_ptr<ConfidentialComputePayloadUploader> CreateUploader(
      std::shared_ptr<FakeHttpServer> server, bool allow_localhost = false) {
    return std::make_unique<ConfidentialComputePayloadUploader>(
        ConfidentialComputePayloadUploader::Params{
            .api_key = "api_key",
            .http_client_factory =
                FakeHttpServer::CreateClientFactory(std::move(server)),
            .diagnostic_logger = logger_,
            .allow_localhost = allow_localhost,
        });
  }

  std::shared_ptr<RecordingDiagnosticLogger> logger_ =
      std::make_shared<RecordingDiagnosticLogger>();
};

TEST_F(ConfidentialComputePayloadUploaderTest,
       MissingDependencyReturnsNotStored) {
  ConfidentialComputePayloadUploader uploader(
      ConfidentialComputePayloadUploader::Params{.diagnostic_logger = logger_});
  PayloadUploadResult result =
      uploader.Upload(Payload(), CancellationToken::Never());
  EXPECT_EQ(result.outcome, PayloadUploadOutcome::kNotStored);
  EXPECT_THAT(result.status, StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorUploaderMissingDependency));
}

TEST_F(ConfidentialComputePayloadUploaderTest,
       NullDiagnosticLoggerDefaultsToNoOp) {
  ConfidentialComputePayloadUploader uploader(
      ConfidentialComputePayloadUploader::Params{});
  PayloadUploadResult result =
      uploader.Upload(Payload(), CancellationToken::Never());
  EXPECT_EQ(result.outcome, PayloadUploadOutcome::kNotStored);
  EXPECT_THAT(result.status, StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_F(ConfidentialComputePayloadUploaderTest,
       NullHttpClientFactoryResultIsNotStored) {
  ConfidentialComputePayloadUploader uploader(
      ConfidentialComputePayloadUploader::Params{
          .api_key = "api_key",
          .http_client_factory = std::make_shared<NullHttpClientFactory>(),
          .diagnostic_logger = logger_,
      });
  PayloadUploadResult result =
      uploader.Upload(Payload(), CancellationToken::Never());
  EXPECT_EQ(result.outcome, PayloadUploadOutcome::kNotStored);
  EXPECT_THAT(result.status, StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorHttpClientUnavailable));
}

TEST_F(ConfidentialComputePayloadUploaderTest,
       CancelBeforeBlobUploadSkipsHttpClientCreation) {
  ConfidentialComputePayloadUploader uploader(
      ConfidentialComputePayloadUploader::Params{
          .api_key = "api_key",
          .http_client_factory = std::make_shared<NullHttpClientFactory>(),
          .diagnostic_logger = logger_,
      });
  CancellationToken token;
  token.Cancel();
  PayloadUploadResult result = uploader.Upload(Payload(), token);
  EXPECT_EQ(result.outcome, PayloadUploadOutcome::kNotStored);
  EXPECT_THAT(result.status, StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(logger_->codes(), IsEmpty());
}

TEST_F(ConfidentialComputePayloadUploaderTest,
       CancelDuringHttpClientCreationStopsBeforeSendingBlob) {
  class CancelingHttpClientFactory : public HttpClientFactory {
   public:
    CancelingHttpClientFactory(std::shared_ptr<FakeHttpServer> server,
                               CancellationToken& token)
        : server_(std::move(server)), token_(token) {}

    std::unique_ptr<HttpClient> CreateHttpClient() const override {
      token_.Cancel();
      return FakeHttpServer::CreateClient(server_);
    }

   private:
    std::shared_ptr<FakeHttpServer> server_;
    CancellationToken& token_;
  };

  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200};
      });
  CancellationToken token;
  ConfidentialComputePayloadUploader uploader(
      ConfidentialComputePayloadUploader::Params{
          .api_key = "api_key",
          .http_client_factory =
              std::make_shared<CancelingHttpClientFactory>(server, token),
          .diagnostic_logger = logger_,
      });
  PayloadUploadResult result = uploader.Upload(Payload(), token);
  EXPECT_EQ(result.outcome, PayloadUploadOutcome::kNotStored);
  EXPECT_THAT(result.status, StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(server->requests(), IsEmpty());
  EXPECT_THAT(logger_->codes(), IsEmpty());
}

TEST_F(ConfidentialComputePayloadUploaderTest,
       CancelBeforeBlobUploadSendsNothing) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200};
      });
  CancellationToken token;
  token.Cancel();
  PayloadUploadResult result = CreateUploader(server)->Upload(Payload(), token);
  EXPECT_EQ(result.outcome, PayloadUploadOutcome::kNotStored);
  EXPECT_THAT(result.status, StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(logger_->codes(), IsEmpty());
  EXPECT_THAT(server->requests(), IsEmpty());
}

TEST_F(ConfidentialComputePayloadUploaderTest,
       CancelWithUnbuildableRequestsSendsNothing) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200};
      });
  UploadTokens tokens = Payload().workload_set().upload_tokens();
  tokens.resource_name = "";
  EncodedPayload payload(
      WorkloadSet("population", "workload_set", /*output_vector_names=*/{},
                  /*min_output_row_count=*/0, UnverifiedEncryptionKey{},
                  tokens),
      "encrypted payload");
  CancellationToken token;
  token.Cancel();
  PayloadUploadResult result = CreateUploader(server)->Upload(payload, token);
  EXPECT_EQ(result.outcome, PayloadUploadOutcome::kNotStored);
  EXPECT_THAT(result.status, StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(server->requests(), IsEmpty());
  EXPECT_THAT(logger_->codes(), IsEmpty());
}

TEST_F(ConfidentialComputePayloadUploaderTest,
       CancelDuringBlobUploadDoesNotInterruptIt) {
  absl::Notification blob_upload_started;
  absl::Notification release_blob_upload;
  auto server = std::make_shared<FakeHttpServer>(
      [&](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        if (!absl::StrContains(request.uri, ":submit")) {
          blob_upload_started.Notify();
          release_blob_upload.WaitForNotification();
        }
        return FakeHttpServer::Response{.code = 200};
      });
  std::unique_ptr<ConfidentialComputePayloadUploader> uploader =
      CreateUploader(server);
  CancellationToken token;
  PayloadUploadResult result;
  std::thread upload_thread(
      [&] { result = uploader->Upload(Payload(), token); });
  blob_upload_started.WaitForNotification();
  token.Cancel();
  release_blob_upload.Notify();
  upload_thread.join();

  EXPECT_EQ(result.outcome, PayloadUploadOutcome::kUploaded);
  EXPECT_THAT(result.status, IsOk());
  EXPECT_THAT(
      server->requests(),
      ElementsAre(Field(&FakeHttpServer::Request::uri, HasSubstr("/upload/")),
                  Field(&FakeHttpServer::Request::uri, HasSubstr(":submit"))));
  EXPECT_EQ(server->cancellations(), 0);
  EXPECT_THAT(logger_->codes(), IsEmpty());
}

TEST_F(ConfidentialComputePayloadUploaderTest,
       CancelDuringFailingBlobUploadSkipsAbort) {
  CancellationToken token;
  auto server = std::make_shared<FakeHttpServer>(
      [&](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        if (absl::StrContains(request.uri, "/upload/")) {
          token.Cancel();
          return FakeHttpServer::Response{.code = 500};
        }
        return FakeHttpServer::Response{.code = 200};
      });
  PayloadUploadResult result = CreateUploader(server)->Upload(Payload(), token);
  EXPECT_EQ(result.outcome, PayloadUploadOutcome::kMaybeStored);
  EXPECT_THAT(result.status, StatusIs(absl::StatusCode::kInternal));
  EXPECT_FALSE(HasAbort(server->requests()));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorHttpServerError));
}

TEST_F(ConfidentialComputePayloadUploaderTest,
       RequestsThatCantBeBuiltSendNoBlob) {
  struct Case {
    const char* name;
    void (*edit)(UploadTokens&);
    bool abort_sent;
  };
  for (const Case& test_case : std::vector<Case>{
           {"no client_token", [](UploadTokens& t) { t.client_token = ""; },
            false},
           {"no resource_name", [](UploadTokens& t) { t.resource_name = ""; },
            true},
           {"no aggregation_id", [](UploadTokens& t) { t.aggregation_id = ""; },
            false},
           {"no submit forwarding",
            [](UploadTokens& t) {
              t.aggregation_protocol_forwarding_info = ForwardingInfo();
            },
            false},
           {"no blob forwarding",
            [](UploadTokens& t) {
              t.data_upload_forwarding_info = ForwardingInfo();
            },
            true},
           {"resource_name traversal",
            [](UploadTokens& t) { t.resource_name = "../../v1/other"; }, true},
           {"resource_name dot segment",
            [](UploadTokens& t) { t.resource_name = "foo/./bar"; }, true},
           {"resource_name empty segment",
            [](UploadTokens& t) { t.resource_name = "foo//bar"; }, true},
           {"resource_name leading slash",
            [](UploadTokens& t) { t.resource_name = "/leading"; }, true},
           {"aggregation_id dot",
            [](UploadTokens& t) { t.aggregation_id = "."; }, false},
           {"aggregation_id dotdot",
            [](UploadTokens& t) { t.aggregation_id = ".."; }, false},
           {"client_token dotdot",
            [](UploadTokens& t) { t.client_token = ".."; }, false}}) {
    SCOPED_TRACE(test_case.name);
    logger_ = std::make_shared<RecordingDiagnosticLogger>();
    auto server = std::make_shared<FakeHttpServer>(
        [](const FakeHttpServer::Request&)
            -> std::optional<FakeHttpServer::Response> {
          return FakeHttpServer::Response{.code = 200};
        });
    UploadTokens tokens = Payload().workload_set().upload_tokens();
    test_case.edit(tokens);
    EncodedPayload payload(
        WorkloadSet("population", "workload_set", /*output_vector_names=*/{},
                    /*min_output_row_count=*/0, UnverifiedEncryptionKey{},
                    tokens),
        "encrypted payload");
    PayloadUploadResult result =
        CreateUploader(server)->Upload(payload, CancellationToken::Never());
    EXPECT_EQ(result.outcome, PayloadUploadOutcome::kNotStored);
    EXPECT_THAT(result.status, StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(logger_->codes(),
                ElementsAre(DiagnosticCode::kErrorRequestCreation));
    for (const FakeHttpServer::Request& request : server->requests()) {
      EXPECT_FALSE(absl::StrContains(request.uri, "/upload/")) << request.uri;
      EXPECT_FALSE(absl::StrContains(request.uri, ":submit")) << request.uri;
    }
    EXPECT_EQ(server->requests().size(), test_case.abort_sent ? 1u : 0u);
  }
}

TEST_F(ConfidentialComputePayloadUploaderTest,
       AllowLocalhostControlsHttpLocalhostEndpoints) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200};
      });
  PayloadUploadResult rejected =
      CreateUploader(server, /*allow_localhost=*/false)
          ->Upload(Payload("http://localhost:8080"),
                   CancellationToken::Never());
  EXPECT_EQ(rejected.outcome, PayloadUploadOutcome::kNotStored);
  EXPECT_THAT(rejected.status, StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(server->requests(), IsEmpty());
  EXPECT_THAT(logger_->codes(), ElementsAre(DiagnosticCode::kErrorInsecureUri));

  logger_ = std::make_shared<RecordingDiagnosticLogger>();
  PayloadUploadResult allowed = CreateUploader(server, /*allow_localhost=*/true)
                                    ->Upload(Payload("http://localhost:8080"),
                                             CancellationToken::Never());
  EXPECT_EQ(allowed.outcome, PayloadUploadOutcome::kUploaded);
  EXPECT_THAT(allowed.status, IsOk());
  EXPECT_THAT(server->requests(), SizeIs(2));
  EXPECT_THAT(logger_->codes(), IsEmpty());
}

TEST_F(ConfidentialComputePayloadUploaderTest,
       DisallowedUploadUriAbortsSessionAndEscapesControlChars) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200};
      });
  UploadTokens tokens = Payload().workload_set().upload_tokens();
  tokens.data_upload_forwarding_info =
      Forwarding("http://upload.example.com/path\r\n");
  EncodedPayload payload(
      WorkloadSet("population", "workload_set", /*output_vector_names=*/{},
                  /*min_output_row_count=*/0, UnverifiedEncryptionKey{},
                  tokens),
      "encrypted payload");
  PayloadUploadResult result =
      CreateUploader(server)->Upload(payload, CancellationToken::Never());
  EXPECT_EQ(result.outcome, PayloadUploadOutcome::kNotStored);
  EXPECT_THAT(
      result.status,
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("Disallowed URI: http://upload.example.com/"),
                     HasSubstr("\\r\\n"), Not(HasSubstr("\r")),
                     Not(HasSubstr("\n")))));
  EXPECT_THAT(logger_->codes(), ElementsAre(DiagnosticCode::kErrorInsecureUri));
  EXPECT_THAT(
      server->requests(),
      ElementsAre(Field(&FakeHttpServer::Request::uri, HasSubstr(":abort"))));
}

TEST_F(ConfidentialComputePayloadUploaderTest, DisallowedSubmitUriSendsNoBlob) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200};
      });
  UploadTokens tokens = Payload().workload_set().upload_tokens();
  tokens.aggregation_protocol_forwarding_info =
      Forwarding("http://protocol.example.com");
  EncodedPayload payload(
      WorkloadSet("population", "workload_set", /*output_vector_names=*/{},
                  /*min_output_row_count=*/0, UnverifiedEncryptionKey{},
                  tokens),
      "encrypted payload");
  PayloadUploadResult result =
      CreateUploader(server)->Upload(payload, CancellationToken::Never());
  EXPECT_EQ(result.outcome, PayloadUploadOutcome::kNotStored);
  EXPECT_THAT(result.status,
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("http://protocol.example.com")));
  EXPECT_THAT(logger_->codes(), ElementsAre(DiagnosticCode::kErrorInsecureUri));
  EXPECT_THAT(server->requests(), IsEmpty());
}

TEST_F(ConfidentialComputePayloadUploaderTest,
       UploadsOctetStreamWithoutBlobHeaderOrCompressionHeaders) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200};
      });
  ForwardingInfo upload_forwarding = Forwarding("https://upload.example.com");
  (*upload_forwarding.mutable_extra_request_headers())["Authorization"] =
      "Bearer upload-tok";
  ForwardingInfo protocol_forwarding =
      Forwarding("https://protocol.example.com");
  (*protocol_forwarding.mutable_extra_request_headers())["Authorization"] =
      "Bearer protocol-tok";
  EncodedPayload payload(
      WorkloadSet(
          "population", "workload_set", /*output_vector_names=*/{},
          /*min_output_row_count=*/0, UnverifiedEncryptionKey{},
          UploadTokens{
              .aggregation_id = "aggregation",
              .client_token = "client",
              .resource_name = "uploads/blob-1",
              .data_upload_forwarding_info = upload_forwarding,
              .aggregation_protocol_forwarding_info = protocol_forwarding,
          }),
      "encrypted payload");
  PayloadUploadResult result =
      CreateUploader(server)->Upload(payload, CancellationToken::Never());
  ASSERT_EQ(result.outcome, PayloadUploadOutcome::kUploaded);
  EXPECT_THAT(result.status, IsOk());
  EXPECT_THAT(logger_->codes(), IsEmpty());
  std::vector<FakeHttpServer::Request> requests = server->requests();
  ASSERT_THAT(requests, SizeIs(2));

  EXPECT_EQ(requests[0].method, HttpRequest::Method::kPost);
  EXPECT_EQ(requests[0].uri,
            "https://upload.example.com/upload/v1/media/uploads/blob-1"
            "?upload_protocol=raw");
  EXPECT_EQ(requests[0].body, "encrypted payload");
  EXPECT_THAT(FindHeader(requests[0].headers, "Content-Type"),
              Optional(std::string("application/octet-stream")));
  EXPECT_THAT(FindHeader(requests[0].headers, "x-goog-api-key"),
              Optional(std::string("api_key")));
  EXPECT_THAT(FindHeader(requests[0].headers, "Authorization"),
              Optional(std::string("Bearer upload-tok")));
  EXPECT_EQ(FindHeader(requests[0].headers, "x-goog-blob-header"),
            std::nullopt);
  EXPECT_FALSE(HasEncodingHeader(requests[0].headers));

  EXPECT_EQ(requests[1].method, HttpRequest::Method::kPost);
  EXPECT_EQ(requests[1].uri,
            "https://protocol.example.com/v1/confidentialaggregations/"
            "aggregation/clients/client:submit?%24alt=proto");
  EXPECT_THAT(FindHeader(requests[1].headers, "Content-Type"),
              Optional(std::string("application/x-protobuf")));
  EXPECT_THAT(FindHeader(requests[1].headers, "x-goog-api-key"),
              Optional(std::string("api_key")));
  EXPECT_THAT(FindHeader(requests[1].headers, "Authorization"),
              Optional(std::string("Bearer protocol-tok")));
  SubmitConfidentialAggregationResultRequest submit;
  ASSERT_TRUE(submit.ParseFromString(requests[1].body));
  EXPECT_EQ(submit.resource_name(), "uploads/blob-1");
  EXPECT_FALSE(HasEncodingHeader(requests[1].headers));
}

TEST_F(ConfidentialComputePayloadUploaderTest,
       BlobUploadConflictAndForbiddenAreNotStoredWithoutAbort) {
  struct Case {
    int http_code;
    absl::StatusCode status_code;
    DiagnosticCode diagnostic_code;
  };
  for (const Case& test_case :
       {Case{409, absl::StatusCode::kAborted,
             DiagnosticCode::kErrorHttpConflict},
        Case{403, absl::StatusCode::kPermissionDenied,
             DiagnosticCode::kErrorHttpPermissionDenied}}) {
    SCOPED_TRACE(test_case.http_code);
    logger_ = std::make_shared<RecordingDiagnosticLogger>();
    auto server = std::make_shared<FakeHttpServer>(
        [&test_case](const FakeHttpServer::Request&)
            -> std::optional<FakeHttpServer::Response> {
          return FakeHttpServer::Response{.code = test_case.http_code};
        });
    PayloadUploadResult result =
        CreateUploader(server)->Upload(Payload(), CancellationToken::Never());
    EXPECT_EQ(result.outcome, PayloadUploadOutcome::kNotStored);
    EXPECT_THAT(result.status, StatusIs(test_case.status_code));
    EXPECT_THAT(server->requests(),
                ElementsAre(Field(&FakeHttpServer::Request::uri,
                                  HasSubstr("/upload/"))));
    EXPECT_THAT(logger_->codes(), ElementsAre(test_case.diagnostic_code));
  }
}

TEST_F(ConfidentialComputePayloadUploaderTest,
       BlobUploadServerErrorIsMaybeStoredAndSendsAbort) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        // The best-effort abort also fails, and its error must not be logged.
        return FakeHttpServer::Response{.code = 500};
      });
  PayloadUploadResult result =
      CreateUploader(server)->Upload(Payload(), CancellationToken::Never());
  EXPECT_EQ(result.outcome, PayloadUploadOutcome::kMaybeStored);
  EXPECT_THAT(result.status, StatusIs(absl::StatusCode::kInternal));
  EXPECT_TRUE(HasAbort(server->requests()));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorHttpServerError));
}

TEST_F(ConfidentialComputePayloadUploaderTest,
       BlobUploadTransportAbortedIsMaybeStoredAndSendsAbort) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        if (absl::StrContains(request.uri, "/upload/")) {
          return FakeHttpServer::Response{
              .transport_error = absl::AbortedError("connection aborted")};
        }
        return FakeHttpServer::Response{.code = 200};
      });
  PayloadUploadResult result =
      CreateUploader(server)->Upload(Payload(), CancellationToken::Never());
  EXPECT_EQ(result.outcome, PayloadUploadOutcome::kMaybeStored);
  EXPECT_THAT(result.status, StatusIs(absl::StatusCode::kUnavailable,
                                      HasSubstr("connection aborted")));
  EXPECT_THAT(
      server->requests(),
      ElementsAre(Field(&FakeHttpServer::Request::uri, HasSubstr("/upload/")),
                  Field(&FakeHttpServer::Request::uri, HasSubstr(":abort"))));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorHttpTransport));
}

TEST_F(ConfidentialComputePayloadUploaderTest,
       SubmitFailureIsMaybeStoredWithoutAbort) {
  struct Case {
    int http_code;
    absl::StatusCode status_code;
    DiagnosticCode diagnostic_code;
  };
  for (const Case& test_case :
       {Case{403, absl::StatusCode::kPermissionDenied,
             DiagnosticCode::kErrorHttpPermissionDenied},
        Case{409, absl::StatusCode::kAborted,
             DiagnosticCode::kErrorHttpConflict}}) {
    SCOPED_TRACE(test_case.http_code);
    logger_ = std::make_shared<RecordingDiagnosticLogger>();
    auto server = std::make_shared<FakeHttpServer>(
        [&test_case](const FakeHttpServer::Request& request)
            -> std::optional<FakeHttpServer::Response> {
          return FakeHttpServer::Response{
              .code = absl::StrContains(request.uri, ":submit")
                          ? test_case.http_code
                          : 200};
        });
    PayloadUploadResult result =
        CreateUploader(server)->Upload(Payload(), CancellationToken::Never());
    EXPECT_EQ(result.outcome, PayloadUploadOutcome::kMaybeStored);
    EXPECT_THAT(result.status, StatusIs(test_case.status_code));
    EXPECT_FALSE(HasAbort(server->requests()));
    EXPECT_THAT(logger_->codes(), ElementsAre(test_case.diagnostic_code));
  }
}

TEST_F(ConfidentialComputePayloadUploaderTest,
       SubmitTransportErrorIsMaybeStoredWithoutAbort) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        if (absl::StrContains(request.uri, ":submit")) {
          return FakeHttpServer::Response{
              .transport_error = absl::UnavailableError("network lost")};
        }
        return FakeHttpServer::Response{.code = 200};
      });
  PayloadUploadResult result =
      CreateUploader(server)->Upload(Payload(), CancellationToken::Never());
  EXPECT_EQ(result.outcome, PayloadUploadOutcome::kMaybeStored);
  EXPECT_THAT(result.status, StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_FALSE(HasAbort(server->requests()));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorHttpTransport));
}

}  // namespace
}  // namespace fcp::client::confidentialcompute
