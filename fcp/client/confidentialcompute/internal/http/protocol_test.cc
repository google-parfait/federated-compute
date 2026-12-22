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
#include "fcp/client/confidentialcompute/internal/http/protocol.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "google/longrunning/operations.pb.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/time/time.h"
#include "fcp/base/compression.h"
#include "fcp/base/monitoring.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/http/http_client.h"
#include "fcp/client/confidentialcompute/http/http_helpers.h"
#include "fcp/client/confidentialcompute/internal/http/fake_http_server.h"
#include "fcp/client/confidentialcompute/internal/http/http_util.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/client/diagnostics/test_diagnostic_loggers.h"
#include "fcp/protos/federatedcompute/common.pb.h"
#include "fcp/protos/federatedcompute/confidential_aggregations.pb.h"

namespace fcp::client::confidentialcompute::internal {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::RecordingDiagnosticLogger;
using ::google::internal::federatedcompute::v1::
    AbortConfidentialAggregationRequest;
using ::google::internal::federatedcompute::v1::ForwardingInfo;
using ::google::internal::federatedcompute::v1::Resource;
using ::google::internal::federatedcompute::v1::ResourceCompressionFormat;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Optional;
using ::testing::Pair;
using ::testing::Property;
using ::testing::SizeIs;

std::unique_ptr<HttpClient> CreateClient(
    const std::shared_ptr<FakeHttpServer>& server) {
  return FakeHttpServer::CreateClient(server);
}

google::longrunning::Operation PendingOperation() {
  google::longrunning::Operation operation;
  operation.set_name("operations/pending");
  operation.set_done(false);
  return operation;
}

TEST(ProtocolRequestCreatorTest, CreatesProtobufRequests) {
  ProtocolRequestCreator request_creator("https://server/prefix", "api_key",
                                         {{"x-extra", "1"}});
  absl::StatusOr<BufferedRequest> request = request_creator.CreateRequest(
      "/v1/things", {{"b", "2"}, {"a", "1"}}, HttpRequest::Method::kPost,
      "body", /*is_protobuf_encoded=*/true, {{"x-additional", "2"}});
  ASSERT_THAT(request, IsOk());
  EXPECT_EQ(request->uri,
            "https://server/prefix/v1/things?%24alt=proto&a=1&b=2");
  EXPECT_EQ(request->method, HttpRequest::Method::kPost);
  EXPECT_THAT(
      request->headers,
      ElementsAre(Pair("x-extra", "1"), Pair("x-goog-api-key", "api_key"),
                  Pair("Content-Type", "application/x-protobuf"),
                  Pair("x-additional", "2")));
  EXPECT_THAT(request->body, Optional(std::string("body")));
}

TEST(ProtocolRequestCreatorTest, GetRequestsHaveNoBody) {
  ProtocolRequestCreator request_creator("https://server", "api_key");
  absl::StatusOr<BufferedRequest> request = request_creator.CreateRequest(
      "/v1/things", {}, HttpRequest::Method::kGet, "",
      /*is_protobuf_encoded=*/false);
  ASSERT_THAT(request, IsOk());
  EXPECT_EQ(request->uri, "https://server/v1/things");
  EXPECT_EQ(request->body, std::nullopt);
  EXPECT_THAT(request_creator.CreateRequest("/v1/things", {},
                                            HttpRequest::Method::kGet, "body",
                                            /*is_protobuf_encoded=*/false),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ProtocolRequestCreatorTest, CreatesFromForwardingInfo) {
  ForwardingInfo forwarding_info;
  forwarding_info.set_target_uri_prefix("https://forwarded/");
  (*forwarding_info.mutable_extra_request_headers())["x-extra"] = "1";
  absl::StatusOr<std::unique_ptr<ProtocolRequestCreator>> request_creator =
      ProtocolRequestCreator::Create("api_key", forwarding_info);
  ASSERT_THAT(request_creator, IsOk());
  absl::StatusOr<BufferedRequest> request =
      (*request_creator)
          ->CreateRequest("/v1/things", {}, HttpRequest::Method::kGet, "",
                          /*is_protobuf_encoded=*/false);
  ASSERT_THAT(request, IsOk());
  EXPECT_EQ(request->uri, "https://forwarded/v1/things");
  EXPECT_THAT(request->headers, ElementsAre(Pair("x-extra", "1"),
                                            Pair("x-goog-api-key", "api_key")));
  EXPECT_THAT(ProtocolRequestCreator::Create("api_key", ForwardingInfo()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ProtocolRequestCreatorTest, RejectsAPrefixWithAQueryOrFragment) {
  for (const char* prefix : {"https://server/path?q=1", "https://server#f",
                             "https://", "https:///path"}) {
    SCOPED_TRACE(prefix);
    ForwardingInfo forwarding_info;
    forwarding_info.set_target_uri_prefix(prefix);
    EXPECT_THAT(ProtocolRequestCreator::Create("api_key", forwarding_info),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  for (const char* base_uri :
       {"", "https://server/path?q=1", "https://server#f", "https://",
        "https:///path"}) {
    SCOPED_TRACE(base_uri);
    ProtocolRequestCreator direct_creator(base_uri, "api_key");
    EXPECT_THAT(direct_creator.CreateRequest("/v1/things", {},
                                             HttpRequest::Method::kGet, "",
                                             /*is_protobuf_encoded=*/false),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(ProtocolRequestCreatorTest, RejectsApiKeyWithControlChars) {
  for (const std::string& bad_key :
       {std::string("k\r\nInjected: 1"), std::string("k\nb"),
        std::string("k\0b", 3), std::string("k\x7f")}) {
    ProtocolRequestCreator request_creator("https://server", bad_key);
    EXPECT_THAT(request_creator.CreateRequest("/v1/things", {},
                                              HttpRequest::Method::kGet, "",
                                              /*is_protobuf_encoded=*/false),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(ProtocolRequestCreatorTest, RejectsFramingHeaders) {
  ForwardingInfo forwarding_info;
  forwarding_info.set_target_uri_prefix("https://server");
  (*forwarding_info.mutable_extra_request_headers())["content-length"] = "1";
  absl::StatusOr<std::unique_ptr<ProtocolRequestCreator>> request_creator =
      ProtocolRequestCreator::Create("api_key", forwarding_info);
  ASSERT_THAT(request_creator, IsOk());
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PerformProtocolRequest(
          *CreateClient(server), /*allow_localhost=*/false, **request_creator,
          "/v1/things", {}, HttpRequest::Method::kGet, "",
          /*is_protobuf_encoded=*/false, CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(server->requests(), IsEmpty());
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorRequestCreation));

  ProtocolRequestCreator plain_creator("https://server", "api_key");
  EXPECT_THAT(plain_creator.CreateRequest(
                  "/v1/things", {}, HttpRequest::Method::kGet, "",
                  /*is_protobuf_encoded=*/false, {{"Accept-Encoding", "gzip"}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ProtocolRequestCreatorTest, RejectsUnsafeExtraHeaders) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  for (const Header& header :
       {Header{"x-bad", "a\r\nInjected: 1"}, Header{"x-bad", "a\nb"},
        Header{"x-bad", std::string("a\0b", 3)}, Header{"x-bad\r", "a"},
        Header{"", "a"}, Header{"X-Goog-Api-Key", "other"},
        Header{"content-type", "text/plain"}, Header{"x:bad", "a"},
        Header{"x bad", "a"}, Header{"Host", "evil"}, Header{"host", "evil"},
        Header{"x-bad", "a\x01b"}, Header{"x-bad", "a\x7f"}}) {
    SCOPED_TRACE(header.first);
    ProtocolRequestCreator request_creator("https://server", "api_key",
                                           {header});
    RecordingDiagnosticLogger logger;
    EXPECT_THAT(
        PerformProtocolRequest(
            *CreateClient(server), /*allow_localhost=*/false, request_creator,
            "/v1/things", {}, HttpRequest::Method::kGet, "",
            /*is_protobuf_encoded=*/false, CancellationToken::Never(), logger),
        StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(logger.codes(),
                ElementsAre(DiagnosticCode::kErrorRequestCreation));
  }
  EXPECT_THAT(server->requests(), IsEmpty());
  ProtocolRequestCreator request_creator("https://server", "api_key");
  EXPECT_THAT(request_creator.CreateRequest(
                  "/v1/things", {}, HttpRequest::Method::kPost, "body",
                  /*is_protobuf_encoded=*/false,
                  {{"Content-Type", "application/octet-stream"}}),
              IsOk());
  EXPECT_THAT(request_creator.CreateRequest(
                  "/v1/things", {}, HttpRequest::Method::kPost, "body",
                  /*is_protobuf_encoded=*/false, {{"x-bad", "a\nb"}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  for (const Header& bad_additional :
       {Header{"x-goog-api-key", "other"}, Header{"Host", "evil"},
        Header{"host", "evil"}}) {
    EXPECT_THAT(request_creator.CreateRequest(
                    "/v1/things", {}, HttpRequest::Method::kPost, "body",
                    /*is_protobuf_encoded=*/false, {bad_additional}),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  EXPECT_THAT(request_creator.CreateRequest(
                  "/v1/things", {}, HttpRequest::Method::kPost, "body",
                  /*is_protobuf_encoded=*/true,
                  {{"Content-Type", "application/octet-stream"}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(request_creator.CreateRequest(
                  "/v1/things", {}, HttpRequest::Method::kPost, "body",
                  /*is_protobuf_encoded=*/false,
                  {{"Content-Type", "application/octet-stream"},
                   {"content-type", "text/plain"}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ProtocolRequestCreatorTest, AllowsTabsInHeaderValues) {
  ProtocolRequestCreator request_creator("https://server", "api_key",
                                         {{"x-ok", "a\tb"}});
  EXPECT_THAT(request_creator.CreateRequest("/v1/things", {},
                                            HttpRequest::Method::kGet, "",
                                            /*is_protobuf_encoded=*/false),
              IsOk());
}

TEST(ProtocolRequestCreatorTest, CreatesGetOperationRequests) {
  ProtocolRequestCreator request_creator("https://server", "api_key");
  absl::StatusOr<BufferedRequest> request =
      request_creator.CreateGetOperationRequest("operations/a/op:1");
  ASSERT_THAT(request, IsOk());
  EXPECT_EQ(request->uri, "https://server/v1/operations/a/op%3A1?%24alt=proto");
  EXPECT_EQ(request->method, HttpRequest::Method::kGet);
}

TEST(ProtocolRequestCreatorTest, RejectsInvalidOperationNames) {
  ProtocolRequestCreator request_creator("https://server", "api_key");
  for (const char* name :
       {"operations/../secret", "operations/./foo", "operations/a/..",
        "other/x", "operations", "operations/", "operations/a//b",
        "operations/a/", "operations/a?b", "operations/a#b", "operations/a b",
        "operations/a\\b", "operations/a\x01", "operations/a\x80"}) {
    SCOPED_TRACE(name);
    EXPECT_THAT(request_creator.CreateGetOperationRequest(name),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(PerformProtocolRequestTest, ForwardsRequestAndReturns2xxResponse) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{
            .code = 201, .body = "reply", .headers = {{"X-Reply", "1"}}};
      });
  ProtocolRequestCreator request_creator("https://server/prefix", "api_key",
                                         {{"x-extra", "v"}});
  RecordingDiagnosticLogger logger;
  absl::StatusOr<BufferedResponse> response = PerformProtocolRequest(
      *CreateClient(server), /*allow_localhost=*/false, request_creator,
      "/v1/things", {{"k", "1"}}, HttpRequest::Method::kPost, "payload",
      /*is_protobuf_encoded=*/true, CancellationToken::Never(), logger);
  ASSERT_THAT(response, IsOk());
  EXPECT_EQ(response->code, 201);
  EXPECT_EQ(response->body, "reply");
  EXPECT_THAT(response->headers,
              ElementsAre(Pair("X-Reply", "1"), Pair("Content-Length", "5")));
  ASSERT_THAT(server->requests(), SizeIs(1));
  const FakeHttpServer::Request request = server->requests()[0];
  EXPECT_EQ(request.uri, "https://server/prefix/v1/things?%24alt=proto&k=1");
  EXPECT_EQ(request.method, HttpRequest::Method::kPost);
  EXPECT_THAT(
      request.headers,
      ElementsAre(Pair("x-extra", "v"), Pair("x-goog-api-key", "api_key"),
                  Pair("Content-Type", "application/x-protobuf")));
  EXPECT_TRUE(request.has_body);
  EXPECT_EQ(request.body, "payload");
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(PerformProtocolRequestTest, EmptyPostBodyHasKnownSizeZero) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200};
      });
  ProtocolRequestCreator request_creator("https://server", "api_key");
  RecordingDiagnosticLogger logger;
  ASSERT_THAT(
      PerformProtocolRequest(
          *CreateClient(server), /*allow_localhost=*/false, request_creator,
          "/v1/empty", {}, HttpRequest::Method::kPost, "",
          /*is_protobuf_encoded=*/true, CancellationToken::Never(), logger),
      IsOk());
  ASSERT_THAT(server->requests(), SizeIs(1));
  FakeHttpServer::Request request = server->requests()[0];
  EXPECT_EQ(request.uri, "https://server/v1/empty?%24alt=proto");
  EXPECT_TRUE(request.has_body);
  EXPECT_EQ(request.body_size, 0);
  EXPECT_EQ(FindHeader(request.headers, "x-goog-api-key"), "api_key");
  EXPECT_EQ(FindHeader(request.headers, "Content-Type"), std::nullopt);
  EXPECT_EQ(FindHeader(request.headers, "Content-Encoding"), std::nullopt);
}

TEST(PerformProtocolRequestTest, RequestCreationErrorIsLoggedAndNotSent) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  ProtocolRequestCreator request_creator("https://server", "api_key");
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PerformProtocolRequest(
          *CreateClient(server), /*allow_localhost=*/false, request_creator,
          "v1/missing-slash", {}, HttpRequest::Method::kGet, "",
          /*is_protobuf_encoded=*/false, CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(server->requests(), IsEmpty());
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorRequestCreation));
}

TEST(PerformProtocolRequestTest,
     Non2xxHttpResponseReturnsMappedErrorAndLogsDiagnostic) {
  struct Case {
    int code;
    absl::StatusCode status_code;
    DiagnosticCode diagnostic_code;
  };
  for (const Case& test_case : {
           Case{409, absl::StatusCode::kAborted,
                DiagnosticCode::kErrorHttpConflict},
           Case{500, absl::StatusCode::kInternal,
                DiagnosticCode::kErrorHttpServerError},
       }) {
    SCOPED_TRACE(test_case.code);
    auto server = std::make_shared<FakeHttpServer>(
        [&test_case](const FakeHttpServer::Request&)
            -> std::optional<FakeHttpServer::Response> {
          return FakeHttpServer::Response{.code = test_case.code,
                                          .body = "failure"};
        });
    ProtocolRequestCreator request_creator("https://server", "api_key");
    RecordingDiagnosticLogger logger;
    EXPECT_THAT(
        PerformProtocolRequest(
            *CreateClient(server), /*allow_localhost=*/false, request_creator,
            "/v1/things", {}, HttpRequest::Method::kGet, "",
            /*is_protobuf_encoded=*/false, CancellationToken::Never(), logger),
        StatusIs(test_case.status_code, HasSubstr("failure")));
    EXPECT_THAT(logger.codes(), ElementsAre(test_case.diagnostic_code));
  }
}

TEST(PerformProtocolRequestTest,
     TransportErrorReturnsUnavailableAndLogsDiagnostic) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{
            .transport_error = absl::AbortedError("connection reset")};
      });
  ProtocolRequestCreator request_creator("https://server", "api_key");
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PerformProtocolRequest(
          *CreateClient(server), /*allow_localhost=*/false, request_creator,
          "/v1/things", {}, HttpRequest::Method::kGet, "",
          /*is_protobuf_encoded=*/false, CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_THAT(logger.codes(), ElementsAre(DiagnosticCode::kErrorHttpTransport));
}

TEST(PerformProtocolRequestTest, LocalhostOnlyAllowedWhenEnabled) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200};
      });
  ProtocolRequestCreator request_creator("http://localhost:8080", "api_key");
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PerformProtocolRequest(
          *CreateClient(server), /*allow_localhost=*/false, request_creator,
          "/v1/things", {}, HttpRequest::Method::kGet, "",
          /*is_protobuf_encoded=*/false, CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(server->requests(), IsEmpty());
  EXPECT_THAT(logger.codes(), ElementsAre(DiagnosticCode::kErrorInsecureUri));

  RecordingDiagnosticLogger allowed_logger;
  EXPECT_THAT(PerformProtocolRequest(
                  *CreateClient(server), /*allow_localhost=*/true,
                  request_creator, "/v1/things", {}, HttpRequest::Method::kGet,
                  "", /*is_protobuf_encoded=*/false, CancellationToken::Never(),
                  allowed_logger),
              IsOk());
  EXPECT_THAT(server->requests(), SizeIs(1));
  EXPECT_THAT(allowed_logger.codes(), IsEmpty());
}

TEST(PerformProtocolRequestTest, CanceledTokenSendsNothingAndLogsNothing) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  ProtocolRequestCreator request_creator("https://server", "api_key");
  CancellationToken token;
  token.Cancel();
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PerformProtocolRequest(*CreateClient(server), /*allow_localhost=*/false,
                             request_creator, "/v1/things", {},
                             HttpRequest::Method::kGet, "",
                             /*is_protobuf_encoded=*/false, token, logger),
      StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(server->requests(), IsEmpty());
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(PollOperationUntilDoneTest, DoneOperationNeedsNoPoll) {
  google::longrunning::Operation done;
  done.set_name("operations/done");
  done.set_done(true);
  done.mutable_response()->set_type_url("type.googleapis.com/Empty");
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  ProtocolRequestCreator request_creator("https://server", "api_key");
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(PollOperationUntilDone(*CreateClient(server),
                                     /*allow_localhost=*/false, request_creator,
                                     done, CancellationToken::Never(), logger),
              IsOkAndHolds(Property(&google::longrunning::Operation::name,
                                    "operations/done")));
  EXPECT_THAT(server->requests(), IsEmpty());
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(PollOperationUntilDoneTest, ReturnsTheDoneOperation) {
  google::longrunning::Operation done;
  done.set_name("operations/done");
  done.set_done(true);
  done.mutable_response()->set_type_url("type.googleapis.com/Empty");
  auto server = std::make_shared<FakeHttpServer>(
      [&](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200,
                                        .body = done.SerializeAsString()};
      });
  ProtocolRequestCreator request_creator("https://server", "api_key");
  std::unique_ptr<HttpClient> client = CreateClient(server);
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(PollOperationUntilDone(
                  *client, /*allow_localhost=*/false, request_creator,
                  PendingOperation(), CancellationToken::Never(), logger,
                  /*polling_interval=*/absl::Milliseconds(1)),
              IsOkAndHolds(Property(&google::longrunning::Operation::name,
                                    "operations/done")));
}

TEST(PollOperationUntilDoneTest, PollsUntilDone) {
  google::longrunning::Operation done;
  done.set_name("operations/pending");
  done.set_done(true);
  done.mutable_response()->set_type_url("type.googleapis.com/Empty");
  auto server = std::make_shared<FakeHttpServer>(
      [&done](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200,
                                        .body = done.SerializeAsString()};
      });
  ProtocolRequestCreator request_creator("https://server", "api_key");
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PollOperationUntilDone(*CreateClient(server), /*allow_localhost=*/false,
                             request_creator, PendingOperation(),
                             CancellationToken::Never(), logger,
                             /*polling_interval=*/absl::Milliseconds(1)),
      IsOk());
  ASSERT_THAT(server->requests(), SizeIs(1));
  EXPECT_EQ(server->requests()[0].uri,
            "https://server/v1/operations/pending?%24alt=proto");
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(PollOperationUntilDoneTest, PollsUntilTheOperationIsDone) {
  int polls = 0;
  auto server = std::make_shared<FakeHttpServer>(
      [&polls](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        google::longrunning::Operation operation = PendingOperation();
        if (++polls == 3) {
          operation.set_done(true);
          operation.mutable_response()->set_type_url(
              "type.googleapis.com/Empty");
        }
        return FakeHttpServer::Response{.code = 200,
                                        .body = operation.SerializeAsString()};
      });
  ProtocolRequestCreator request_creator("https://server", "api_key");
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PollOperationUntilDone(*CreateClient(server), /*allow_localhost=*/false,
                             request_creator, PendingOperation(),
                             CancellationToken::Never(), logger,
                             /*polling_interval=*/absl::Milliseconds(1)),
      IsOkAndHolds(Property(&google::longrunning::Operation::done, true)));
  EXPECT_THAT(server->requests(), SizeIs(3));
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(PollOperationUntilDoneTest, FailedOperationIsLogged) {
  google::longrunning::Operation failed;
  failed.set_name("operations/failed");
  failed.set_done(true);
  failed.mutable_error()->set_code(14);  // UNAVAILABLE
  ProtocolRequestCreator request_creator("https://server", "api_key");
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(PollOperationUntilDone(
                  *CreateClient(server), /*allow_localhost=*/false,
                  request_creator, failed, CancellationToken::Never(), logger),
              StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorOperationFailed));
}

TEST(PollOperationUntilDoneTest, SanitizesFailedOperationErrorMessage) {
  google::longrunning::Operation failed;
  failed.set_name("operations/failed");
  failed.set_done(true);
  failed.mutable_error()->set_code(14);  // UNAVAILABLE
  failed.mutable_error()->set_message(
      std::string("see https://server/clients/secret?sig=1 \x01 ") +
      std::string(3000, 'y') + "!");
  ProtocolRequestCreator request_creator("https://server", "api_key");
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PollOperationUntilDone(*CreateClient(server), /*allow_localhost=*/false,
                             request_creator, failed,
                             CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kUnavailable,
               AllOf(HasSubstr("see https://server/clients/<redacted> "),
                     HasSubstr("\\x01"), Not(HasSubstr("secret")),
                     Not(HasSubstr("sig=")), Not(HasSubstr("\x01")),
                     Not(HasSubstr("!")))));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorOperationFailed));
}

TEST(PollOperationUntilDoneTest, OperationWithoutResponseIsAMissingField) {
  google::longrunning::Operation done;
  done.set_name("operations/done");
  done.set_done(true);
  ProtocolRequestCreator request_creator("https://server", "api_key");
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(PollOperationUntilDone(*CreateClient(server),
                                     /*allow_localhost=*/false, request_creator,
                                     done, CancellationToken::Never(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorResponseMissingField));
}

TEST(PollOperationUntilDoneTest, ErrorWithOkCodeIsAnInvalidResponse) {
  google::longrunning::Operation done;
  done.set_name("operations/done");
  done.set_done(true);
  done.mutable_error()->set_code(0);
  done.mutable_error()->set_message("not really an error");
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  ProtocolRequestCreator request_creator("https://server", "api_key");
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(PollOperationUntilDone(*CreateClient(server),
                                     /*allow_localhost=*/false, request_creator,
                                     done, CancellationToken::Never(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorInvalidResponse));
}

TEST(PollOperationUntilDoneTest, UnparseableOperationIsAnInvalidResponse) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200, .body = "not a proto"};
      });
  ProtocolRequestCreator request_creator("https://server", "api_key");
  std::unique_ptr<HttpClient> client = CreateClient(server);
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(PollOperationUntilDone(*client, /*allow_localhost=*/false,
                                     request_creator, PendingOperation(),
                                     CancellationToken::Never(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorInvalidResponse));
}

TEST(PollOperationUntilDoneTest, PendingOperationWithoutNameIsAMissingField) {
  google::longrunning::Operation pending;
  pending.set_done(false);
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  ProtocolRequestCreator request_creator("https://server", "api_key");
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(PollOperationUntilDone(
                  *CreateClient(server), /*allow_localhost=*/false,
                  request_creator, pending, CancellationToken::Never(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(server->requests(), IsEmpty());
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorResponseMissingField));
}

TEST(PollOperationUntilDoneTest, InvalidOperationNameIsARequestCreationError) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  ProtocolRequestCreator request_creator("https://server", "api_key");
  for (const char* name :
       {"operations/../secret", "operations/./foo", "other/x", "operations/",
        "operations/a//b", "operations/a/", "operations/a?b",
        "operations/a#b"}) {
    SCOPED_TRACE(name);
    google::longrunning::Operation pending = PendingOperation();
    pending.set_name(name);
    RecordingDiagnosticLogger logger;
    EXPECT_THAT(
        PollOperationUntilDone(*CreateClient(server), /*allow_localhost=*/false,
                               request_creator, pending,
                               CancellationToken::Never(), logger,
                               /*polling_interval=*/absl::Milliseconds(1)),
        StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(logger.codes(),
                ElementsAre(DiagnosticCode::kErrorRequestCreation));
  }
  EXPECT_THAT(server->requests(), IsEmpty());
}

TEST(PollOperationUntilDoneTest, UnbuildablePollIsARequestCreationError) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  ProtocolRequestCreator request_creator("https://server", "api_key",
                                         {{"x-bad", "a\nb"}});
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PollOperationUntilDone(*CreateClient(server), /*allow_localhost=*/false,
                             request_creator, PendingOperation(),
                             CancellationToken::Never(), logger,
                             /*polling_interval=*/absl::Milliseconds(1)),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(server->requests(), IsEmpty());
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorRequestCreation));
}

TEST(PollOperationUntilDoneTest, FailedPollIsReturned) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 500};
      });
  ProtocolRequestCreator request_creator("https://server", "api_key");
  RecordingDiagnosticLogger logger;
  absl::StatusOr<google::longrunning::Operation> result =
      PollOperationUntilDone(*CreateClient(server), /*allow_localhost=*/false,
                             request_creator, PendingOperation(),
                             CancellationToken::Never(), logger,
                             /*polling_interval=*/absl::Milliseconds(1));
  EXPECT_THAT(result,
              StatusIs(absl::StatusCode::kInternal, HasSubstr("code: 500")));
  EXPECT_THAT(server->requests(), SizeIs(1));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorHttpServerError));
}

TEST(PollOperationUntilDoneTest, GivesUpAfterTheMaximumNumberOfPolls) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        FakeHttpServer::Response response;
        response.body = PendingOperation().SerializeAsString();
        return response;
      });
  ProtocolRequestCreator request_creator("https://server", "api_key");
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PollOperationUntilDone(*CreateClient(server), /*allow_localhost=*/false,
                             request_creator, PendingOperation(),
                             CancellationToken::Never(), logger,
                             /*polling_interval=*/absl::Milliseconds(1),
                             /*max_poll_attempts=*/2),
      StatusIs(absl::StatusCode::kDeadlineExceeded));
  EXPECT_THAT(server->requests(), SizeIs(2));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorOperationTimeout));
}

TEST(PollOperationUntilDoneTest, CanceledTokenDoesNotWait) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  ProtocolRequestCreator request_creator("https://server", "api_key");
  CancellationToken token;
  token.Cancel();
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PollOperationUntilDone(*CreateClient(server), /*allow_localhost=*/false,
                             request_creator, PendingOperation(), token, logger,
                             /*polling_interval=*/absl::Hours(1)),
      StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(server->requests(), IsEmpty());
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(PollOperationUntilDoneTest, CancelDuringPollStopsBeforeNextPoll) {
  CancellationToken token;
  auto server = std::make_shared<FakeHttpServer>(
      [&token](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        token.Cancel();
        return FakeHttpServer::Response{
            .code = 200, .body = PendingOperation().SerializeAsString()};
      });
  ProtocolRequestCreator request_creator("https://server", "api_key");
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PollOperationUntilDone(*CreateClient(server), /*allow_localhost=*/false,
                             request_creator, PendingOperation(), token, logger,
                             /*polling_interval=*/absl::Milliseconds(1)),
      StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(server->requests(), SizeIs(1));
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(ResolveForwardingInfoTest, ResolvesRelativeAndAbsolutePrefixes) {
  RecordingDiagnosticLogger logger;
  ForwardingInfo relative;
  relative.set_target_uri_prefix("/other/path");
  EXPECT_THAT(
      ResolveForwardingInfo("https://server:8080/some/path", relative, logger),
      IsOkAndHolds(Property(&ForwardingInfo::target_uri_prefix,
                            "https://server:8080/other/path")));
  ForwardingInfo absolute;
  absolute.set_target_uri_prefix("https://elsewhere/path");
  EXPECT_THAT(
      ResolveForwardingInfo("https://server/some/path", absolute, logger),
      IsOkAndHolds(Property(&ForwardingInfo::target_uri_prefix,
                            "https://elsewhere/path")));
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(ResolveForwardingInfoTest, RelativePrefixOnAUriWithoutPath) {
  RecordingDiagnosticLogger logger;
  ForwardingInfo relative;
  relative.set_target_uri_prefix("/other/path");
  EXPECT_THAT(ResolveForwardingInfo("https://host", relative, logger),
              IsOkAndHolds(Property(&ForwardingInfo::target_uri_prefix,
                                    "https://host/other/path")));
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(ResolveForwardingInfoTest, RelativePrefixDropsTheQueryAndKeepsHeaders) {
  RecordingDiagnosticLogger logger;
  ForwardingInfo relative;
  relative.set_target_uri_prefix("/p");
  (*relative.mutable_extra_request_headers())["x-extra"] = "1";
  for (const char* previous_uri :
       {"https://host?q=1", "https://host/path?q=1", "https://host#f"}) {
    SCOPED_TRACE(previous_uri);
    absl::StatusOr<ForwardingInfo> resolved =
        ResolveForwardingInfo(previous_uri, relative, logger);
    ASSERT_THAT(resolved, IsOk());
    EXPECT_EQ(resolved->target_uri_prefix(), "https://host/p");
    EXPECT_THAT(resolved->extra_request_headers(),
                ElementsAre(Pair("x-extra", "1")));
  }
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(ResolveForwardingInfoTest, EmptyPrefixIsAMissingField) {
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(ResolveForwardingInfo("https://server", ForwardingInfo(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorResponseMissingField));
}

TEST(ResolveForwardingInfoTest, RejectsProtocolRelativeAndInvalidPreviousUri) {
  ForwardingInfo protocol_relative;
  protocol_relative.set_target_uri_prefix("//other.example/path");
  {
    RecordingDiagnosticLogger logger;
    EXPECT_THAT(
        ResolveForwardingInfo("https://server/a", protocol_relative, logger),
        StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(logger.codes(),
                ElementsAre(DiagnosticCode::kErrorInvalidResponse));
  }

  ForwardingInfo relative;
  relative.set_target_uri_prefix("/p");
  for (const char* bad_previous : {"server/path", "https://", "https:///a"}) {
    SCOPED_TRACE(bad_previous);
    RecordingDiagnosticLogger logger;
    EXPECT_THAT(ResolveForwardingInfo(bad_previous, relative, logger),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(logger.codes(),
                ElementsAre(DiagnosticCode::kErrorInvalidResponse));
  }
}

TEST(AbortSessionTest, SendsTheAbort) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 500};
      });
  ForwardingInfo forwarding_info;
  forwarding_info.set_target_uri_prefix("https://server");
  AbortSession(*CreateClient(server), /*allow_localhost=*/false, "api_key",
               forwarding_info, "agg", "token", absl::InternalError("stopping"),
               CancellationToken::Never());
  ASSERT_THAT(server->requests(), SizeIs(1));
  FakeHttpServer::Request request = server->requests()[0];
  EXPECT_EQ(request.uri,
            "https://server/v1/confidentialaggregations/agg/clients/"
            "token:abort?%24alt=proto");
  EXPECT_EQ(request.method, HttpRequest::Method::kPost);
  AbortConfidentialAggregationRequest abort;
  ASSERT_TRUE(abort.ParseFromString(request.body));
  EXPECT_EQ(abort.status().code(),
            static_cast<int>(absl::StatusCode::kInternal));
  EXPECT_THAT(abort.status().message(), IsEmpty());
}

TEST(AbortSessionTest, SendsNothingWithoutIds) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  ForwardingInfo forwarding_info;
  forwarding_info.set_target_uri_prefix("https://server");
  AbortSession(*CreateClient(server), /*allow_localhost=*/false, "api_key",
               forwarding_info, "", "token", absl::InternalError("stopping"),
               CancellationToken::Never());
  AbortSession(*CreateClient(server), /*allow_localhost=*/false, "api_key",
               forwarding_info, ".", "token", absl::InternalError("stopping"),
               CancellationToken::Never());
  AbortSession(*CreateClient(server), /*allow_localhost=*/false, "api_key",
               forwarding_info, "..", "token", absl::InternalError("stopping"),
               CancellationToken::Never());
  AbortSession(*CreateClient(server), /*allow_localhost=*/false, "api_key",
               forwarding_info, "agg", "", absl::InternalError("stopping"),
               CancellationToken::Never());
  AbortSession(*CreateClient(server), /*allow_localhost=*/false, "api_key",
               ForwardingInfo(), "agg", "token",
               absl::InternalError("stopping"), CancellationToken::Never());
  EXPECT_THAT(server->requests(), IsEmpty());
}

TEST(AbortSessionTest, CanceledTokenSendsNothing) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  ForwardingInfo forwarding_info;
  forwarding_info.set_target_uri_prefix("https://server");
  CancellationToken token;
  token.Cancel();
  AbortSession(*CreateClient(server), /*allow_localhost=*/false, "api_key",
               forwarding_info, "agg", "token", absl::InternalError("stopping"),
               token);
  EXPECT_THAT(server->requests(), IsEmpty());
}

std::string GzipOrDie(const std::string& data) {
  absl::StatusOr<std::string> compressed = fcp::CompressWithGzip(data);
  FCP_CHECK(compressed.ok());
  return *compressed;
}

std::shared_ptr<FakeHttpServer> ServerReturning(std::string body,
                                                std::string content_type) {
  return std::make_shared<FakeHttpServer>(
      [body = std::move(body),
       content_type = std::move(content_type)](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{
            .code = 200,
            .body = body,
            .headers = {{"Content-Type", content_type}}};
      });
}

TEST(FetchResourceTest, ReturnsPlainResources) {
  Resource inline_resource;
  inline_resource.mutable_inline_resource()->set_data("inline");
  Resource uri_resource;
  uri_resource.set_uri("https://server/resource");
  std::shared_ptr<FakeHttpServer> server =
      ServerReturning("downloaded", "application/octet-stream");
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      FetchResource(*CreateClient(server), /*allow_localhost=*/false,
                    inline_resource, CancellationToken::Never(), logger),
      IsOkAndHolds("inline"));
  EXPECT_THAT(FetchResource(*CreateClient(server), /*allow_localhost=*/false,
                            uri_resource, CancellationToken::Never(), logger),
              IsOkAndHolds("downloaded"));
  EXPECT_THAT(FetchResource(*CreateClient(server), /*allow_localhost=*/false,
                            Resource(), CancellationToken::Never(), logger),
              IsOkAndHolds(""));
  EXPECT_THAT(server->requests(), SizeIs(1));
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(FetchResourceTest, NonHttpsResourceIsLogged) {
  Resource resource;
  resource.set_uri("http://server/resource");
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(FetchResource(*CreateClient(server), /*allow_localhost=*/false,
                            resource, CancellationToken::Never(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(), ElementsAre(DiagnosticCode::kErrorInsecureUri));
}

TEST(FetchResourceTest, HttpErrorIsLogged) {
  struct Case {
    int code;
    absl::StatusCode status_code;
    DiagnosticCode diagnostic_code;
  };
  for (const Case& test_case : {Case{404, absl::StatusCode::kNotFound,
                                     DiagnosticCode::kErrorHttpClientError},
                                Case{503, absl::StatusCode::kUnavailable,
                                     DiagnosticCode::kErrorHttpServerError}}) {
    SCOPED_TRACE(test_case.code);
    Resource resource;
    resource.set_uri("https://server/resource");
    auto server = std::make_shared<FakeHttpServer>(
        [&test_case](const FakeHttpServer::Request&)
            -> std::optional<FakeHttpServer::Response> {
          return FakeHttpServer::Response{.code = test_case.code,
                                          .body = "no resource"};
        });
    RecordingDiagnosticLogger logger;
    EXPECT_THAT(FetchResource(*CreateClient(server), /*allow_localhost=*/false,
                              resource, CancellationToken::Never(), logger),
                StatusIs(test_case.status_code, HasSubstr("no resource")));
    EXPECT_THAT(logger.codes(), ElementsAre(test_case.diagnostic_code));
  }
}

TEST(FetchResourceTest, InsecureResourceUriIsRedactedInTheStatus) {
  Resource resource;
  resource.set_uri("http://server/resource?X-Goog-Signature=secret");
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  RecordingDiagnosticLogger logger;
  absl::StatusOr<std::string> result =
      FetchResource(*CreateClient(server), /*allow_localhost=*/false, resource,
                    CancellationToken::Never(), logger);
  EXPECT_THAT(result, StatusIs(absl::StatusCode::kInvalidArgument,
                               Not(HasSubstr("secret"))));
}

TEST(FetchResourceTest, InlineResourceWithUnspecifiedCompressionIsAsIs) {
  const std::string gzipped = GzipOrDie("inline");
  Resource resource;
  resource.mutable_inline_resource()->set_data(gzipped);
  resource.mutable_inline_resource()->set_compression_format(
      ResourceCompressionFormat::RESOURCE_COMPRESSION_FORMAT_UNSPECIFIED);
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(FetchResource(*CreateClient(server), /*allow_localhost=*/false,
                            resource, CancellationToken::Never(), logger),
              IsOkAndHolds(gzipped));
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(FetchResourceTest, GzippedResourcesAreDecompressed) {
  Resource inline_resource;
  inline_resource.mutable_inline_resource()->set_data(GzipOrDie("inline"));
  inline_resource.mutable_inline_resource()->set_compression_format(
      ResourceCompressionFormat::RESOURCE_COMPRESSION_FORMAT_GZIP);
  Resource uri_resource;
  uri_resource.set_uri("https://server/resource");
  std::shared_ptr<FakeHttpServer> server =
      ServerReturning(GzipOrDie("downloaded"), "application/x-protobuf+gzip");
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      FetchResource(*CreateClient(server), /*allow_localhost=*/false,
                    inline_resource, CancellationToken::Never(), logger),
      IsOkAndHolds("inline"));
  EXPECT_THAT(FetchResource(*CreateClient(server), /*allow_localhost=*/false,
                            uri_resource, CancellationToken::Never(), logger),
              IsOkAndHolds("downloaded"));
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(FetchResourceTest, GzipBombsAreRejected) {
  const std::string bomb = GzipOrDie(std::string(17 * 1024 * 1024, '\0'));
  Resource inline_resource;
  inline_resource.mutable_inline_resource()->set_data(bomb);
  inline_resource.mutable_inline_resource()->set_compression_format(
      ResourceCompressionFormat::RESOURCE_COMPRESSION_FORMAT_GZIP);
  Resource uri_resource;
  uri_resource.set_uri("https://server/resource");
  std::shared_ptr<FakeHttpServer> server =
      ServerReturning(bomb, "application/x-protobuf+gzip");
  for (const Resource& resource : {inline_resource, uri_resource}) {
    RecordingDiagnosticLogger logger;
    EXPECT_THAT(FetchResource(*CreateClient(server), /*allow_localhost=*/false,
                              resource, CancellationToken::Never(), logger),
                StatusIs(absl::StatusCode::kResourceExhausted));
    EXPECT_THAT(
        logger.codes(),
        ElementsAre(DiagnosticCode::kErrorResourceDecompressedTooLarge));
  }
}

TEST(FetchResourceTest, UndecompressibleResourceIsLogged) {
  Resource resource;
  resource.mutable_inline_resource()->set_data("not gzip");
  resource.mutable_inline_resource()->set_compression_format(
      ResourceCompressionFormat::RESOURCE_COMPRESSION_FORMAT_GZIP);
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(FetchResource(*CreateClient(server), /*allow_localhost=*/false,
                            resource, CancellationToken::Never(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorResourceDecompression));
}

TEST(FetchResourceTest, MalformedGzipDownloadIsLogged) {
  Resource resource;
  resource.set_uri("https://server/resource");
  std::shared_ptr<FakeHttpServer> server =
      ServerReturning("not gzip", "application/x-protobuf+gzip");
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(FetchResource(*CreateClient(server), /*allow_localhost=*/false,
                            resource, CancellationToken::Never(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorResourceDecompression));
}

TEST(FetchResourceTest, DownloadsFromLocalhostIfAllowed) {
  Resource resource;
  resource.set_uri("http://localhost:8080/resource");
  std::shared_ptr<FakeHttpServer> server =
      ServerReturning("downloaded", "application/octet-stream");
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(FetchResource(*CreateClient(server), /*allow_localhost=*/true,
                            resource, CancellationToken::Never(), logger),
              IsOkAndHolds("downloaded"));
  EXPECT_THAT(server->requests(), SizeIs(1));
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(FetchResourceTest, DownloadWithoutAContentTypeIsReturned) {
  Resource resource;
  resource.set_uri("https://server/resource");
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200, .body = "downloaded"};
      });
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(FetchResource(*CreateClient(server), /*allow_localhost=*/false,
                            resource, CancellationToken::Never(), logger),
              IsOkAndHolds("downloaded"));
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(FetchResourceTest, GzipMediaTypeWithParametersIsDecompressed) {
  Resource resource;
  resource.set_uri("https://server/resource");
  for (const char* content_type :
       {"application/octet-stream+GZIP; charset=utf-8",
        "application/octet-stream+gzip ; foo=bar"}) {
    SCOPED_TRACE(content_type);
    std::shared_ptr<FakeHttpServer> server =
        ServerReturning(GzipOrDie("data"), content_type);
    RecordingDiagnosticLogger logger;
    EXPECT_THAT(FetchResource(*CreateClient(server), /*allow_localhost=*/false,
                              resource, CancellationToken::Never(), logger),
                IsOkAndHolds("data"));
    EXPECT_THAT(logger.codes(), IsEmpty());
  }
}

TEST(FetchResourceTest, EmptyUriIsAnInvalidResponse) {
  Resource resource;
  resource.set_uri("");
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(FetchResource(*CreateClient(server), /*allow_localhost=*/false,
                            resource, CancellationToken::Never(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(server->requests(), IsEmpty());
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorInvalidResponse));
}

TEST(FetchResourceTest, UnknownInlineCompressionFormatIsRejected) {
  Resource resource;
  resource.mutable_inline_resource()->set_data("data");
  resource.mutable_inline_resource()->set_compression_format(
      static_cast<ResourceCompressionFormat>(99));
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(FetchResource(*CreateClient(server), /*allow_localhost=*/false,
                            resource, CancellationToken::Never(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorInvalidResponse));
}

}  // namespace
}  // namespace fcp::client::confidentialcompute::internal
