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
#include "fcp/client/confidentialcompute/internal/http/http_util.h"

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
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/notification.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/http/http_client.h"
#include "fcp/client/confidentialcompute/http/http_client_factory.h"
#include "fcp/client/confidentialcompute/http/http_helpers.h"
#include "fcp/client/confidentialcompute/internal/http/fake_http_server.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/client/diagnostics/test_diagnostic_loggers.h"

namespace fcp::client::confidentialcompute::internal {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::RecordingDiagnosticLogger;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Pair;
using ::testing::SizeIs;

BufferedRequest GetRequest() {
  return BufferedRequest{.uri = "https://server/resource",
                         .method = HttpRequest::Method::kGet};
}

std::unique_ptr<HttpClient> CreateClient(
    const std::shared_ptr<FakeHttpServer>& server) {
  return FakeHttpServer::CreateClient(server);
}

TEST(RedactUriTest, HandlesEmptyAndPlainStrings) {
  EXPECT_EQ(RedactUri(""), "");
  EXPECT_EQ(RedactUri("foo"), "foo");
  EXPECT_EQ(RedactUri("://"), "://");
  EXPECT_EQ(RedactUri("https://"), "https://");
  EXPECT_EQ(RedactUri("https:///"), "https:///");
}

TEST(RedactUriTest, StripsUserinfoInAuthorityOnly) {
  EXPECT_EQ(RedactUri("https://user:pass@host/path"), "https://host/path");
  EXPECT_EQ(RedactUri("https://user@host"), "https://host");
  EXPECT_EQ(RedactUri("https://@host/path"), "https://host/path");
  EXPECT_EQ(RedactUri("https://a@b@host/path"), "https://host/path");
  EXPECT_EQ(RedactUri("https://host/a@b"), "https://host/a@b");
  EXPECT_EQ(RedactUri("https://host/path?u@v#x@y"), "https://host/path");
}

TEST(RedactUriTest, StripsQueryAndFragment) {
  EXPECT_EQ(RedactUri("?a=1"), "");
  EXPECT_EQ(RedactUri("#frag"), "");
  EXPECT_EQ(RedactUri("https://host/path?a=1#frag"), "https://host/path");
  EXPECT_EQ(RedactUri("https://host/path#frag?a=1"), "https://host/path");
  EXPECT_EQ(RedactUri("https://host/path?"), "https://host/path");
  EXPECT_EQ(RedactUri("https://host/path#"), "https://host/path");
  EXPECT_EQ(RedactUri("https://host?sig=1"), "https://host");
  EXPECT_EQ(RedactUri("https://storage/plan?X-Goog-Signature=abc#f"),
            "https://storage/plan");
}

TEST(RedactUriTest, RedactsClientsPathSegments) {
  EXPECT_EQ(RedactUri("https://host/clients/"),
            "https://host/clients/<redacted>");
  EXPECT_EQ(RedactUri("https://host/clients//next"),
            "https://host/clients/<redacted>/next");
  EXPECT_EQ(RedactUri("https://host/clients/tok"),
            "https://host/clients/<redacted>");
  EXPECT_EQ(RedactUri("https://host/clients/tok:abort"),
            "https://host/clients/<redacted>:abort");
  EXPECT_EQ(RedactUri("https://host/clients/tok/sub"),
            "https://host/clients/<redacted>/sub");
  EXPECT_EQ(RedactUri("https://host/clients/:abort"),
            "https://host/clients/<redacted>:abort");
  EXPECT_EQ(RedactUri("https://host/clients/a/clients/b:act"),
            "https://host/clients/<redacted>/clients/<redacted>:act");
  EXPECT_EQ(RedactUri("https://host/clients/tok?sig=1#f"),
            "https://host/clients/<redacted>");
  EXPECT_EQ(RedactUri("https://host/clients/clients/tok"),
            "https://host/clients/<redacted>/tok");
}

TEST(RedactUriTest, RedactsMediaPaths) {
  EXPECT_EQ(RedactUri("https://host/media/"), "https://host/media/<redacted>");
  EXPECT_EQ(RedactUri("https://host/media/a/b/c"),
            "https://host/media/<redacted>");
  EXPECT_EQ(RedactUri("https://host/media/a?sig=1#f"),
            "https://host/media/<redacted>");
  EXPECT_EQ(RedactUri("https://host/clients/tok/media/res"),
            "https://host/clients/<redacted>/media/<redacted>");
  EXPECT_EQ(RedactUri("https://host/media/clients/tok"),
            "https://host/media/<redacted>");
}

TEST(RedactUriTest, PreservesNonSensitiveIdsAndAuthority) {
  EXPECT_EQ(
      RedactUri("https://server:8443/v1/populations/p/taskassignments/session:"
                "performmultiple"),
      "https://server:8443/v1/populations/p/taskassignments/session:"
      "performmultiple");
  EXPECT_EQ(RedactUri("https://server/v1/confidentialaggregations/agg_id"),
            "https://server/v1/confidentialaggregations/agg_id");
}

TEST(CheckHttpStatusTest, SuccessIsOk) {
  for (int code : {200, 204, 299}) {
    SCOPED_TRACE(code);
    RecordingDiagnosticLogger logger;
    EXPECT_THAT(
        CheckHttpStatus(BufferedResponse{.code = code, .body = "x"}, logger),
        IsOk());
    EXPECT_THAT(logger.codes(), IsEmpty());
  }
}

TEST(CheckHttpStatusTest, LogsTheCauseOfAFailedResponse) {
  struct Case {
    int code;
    absl::StatusCode status_code;
    DiagnosticCode diagnostic_code;
  };
  for (const Case& test_case : {
           Case{400, absl::StatusCode::kInvalidArgument,
                DiagnosticCode::kErrorHttpClientError},
           Case{401, absl::StatusCode::kUnauthenticated,
                DiagnosticCode::kErrorHttpPermissionDenied},
           Case{403, absl::StatusCode::kPermissionDenied,
                DiagnosticCode::kErrorHttpPermissionDenied},
           Case{404, absl::StatusCode::kNotFound,
                DiagnosticCode::kErrorHttpClientError},
           Case{409, absl::StatusCode::kAborted,
                DiagnosticCode::kErrorHttpConflict},
           Case{418, absl::StatusCode::kFailedPrecondition,
                DiagnosticCode::kErrorHttpClientError},
           Case{429, absl::StatusCode::kResourceExhausted,
                DiagnosticCode::kErrorHttpTooManyRequests},
           // 499 maps to CANCELLED, but it's the server's answer, not a
           // cancellation.
           Case{499, absl::StatusCode::kCancelled,
                DiagnosticCode::kErrorHttpClientError},
           Case{500, absl::StatusCode::kInternal,
                DiagnosticCode::kErrorHttpServerError},
           Case{501, absl::StatusCode::kUnimplemented,
                DiagnosticCode::kErrorHttpServerError},
           Case{503, absl::StatusCode::kUnavailable,
                DiagnosticCode::kErrorHttpServerError},
           Case{504, absl::StatusCode::kDeadlineExceeded,
                DiagnosticCode::kErrorHttpServerError},
           Case{101, absl::StatusCode::kUnknown,
                DiagnosticCode::kErrorHttpUnexpectedStatus},
           Case{302, absl::StatusCode::kUnknown,
                DiagnosticCode::kErrorHttpUnexpectedStatus},
       }) {
    SCOPED_TRACE(test_case.code);
    RecordingDiagnosticLogger logger;
    absl::Status status = CheckHttpStatus(
        BufferedResponse{.code = test_case.code, .body = "why"}, logger);
    EXPECT_THAT(
        status,
        StatusIs(test_case.status_code,
                 AllOf(HasSubstr(absl::StrCat("code: ", test_case.code)),
                       HasSubstr("why"))));
    // No payload (ToString() would print it in brackets).
    EXPECT_THAT(status.ToString(), Not(HasSubstr("[")));
    EXPECT_THAT(logger.codes(), ElementsAre(test_case.diagnostic_code));
  }
}

TEST(CheckHttpStatusTest, ErrorBodyIsRedactedTruncatedAndEscaped) {
  RecordingDiagnosticLogger logger;
  absl::Status status = CheckHttpStatus(
      BufferedResponse{
          .code = 400,
          .body = absl::StrCat("see https://u:p@server/clients/token?sig=x "
                               "\x01",
                               std::string(kMaxErrorBodyBytes, 'y'), "!")},
      logger);
  EXPECT_THAT(
      status,
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("see https://server/clients/<redacted> "),
                     HasSubstr("\\x01"), Not(HasSubstr("token")),
                     Not(HasSubstr("sig=")), Not(HasSubstr("\x01")),
                     Not(HasSubstr("!")))));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorHttpClientError));
}

TEST(CheckHttpStatusTest, PreservesNonUriHttpTextWhileRedactingLaterUri) {
  RecordingDiagnosticLogger logger;
  absl::Status status =
      CheckHttpStatus({.code = 500,
                       .body = "http error in https check: "
                               "https://server/v1/clients/secret?key=1"},
                      logger);
  EXPECT_THAT(
      status,
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("http error in https check: "
                               "https://server/v1/clients/<redacted>"),
                     Not(HasSubstr("secret")), Not(HasSubstr("key=")))));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorHttpServerError));
}

class NullHttpClientFactory : public HttpClientFactory {
 public:
  std::unique_ptr<HttpClient> CreateHttpClient() const override {
    return nullptr;
  }
};

TEST(CreateHttpClientTest, ReturnsTheFactorysClient) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  RecordingDiagnosticLogger logger;
  std::unique_ptr<HttpClientFactory> factory =
      FakeHttpServer::CreateClientFactory(server);
  absl::StatusOr<std::unique_ptr<HttpClient>> client =
      CreateHttpClient(*factory, logger);
  ASSERT_THAT(client, IsOk());
  EXPECT_NE(*client, nullptr);
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(CreateHttpClientTest, NullClientIsLogged) {
  RecordingDiagnosticLogger logger;
  NullHttpClientFactory factory;
  EXPECT_THAT(CreateHttpClient(factory, logger),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorHttpClientUnavailable));
}

class FixedStatusHttpClient : public HttpClient {
 public:
  explicit FixedStatusHttpClient(std::vector<absl::Status> statuses)
      : statuses_(std::move(statuses)) {}
  std::vector<absl::Status> PerformRequests(std::vector<HttpRequest>,
                                            const CancellationToken&) override {
    return statuses_;
  }

 private:
  std::vector<absl::Status> statuses_;
};

class IgnoringSinkErrorsHttpClient : public HttpClient {
 public:
  explicit IgnoringSinkErrorsHttpClient(std::string body)
      : body_(std::move(body)) {}
  std::vector<absl::Status> PerformRequests(std::vector<HttpRequest> requests,
                                            const CancellationToken&) override {
    std::vector<absl::Status> statuses;
    for (HttpRequest& request : requests) {
      request.sink->OnResponseStarted(200, {}).IgnoreError();
      request.sink->OnResponseBody(body_).IgnoreError();
      statuses.push_back(absl::OkStatus());
    }
    return statuses;
  }

 private:
  const std::string body_;
};

class ScriptedHttpClient : public HttpClient {
 public:
  ScriptedHttpClient(int code, std::string body, absl::Status status,
                     CancellationToken* token_to_cancel = nullptr)
      : code_(code),
        body_(std::move(body)),
        status_(std::move(status)),
        token_to_cancel_(token_to_cancel) {}
  std::vector<absl::Status> PerformRequests(std::vector<HttpRequest> requests,
                                            const CancellationToken&) override {
    std::vector<absl::Status> statuses;
    for (HttpRequest& request : requests) {
      if (code_ != 0 && request.sink->OnResponseStarted(code_, {}).ok() &&
          !body_.empty()) {
        request.sink->OnResponseBody(body_).IgnoreError();
      }
      if (token_to_cancel_ != nullptr) {
        token_to_cancel_->Cancel();
      }
      statuses.push_back(status_);
    }
    return statuses;
  }

 private:
  const int code_;
  const std::string body_;
  const absl::Status status_;
  CancellationToken* const token_to_cancel_;
};

TEST(PerformHttpRequestTest, ReturnsTheResponse) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200, .body = "body"};
      });
  RecordingDiagnosticLogger logger;
  absl::StatusOr<BufferedResponse> response =
      PerformHttpRequest(*CreateClient(server), /*allow_localhost=*/false,
                         GetRequest(), CancellationToken::Never(), logger);
  ASSERT_THAT(response, IsOk());
  EXPECT_EQ(response->body, "body");
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(PerformHttpRequestTest, ForwardsTheRequestAndReturnsTheResponse) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{
            .code = 201, .body = "created", .headers = {{"X-Reply", "1"}}};
      });
  RecordingDiagnosticLogger logger;
  absl::StatusOr<BufferedResponse> response =
      PerformHttpRequest(*CreateClient(server), /*allow_localhost=*/false,
                         BufferedRequest{.uri = "https://server/resource",
                                         .method = HttpRequest::Method::kPost,
                                         .headers = {{"X-Request", "a"}},
                                         .body = "payload"},
                         CancellationToken::Never(), logger);
  ASSERT_THAT(response, IsOk());
  EXPECT_EQ(response->code, 201);
  EXPECT_THAT(response->headers,
              ElementsAre(Pair("X-Reply", "1"), Pair("Content-Length", "7")));
  EXPECT_EQ(response->body, "created");
  ASSERT_THAT(server->requests(), SizeIs(1));
  FakeHttpServer::Request request = server->requests()[0];
  EXPECT_EQ(request.uri, "https://server/resource");
  EXPECT_EQ(request.method, HttpRequest::Method::kPost);
  EXPECT_THAT(request.headers, ElementsAre(Pair("X-Request", "a")));
  EXPECT_TRUE(request.has_body);
  EXPECT_EQ(request.body_size, 7);
  EXPECT_EQ(request.body, "payload");
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(PerformHttpRequestTest, SendsNoBodyOrAnEmptyBody) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  RecordingDiagnosticLogger logger;
  BufferedRequest no_body = GetRequest();
  BufferedRequest empty_body = GetRequest();
  empty_body.method = HttpRequest::Method::kPut;
  empty_body.body = "";
  ASSERT_THAT(PerformHttpRequest(*CreateClient(server),
                                 /*allow_localhost=*/false, std::move(no_body),
                                 CancellationToken::Never(), logger),
              IsOk());
  ASSERT_THAT(PerformHttpRequest(
                  *CreateClient(server), /*allow_localhost=*/false,
                  std::move(empty_body), CancellationToken::Never(), logger),
              IsOk());
  ASSERT_THAT(server->requests(), SizeIs(2));
  EXPECT_FALSE(server->requests()[0].has_body);
  EXPECT_TRUE(server->requests()[1].has_body);
  EXPECT_EQ(server->requests()[1].body_size, 0);
}

TEST(PerformHttpRequestTest, ReturnsNon2xxResponses) {
  for (int code : {101, 302, 401, 409, 499, 500}) {
    SCOPED_TRACE(code);
    auto server = std::make_shared<FakeHttpServer>(
        [code](const FakeHttpServer::Request&)
            -> std::optional<FakeHttpServer::Response> {
          return FakeHttpServer::Response{
              .code = code, .body = "error", .headers = {{"x-h", "v"}}};
        });
    RecordingDiagnosticLogger logger;
    EXPECT_THAT(
        PerformHttpRequest(*CreateClient(server), /*allow_localhost=*/false,
                           GetRequest(), CancellationToken::Never(), logger),
        IsOkAndHolds(
            AllOf(Field(&BufferedResponse::code, code),
                  Field(&BufferedResponse::headers, Contains(Pair("x-h", "v"))),
                  Field(&BufferedResponse::body, "error"))));
    EXPECT_THAT(logger.codes(), IsEmpty());
  }
}

TEST(PerformHttpRequestTest, ErrorBodyIsCut) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{
            .code = 400, .body = std::string(kMaxErrorBodyBytes, 'x') + "!"};
      });
  RecordingDiagnosticLogger logger;
  absl::StatusOr<BufferedResponse> response =
      PerformHttpRequest(*CreateClient(server), /*allow_localhost=*/false,
                         GetRequest(), CancellationToken::Never(), logger);
  ASSERT_THAT(response, IsOk());
  EXPECT_EQ(response->body, std::string(kMaxErrorBodyBytes, 'x'));
  EXPECT_THAT(CheckHttpStatus(*response, logger),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr(std::string(kMaxErrorBodyBytes, 'x'))));
}

TEST(PerformHttpRequestTest, OversizedResponseIsLogged) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{
            .code = 200, .body = std::string(kMaxResponseBodyBytes + 1, 'x')};
      });
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PerformHttpRequest(*CreateClient(server), /*allow_localhost=*/false,
                         GetRequest(), CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorHttpResponseTooLarge));
}

TEST(PerformHttpRequestTest, OversizedResponseIsTooLargeWhateverTheStatus) {
  IgnoringSinkErrorsHttpClient client(
      std::string(kMaxResponseBodyBytes + 1, 'x'));
  RecordingDiagnosticLogger logger;
  absl::StatusOr<BufferedResponse> response =
      PerformHttpRequest(client, /*allow_localhost=*/false, GetRequest(),
                         CancellationToken::Never(), logger);
  EXPECT_THAT(response, StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorHttpResponseTooLarge));
}

TEST(PerformHttpRequestTest, OversizedResponseMessageIsRedacted) {
  ScriptedHttpClient client(
      200, std::string(kMaxResponseBodyBytes + 1, 'x'),
      absl::UnavailableError("reset by https://server/clients/secret_token"));
  RecordingDiagnosticLogger logger;
  absl::StatusOr<BufferedResponse> response =
      PerformHttpRequest(client, /*allow_localhost=*/false, GetRequest(),
                         CancellationToken::Never(), logger);
  EXPECT_THAT(response,
              StatusIs(absl::StatusCode::kResourceExhausted,
                       AllOf(HasSubstr("https://server/clients/<redacted>"),
                             Not(HasSubstr("secret_token")))));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorHttpResponseTooLarge));
}

TEST(PerformHttpRequestTest, RejectsFramingHeaders) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  for (const char* name : {"Content-Length", "transfer-encoding",
                           "CONTENT-ENCODING", "Accept-Encoding"}) {
    SCOPED_TRACE(name);
    BufferedRequest request = GetRequest();
    request.headers = {{"x-goog-api-key", "key"}, {name, "gzip"}};
    RecordingDiagnosticLogger logger;
    EXPECT_THAT(
        PerformHttpRequest(*CreateClient(server),
                           /*allow_localhost=*/false, std::move(request),
                           CancellationToken::Never(), logger),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr(name)));
    EXPECT_THAT(logger.codes(), IsEmpty());
  }
  EXPECT_THAT(server->requests(), IsEmpty());
}

TEST(PerformHttpRequestTest, RejectsNonHttpsUris) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PerformHttpRequest(*CreateClient(server), /*allow_localhost=*/false,
                         BufferedRequest{.uri = "http://server/resource"},
                         CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(server->requests(), IsEmpty());
  EXPECT_THAT(logger.codes(), ElementsAre(DiagnosticCode::kErrorInsecureUri));
}

TEST(PerformHttpRequestTest, RejectedUriIsRedactedAndEscaped) {
  FixedStatusHttpClient client({absl::OkStatus()});
  RecordingDiagnosticLogger logger;
  absl::StatusOr<BufferedResponse> response = PerformHttpRequest(
      client, /*allow_localhost=*/false,
      BufferedRequest{.uri = "http://user:pass@evil.com/x\r\n?sig=secret"},
      CancellationToken::Never(), logger);
  ASSERT_THAT(response, StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(response.status().message(),
              AllOf(HasSubstr("URI is not allowed: http://evil.com/x\\r\\n"),
                    Not(HasSubstr("pass")), Not(HasSubstr("secret")),
                    Not(HasSubstr("\r")), Not(HasSubstr("\n"))));
  EXPECT_THAT(logger.codes(), ElementsAre(DiagnosticCode::kErrorInsecureUri));
}

TEST(PerformHttpRequestTest, LookalikeLocalhostIsRejected) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  for (const char* uri :
       {"http://localhost.evil.com/", "http://localhost@evil.com/"}) {
    RecordingDiagnosticLogger logger;
    EXPECT_THAT(
        PerformHttpRequest(
            *CreateClient(server), /*allow_localhost=*/true,
            BufferedRequest{.uri = uri, .method = HttpRequest::Method::kGet},
            CancellationToken::Never(), logger),
        StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(logger.codes(), ElementsAre(DiagnosticCode::kErrorInsecureUri));
  }
  EXPECT_THAT(server->requests(), IsEmpty());
}

TEST(PerformHttpRequestTest, LocalhostOnlyIfAllowed) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(PerformHttpRequest(
                  *CreateClient(server), /*allow_localhost=*/false,
                  BufferedRequest{.uri = "http://localhost:8080/resource"},
                  CancellationToken::Never(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(), ElementsAre(DiagnosticCode::kErrorInsecureUri));
  EXPECT_THAT(server->requests(), IsEmpty());

  EXPECT_THAT(PerformHttpRequest(
                  *CreateClient(server), /*allow_localhost=*/true,
                  BufferedRequest{.uri = "http://localhost:8080/resource"},
                  CancellationToken::Never(), logger),
              IsOk());
  EXPECT_THAT(server->requests(), SizeIs(1));
}

TEST(PerformHttpRequestTest, CanceledTokenDoesNotStartTheRequest) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  CancellationToken token;
  token.Cancel();
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PerformHttpRequest(*CreateClient(server), /*allow_localhost=*/false,
                         GetRequest(), token, logger),
      StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(server->requests(), IsEmpty());
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(PerformHttpRequestTest, CancelInterruptsTheRequest) {
  absl::Notification request_started;
  auto server = std::make_shared<FakeHttpServer>(
      [&](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        request_started.Notify();
        return std::nullopt;
      });
  CancellationToken token;
  std::thread cancel_thread([&] {
    request_started.WaitForNotification();
    token.Cancel();
  });
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PerformHttpRequest(*CreateClient(server), /*allow_localhost=*/false,
                         GetRequest(), token, logger),
      StatusIs(absl::StatusCode::kCancelled));
  cancel_thread.join();
  EXPECT_EQ(server->cancellations(), 1);
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(PerformHttpRequestTest, CancelAfterTheRequestHasNoEffect) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 404};
      });
  CancellationToken token;
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PerformHttpRequest(*CreateClient(server), /*allow_localhost=*/false,
                         GetRequest(), token, logger),
      IsOkAndHolds(Field(&BufferedResponse::code, 404)));
  token.Cancel();
  EXPECT_EQ(server->cancellations(), 0);
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(PerformHttpRequestTest, ResponseCompletedBeforeACancellationIsKept) {
  CancellationToken token;
  ScriptedHttpClient client(200, "body", absl::OkStatus(), &token);
  RecordingDiagnosticLogger logger;
  absl::StatusOr<BufferedResponse> response = PerformHttpRequest(
      client, /*allow_localhost=*/false, GetRequest(), token, logger);
  ASSERT_THAT(response, IsOk());
  EXPECT_EQ(response->body, "body");
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(PerformHttpRequestTest, ErrorAfterACancellationIsCanceledAndRedacted) {
  CancellationToken token;
  ScriptedHttpClient client(
      0, "",
      absl::UnavailableError("reset by https://server/clients/secret_token"),
      &token);
  RecordingDiagnosticLogger logger;
  absl::StatusOr<BufferedResponse> response = PerformHttpRequest(
      client, /*allow_localhost=*/false, GetRequest(), token, logger);
  EXPECT_THAT(response,
              StatusIs(absl::StatusCode::kCancelled,
                       AllOf(HasSubstr("https://server/clients/<redacted>"),
                             Not(HasSubstr("secret_token")))));
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(PerformHttpRequestTest, TransportErrorIsANetworkError) {
  FixedStatusHttpClient client({absl::UnavailableError("connection reset")});
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PerformHttpRequest(client, /*allow_localhost=*/false, GetRequest(),
                         CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_THAT(logger.codes(), ElementsAre(DiagnosticCode::kErrorHttpTransport));
}

TEST(PerformHttpRequestTest, TransportAbortedIsNotAnHttpConflict) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{
            .transport_error = absl::AbortedError("connection aborted")};
      });
  RecordingDiagnosticLogger logger;
  absl::StatusOr<BufferedResponse> response =
      PerformHttpRequest(*CreateClient(server), /*allow_localhost=*/false,
                         GetRequest(), CancellationToken::Never(), logger);
  EXPECT_THAT(response, StatusIs(absl::StatusCode::kUnavailable,
                                 AllOf(HasSubstr("ABORTED"),
                                       HasSubstr("connection aborted"))));
  EXPECT_THAT(logger.codes(), ElementsAre(DiagnosticCode::kErrorHttpTransport));
}

TEST(PerformHttpRequestTest, TransportErrorMessagesAreRedacted) {
  FixedStatusHttpClient client({absl::UnavailableError(
      "failed to reach https://user:password@server/v1/aggregations/agg/"
      "clients/secret_token:upload?signature=abc, then "
      "\"HTTP://storage/upload/v1/media/resource_name\" (no route)")});
  RecordingDiagnosticLogger logger;
  absl::StatusOr<BufferedResponse> response =
      PerformHttpRequest(client, /*allow_localhost=*/false, GetRequest(),
                         CancellationToken::Never(), logger);
  ASSERT_THAT(response, StatusIs(absl::StatusCode::kUnavailable));
  for (const char* secret :
       {"password", "secret_token", "signature", "resource_name"}) {
    EXPECT_THAT(response.status().message(), Not(HasSubstr(secret)));
  }
  EXPECT_THAT(response.status().message(),
              AllOf(HasSubstr("https://server/v1/aggregations/agg/clients/"
                              "<redacted>:upload"),
                    HasSubstr("\"HTTP://storage/upload/v1/media/<redacted>\""),
                    HasSubstr("(no route)")));
}

TEST(PerformHttpRequestTest, SeparatedUrisInMessagesAreAllRedacted) {
  FixedStatusHttpClient client({absl::UnavailableError(
      "tried https://a/clients/token1?s=1,https://b/clients/token2; then "
      "(https://c/x?sig=secret3) and [https://d/clients/token4]")});
  RecordingDiagnosticLogger logger;
  absl::StatusOr<BufferedResponse> response =
      PerformHttpRequest(client, /*allow_localhost=*/false, GetRequest(),
                         CancellationToken::Never(), logger);
  ASSERT_THAT(response, StatusIs(absl::StatusCode::kUnavailable));
  for (const char* secret : {"token1", "token2", "secret3", "token4", "s=1"}) {
    EXPECT_THAT(response.status().message(), Not(HasSubstr(secret)));
  }
  EXPECT_THAT(response.status().message(),
              HasSubstr("https://a/clients/<redacted>,https://b/clients/"
                        "<redacted>; then (https://c/x) and "
                        "[https://d/clients/<redacted>]"));
}

TEST(PerformHttpRequestTest, WrongNumberOfStatusesIsLogged) {
  FixedStatusHttpClient client({});
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(
      PerformHttpRequest(client, /*allow_localhost=*/false, GetRequest(),
                         CancellationToken::Never(), logger),
      StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorHttpClientMisbehaved));
}

TEST(PerformHttpRequestTest, SuccessWithoutResponseIsMisbehavior) {
  FixedStatusHttpClient client({absl::OkStatus()});
  RecordingDiagnosticLogger logger;
  absl::StatusOr<BufferedResponse> response =
      PerformHttpRequest(client, /*allow_localhost=*/false, GetRequest(),
                         CancellationToken::Never(), logger);
  EXPECT_THAT(response, StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorHttpClientMisbehaved));
}

TEST(PerformHttpRequestTest, InvalidStatusCodeIsMisbehavior) {
  for (int code : {-1, 50, 600}) {
    SCOPED_TRACE(code);
    ScriptedHttpClient client(code, "", absl::OkStatus());
    RecordingDiagnosticLogger logger;
    absl::StatusOr<BufferedResponse> response =
        PerformHttpRequest(client, /*allow_localhost=*/false, GetRequest(),
                           CancellationToken::Never(), logger);
    EXPECT_THAT(response, StatusIs(absl::StatusCode::kInternal,
                                   HasSubstr("invalid HTTP status code")));
    EXPECT_THAT(logger.codes(),
                ElementsAre(DiagnosticCode::kErrorHttpClientMisbehaved));
  }
}

TEST(PathValidationTest, ValidatesSinglePathSegments) {
  EXPECT_TRUE(IsValidPathSegment("segment"));
  EXPECT_TRUE(IsValidPathSegment("..."));
  EXPECT_TRUE(IsValidPathSegment(".hidden"));
  EXPECT_FALSE(IsValidPathSegment(""));
  EXPECT_FALSE(IsValidPathSegment("."));
  EXPECT_FALSE(IsValidPathSegment(".."));
}

TEST(PathValidationTest, ValidatesMultiSegmentPaths) {
  EXPECT_TRUE(IsValidMultiSegmentPath("resource"));
  EXPECT_TRUE(IsValidMultiSegmentPath("a/b/c"));
  EXPECT_FALSE(IsValidMultiSegmentPath(""));
  EXPECT_FALSE(IsValidMultiSegmentPath("/leading"));
  EXPECT_FALSE(IsValidMultiSegmentPath("trailing/"));
  EXPECT_FALSE(IsValidMultiSegmentPath("a//b"));
  EXPECT_FALSE(IsValidMultiSegmentPath("a/./b"));
  EXPECT_FALSE(IsValidMultiSegmentPath("../../v1/other"));
}

}  // namespace
}  // namespace fcp::client::confidentialcompute::internal
