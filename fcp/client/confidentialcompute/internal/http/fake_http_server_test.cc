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
#include "fcp/client/confidentialcompute/internal/http/fake_http_server.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest-spi.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/http/http_client.h"
#include "fcp/client/confidentialcompute/http/http_client_factory.h"
#include "fcp/client/confidentialcompute/http/http_helpers.h"

namespace fcp::client::confidentialcompute::internal {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Pair;
using ::testing::SizeIs;

// Performs `request` with `client` and returns its status.
absl::Status PerformOne(HttpClient& client, HttpRequest request,
                        const CancellationToken& token) {
  std::vector<HttpRequest> requests;
  requests.push_back(std::move(request));
  std::vector<absl::Status> statuses =
      client.PerformRequests(std::move(requests), token);
  return statuses.size() == 1 ? statuses[0]
                              : absl::InternalError("Not exactly one status");
}

TEST(FakeHttpServerTest, RecordsTheRequestAndDeliversTheResponse) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 201,
                                        .body = "reply to " + request.body,
                                        .headers = {{"X-Reply", "1"}}};
      });
  BoundedResponseSink sink;
  HttpRequest request{.uri = "https://server/path",
                      .method = HttpRequest::Method::kPost,
                      .headers = {{"X-Request", "2"}},
                      .body = std::make_unique<StringRequestBody>("hello"),
                      .sink = &sink};
  ASSERT_THAT(PerformOne(*FakeHttpServer::CreateClient(server),
                         std::move(request), CancellationToken::Never()),
              IsOk());
  ASSERT_THAT(server->requests(), SizeIs(1));
  FakeHttpServer::Request received = server->requests()[0];
  EXPECT_EQ(received.uri, "https://server/path");
  EXPECT_EQ(received.method, HttpRequest::Method::kPost);
  EXPECT_THAT(received.headers, ElementsAre(Pair("X-Request", "2")));
  EXPECT_TRUE(received.has_body);
  EXPECT_EQ(received.body_size, 5);
  EXPECT_EQ(received.body, "hello");
  EXPECT_EQ(sink.code(), 201);
  EXPECT_THAT(sink.headers(),
              ElementsAre(Pair("X-Reply", "1"), Pair("Content-Length", "14")));
  EXPECT_EQ(sink.body(), "reply to hello");
}

TEST(FakeHttpServerTest, PreservesExplicitContentLengthHeader) {
  for (const char* header_name : {"Content-Length", "content-length"}) {
    SCOPED_TRACE(header_name);
    auto server = std::make_shared<FakeHttpServer>(
        [header_name](const FakeHttpServer::Request&)
            -> std::optional<FakeHttpServer::Response> {
          return FakeHttpServer::Response{
              .code = 200,
              .body = "hello",
              .headers = {{header_name, "99"}, {"X-Reply", "1"}}};
        });
    BoundedResponseSink sink;
    ASSERT_THAT(
        PerformOne(*FakeHttpServer::CreateClient(server),
                   HttpRequest{.uri = "https://server/path", .sink = &sink},
                   CancellationToken::Never()),
        IsOk());
    EXPECT_THAT(sink.headers(),
                ElementsAre(Pair(header_name, "99"), Pair("X-Reply", "1")));
  }
}

TEST(FakeHttpServerTest, ClientsFromTheFactoryUseTheServer) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  std::unique_ptr<HttpClientFactory> factory =
      FakeHttpServer::CreateClientFactory(server);
  BoundedResponseSink sink;
  EXPECT_THAT(PerformOne(*factory->CreateHttpClient(),
                         HttpRequest{.uri = "https://server/a", .sink = &sink},
                         CancellationToken::Never()),
              IsOk());
  ASSERT_THAT(server->requests(), SizeIs(1));
  EXPECT_FALSE(server->requests()[0].has_body);
  EXPECT_EQ(server->requests()[0].body_size, std::nullopt);
  EXPECT_EQ(sink.code(), 200);
}

TEST(FakeHttpServerTest, TransportErrorDeliversNoResponse) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{
            .transport_error = absl::AbortedError("connection reset")};
      });
  BoundedResponseSink sink;
  EXPECT_THAT(PerformOne(*FakeHttpServer::CreateClient(server),
                         HttpRequest{.uri = "https://server/a", .sink = &sink},
                         CancellationToken::Never()),
              StatusIs(absl::StatusCode::kAborted));
  EXPECT_EQ(sink.code(), 0);
}

TEST(FakeHttpServerTest, CanceledTokenStartsNothing) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  CancellationToken token;
  token.Cancel();
  BoundedResponseSink sink;
  EXPECT_THAT(
      PerformOne(*FakeHttpServer::CreateClient(server),
                 HttpRequest{.uri = "https://server/a", .sink = &sink}, token),
      StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(server->requests(), IsEmpty());
}

TEST(FakeHttpServerTest, CancellationEndsABlockedRequest) {
  absl::Notification blocked;
  auto server = std::make_shared<FakeHttpServer>(
      [&blocked](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        blocked.Notify();
        return std::nullopt;
      });
  CancellationToken token;
  std::thread cancel_thread([&blocked, &token] {
    blocked.WaitForNotification();
    token.Cancel();
  });
  BoundedResponseSink sink;
  EXPECT_THAT(
      PerformOne(*FakeHttpServer::CreateClient(server),
                 HttpRequest{.uri = "https://server/a", .sink = &sink}, token),
      StatusIs(absl::StatusCode::kCancelled));
  cancel_thread.join();
  EXPECT_THAT(server->requests(), SizeIs(1));
  EXPECT_EQ(server->cancellations(), 1);
  EXPECT_EQ(sink.code(), 0);
}

TEST(FakeHttpServerTest, BlockedRequestTimesOutIfNotCanceled) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> { return std::nullopt; },
      /*blocked_request_timeout=*/absl::Milliseconds(10));
  BoundedResponseSink sink;
  absl::Status status;
  EXPECT_NONFATAL_FAILURE(
      status = PerformOne(*FakeHttpServer::CreateClient(server),
                          HttpRequest{.uri = "https://server/a", .sink = &sink},
                          CancellationToken::Never()),
      "wasn't canceled within");
  EXPECT_THAT(status, StatusIs(absl::StatusCode::kDeadlineExceeded));
  EXPECT_THAT(server->requests(), SizeIs(1));
  EXPECT_EQ(server->cancellations(), 0);
}

TEST(FakeHttpServerTest, RejectsFramingHeadersAndMissingSinks) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  std::unique_ptr<HttpClient> client = FakeHttpServer::CreateClient(server);
  BoundedResponseSink sink;
  absl::Status status;
  EXPECT_NONFATAL_FAILURE(
      status = PerformOne(*client,
                          HttpRequest{.uri = "https://server/a",
                                      .headers = {{"Content-Length", "0"}},
                                      .sink = &sink},
                          CancellationToken::Never()),
      "framing header Content-Length");
  EXPECT_THAT(status, StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_NONFATAL_FAILURE(
      status = PerformOne(*client, HttpRequest{.uri = "https://server/b"},
                          CancellationToken::Never()),
      "no sink");
  EXPECT_THAT(status, StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(server->requests(), IsEmpty());
}

// A body whose Read() returns 0 instead of data or OUT_OF_RANGE.
class EmptyReadBody : public HttpRequestBody {
 public:
  std::optional<int64_t> size() const override { return std::nullopt; }
  absl::StatusOr<int64_t> Read(char*, int64_t) override { return 0; }
  absl::Status Rewind() override { return absl::OkStatus(); }
};

TEST(FakeHttpServerTest, RejectsAnInvalidReadCount) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  BoundedResponseSink sink;
  absl::Status status;
  EXPECT_NONFATAL_FAILURE(
      status = PerformOne(*FakeHttpServer::CreateClient(server),
                          HttpRequest{.uri = "https://server/a",
                                      .method = HttpRequest::Method::kPost,
                                      .body = std::make_unique<EmptyReadBody>(),
                                      .sink = &sink},
                          CancellationToken::Never()),
      "HttpRequestBody::Read() returned 0");
  EXPECT_THAT(status, StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(server->requests(), IsEmpty());
}

// A body that reads `data` in one chunk; its size() is `declared_size`.
class FixedBody : public HttpRequestBody {
 public:
  FixedBody(std::string data, std::optional<int64_t> declared_size)
      : data_(std::move(data)), declared_size_(declared_size) {}
  std::optional<int64_t> size() const override { return declared_size_; }
  absl::StatusOr<int64_t> Read(char* buffer, int64_t max_bytes) override {
    if (read_ || data_.empty()) {
      return absl::OutOfRangeError("End of body");
    }
    read_ = true;
    data_.copy(buffer, data_.size());
    return static_cast<int64_t>(data_.size());
  }
  absl::Status Rewind() override {
    read_ = false;
    return absl::OkStatus();
  }

 private:
  const std::string data_;
  const std::optional<int64_t> declared_size_;
  bool read_ = false;
};

TEST(FakeHttpServerTest, RejectsAWrongDeclaredSize) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  for (int64_t declared_size : {-1, 2, 4}) {
    SCOPED_TRACE(declared_size);
    BoundedResponseSink sink;
    absl::Status status;
    EXPECT_NONFATAL_FAILURE(
        status = PerformOne(*FakeHttpServer::CreateClient(server),
                            HttpRequest{.uri = "https://server/a",
                                        .method = HttpRequest::Method::kPost,
                                        .body = std::make_unique<FixedBody>(
                                            "abc", declared_size),
                                        .sink = &sink},
                            CancellationToken::Never()),
        "HttpRequestBody::size() returned");
    EXPECT_THAT(status, StatusIs(absl::StatusCode::kInternal));
  }
  EXPECT_THAT(server->requests(), IsEmpty());
}

TEST(FakeHttpServerTest, RecordsABodyOfUnknownSize) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  BoundedResponseSink sink;
  ASSERT_THAT(PerformOne(*FakeHttpServer::CreateClient(server),
                         HttpRequest{.uri = "https://server/a",
                                     .method = HttpRequest::Method::kPut,
                                     .body = std::make_unique<FixedBody>(
                                         "abc", std::nullopt),
                                     .sink = &sink},
                         CancellationToken::Never()),
              IsOk());
  ASSERT_THAT(server->requests(), SizeIs(1));
  FakeHttpServer::Request received = server->requests()[0];
  EXPECT_TRUE(received.has_body);
  EXPECT_EQ(received.body_size, std::nullopt);
  EXPECT_EQ(received.body, "abc");
}

// A body whose Read() fails.
class FailingBody : public HttpRequestBody {
 public:
  std::optional<int64_t> size() const override { return 3; }
  absl::StatusOr<int64_t> Read(char*, int64_t) override {
    return absl::DataLossError("disk error");
  }
  absl::Status Rewind() override { return absl::OkStatus(); }
};

TEST(FakeHttpServerTest, BodyReadErrorIsTheStatus) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  BoundedResponseSink sink;
  EXPECT_THAT(PerformOne(*FakeHttpServer::CreateClient(server),
                         HttpRequest{.uri = "https://server/a",
                                     .method = HttpRequest::Method::kPost,
                                     .body = std::make_unique<FailingBody>(),
                                     .sink = &sink},
                         CancellationToken::Never()),
              StatusIs(absl::StatusCode::kDataLoss));
  EXPECT_THAT(server->requests(), IsEmpty());
  EXPECT_EQ(sink.code(), 0);
}

// A sink that rejects the response start and counts the body calls.
class RejectingSink : public HttpResponseSink {
 public:
  absl::Status OnResponseStarted(int code, const HeaderList&) override {
    return absl::ResourceExhaustedError("rejected");
  }
  absl::Status OnResponseBody(absl::string_view) override {
    ++body_calls_;
    return absl::OkStatus();
  }
  int body_calls() const { return body_calls_; }

 private:
  int body_calls_ = 0;
};

TEST(FakeHttpServerTest, SinkErrorIsTheStatus) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 200, .body = "abc"};
      });
  RejectingSink sink;
  EXPECT_THAT(PerformOne(*FakeHttpServer::CreateClient(server),
                         HttpRequest{.uri = "https://server/a", .sink = &sink},
                         CancellationToken::Never()),
              StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_EQ(sink.body_calls(), 0);
}

TEST(FakeHttpServerTest, CancellationMidBatchStartsNoMoreRequests) {
  absl::Notification blocked;
  auto server = std::make_shared<FakeHttpServer>(
      [&blocked](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        blocked.Notify();
        return std::nullopt;
      });
  CancellationToken token;
  std::thread cancel_thread([&blocked, &token] {
    blocked.WaitForNotification();
    token.Cancel();
  });
  BoundedResponseSink first_sink;
  BoundedResponseSink second_sink;
  std::vector<HttpRequest> requests(2);
  requests[0].uri = "https://server/a";
  requests[0].sink = &first_sink;
  requests[1].uri = "https://server/b";
  requests[1].sink = &second_sink;
  EXPECT_THAT(FakeHttpServer::CreateClient(server)->PerformRequests(
                  std::move(requests), token),
              ElementsAre(StatusIs(absl::StatusCode::kCancelled),
                          StatusIs(absl::StatusCode::kCancelled)));
  cancel_thread.join();
  ASSERT_THAT(server->requests(), SizeIs(1));
  EXPECT_EQ(server->requests()[0].uri, "https://server/a");
  EXPECT_EQ(server->cancellations(), 1);
}

TEST(FakeHttpServerTest, DisallowedUriFailsTheTest) {
  auto server = std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{};
      });
  std::unique_ptr<HttpClient> client = FakeHttpServer::CreateClient(server);
  BoundedResponseSink sink;
  absl::Status status;
  EXPECT_NONFATAL_FAILURE(
      status = PerformOne(*client,
                          HttpRequest{.uri = "http://server/x", .sink = &sink},
                          CancellationToken::Never()),
      "IsAllowedUri() rejects");
  EXPECT_THAT(status, StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(server->requests(), IsEmpty());

  // Localhost is allowed.
  EXPECT_THAT(
      PerformOne(*client,
                 HttpRequest{.uri = "http://localhost:8080/x", .sink = &sink},
                 CancellationToken::Never()),
      IsOk());
  EXPECT_THAT(server->requests(), SizeIs(1));
}

}  // namespace
}  // namespace fcp::client::confidentialcompute::internal
