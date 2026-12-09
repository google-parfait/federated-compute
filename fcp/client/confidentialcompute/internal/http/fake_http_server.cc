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
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/http/http_client.h"
#include "fcp/client/confidentialcompute/http/http_client_factory.h"
#include "fcp/client/confidentialcompute/http/http_helpers.h"

namespace fcp::client::confidentialcompute::internal {
namespace {

class FakeHttpClientFactory : public HttpClientFactory {
 public:
  explicit FakeHttpClientFactory(std::shared_ptr<FakeHttpServer> server)
      : server_(std::move(server)) {}

  std::unique_ptr<HttpClient> CreateHttpClient() const override {
    return FakeHttpServer::CreateClient(server_);
  }

 private:
  const std::shared_ptr<FakeHttpServer> server_;
};

}  // namespace

class FakeHttpServer::Client : public HttpClient {
 public:
  explicit Client(std::shared_ptr<FakeHttpServer> server)
      : server_(std::move(server)) {}

  std::vector<absl::Status> PerformRequests(
      std::vector<HttpRequest> requests,
      const CancellationToken& token) override {
    std::vector<absl::Status> statuses;
    statuses.reserve(requests.size());
    for (HttpRequest& request : requests) {
      statuses.push_back(Perform(request, token));
    }
    return statuses;
  }

 private:
  absl::Status Perform(HttpRequest& request, const CancellationToken& token) {
    // Requests breaking the caller's side of the HttpClient contract fail the
    // test. The URI isn't printed: it may carry credentials.
    if (!IsAllowedUri(request.uri, /*allow_localhost=*/true)) {
      ADD_FAILURE() << "The HttpClient got a URI that IsAllowedUri() rejects ("
                    << request.uri.size() << " characters)";
      return absl::InvalidArgumentError("The URI isn't allowed");
    }
    if (request.sink == nullptr) {
      ADD_FAILURE() << "The HttpRequest has no sink";
      return absl::InvalidArgumentError("The HttpRequest has no sink");
    }
    for (const Header& header : request.headers) {
      if (IsFramingHeader(header.first)) {
        ADD_FAILURE() << "The caller set the framing header " << header.first;
        return absl::InvalidArgumentError(
            absl::StrCat("The caller set the framing header ", header.first));
      }
    }
    if (token.IsCanceled()) {
      return absl::CancelledError("Canceled before the request started");
    }
    FakeHttpServer::Request received;
    received.uri = request.uri;
    received.method = request.method;
    received.headers = request.headers;
    if (request.body != nullptr) {
      received.has_body = true;
      received.body_size = request.body->size();
      char buffer[4096];
      while (true) {
        absl::StatusOr<int64_t> read =
            request.body->Read(buffer, sizeof(buffer));
        if (absl::IsOutOfRange(read.status())) {
          break;
        }
        if (!read.ok()) {
          return read.status();
        }
        if (*read <= 0 || *read > static_cast<int64_t>(sizeof(buffer))) {
          ADD_FAILURE() << "HttpRequestBody::Read() returned " << *read
                        << " for " << sizeof(buffer) << " requested bytes";
          return absl::InternalError(
              "HttpRequestBody::Read() returned an invalid byte count");
        }
        received.body.append(buffer, *read);
      }
      // Compared as int64_t, so that a negative size() is a mismatch too.
      if (received.body_size.has_value() &&
          *received.body_size != static_cast<int64_t>(received.body.size())) {
        std::string message = absl::StrCat(
            "HttpRequestBody::size() returned ", *received.body_size,
            ", but the body had ", received.body.size(), " bytes");
        ADD_FAILURE() << message;
        return absl::InternalError(message);
      }
    }
    std::optional<FakeHttpServer::Response> response =
        server_->Handle(std::move(received));
    if (!response.has_value()) {
      if (!token.WaitForCancellation(server_->blocked_request_timeout_)) {
        ADD_FAILURE() << "A blocked request wasn't canceled within "
                      << server_->blocked_request_timeout_;
        return absl::DeadlineExceededError(absl::StrCat(
            "A blocked request wasn't canceled within ",
            absl::FormatDuration(server_->blocked_request_timeout_)));
      }
      server_->RecordCancellation();
      return absl::CancelledError("Canceled");
    }
    if (!response->transport_error.ok()) {
      return response->transport_error;
    }
    HeaderList headers = response->headers;
    if (!FindHeader(headers, "Content-Length").has_value()) {
      headers.push_back(
          {"Content-Length", absl::StrCat(response->body.size())});
    }
    if (absl::Status status =
            request.sink->OnResponseStarted(response->code, headers);
        !status.ok()) {
      return status;
    }
    if (!response->body.empty()) {
      return request.sink->OnResponseBody(response->body);
    }
    return absl::OkStatus();
  }

  const std::shared_ptr<FakeHttpServer> server_;
};

FakeHttpServer::FakeHttpServer(Handler handler,
                               absl::Duration blocked_request_timeout)
    : handler_(std::move(handler)),
      blocked_request_timeout_(blocked_request_timeout) {}

std::unique_ptr<HttpClient> FakeHttpServer::CreateClient(
    std::shared_ptr<FakeHttpServer> server) {
  return std::make_unique<Client>(std::move(server));
}

std::unique_ptr<HttpClientFactory> FakeHttpServer::CreateClientFactory(
    std::shared_ptr<FakeHttpServer> server) {
  return std::make_unique<FakeHttpClientFactory>(std::move(server));
}

std::vector<FakeHttpServer::Request> FakeHttpServer::requests() const {
  absl::MutexLock lock(mutex_);
  return requests_;
}

int FakeHttpServer::cancellations() const {
  absl::MutexLock lock(mutex_);
  return cancellations_;
}

std::optional<FakeHttpServer::Response> FakeHttpServer::Handle(
    Request request) {
  {
    absl::MutexLock lock(mutex_);
    requests_.push_back(request);
  }
  return handler_(request);
}

void FakeHttpServer::RecordCancellation() {
  absl::MutexLock lock(mutex_);
  ++cancellations_;
}

}  // namespace fcp::client::confidentialcompute::internal
