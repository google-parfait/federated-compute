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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_INTERNAL_HTTP_FAKE_HTTP_SERVER_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_INTERNAL_HTTP_FAKE_HTTP_SERVER_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "fcp/client/confidentialcompute/http/http_client.h"
#include "fcp/client/confidentialcompute/http/http_client_factory.h"

namespace fcp::client::confidentialcompute::internal {

// A fake HTTP server for tests. Its clients (from CreateClient() or
// CreateClientFactory()) implement the HttpClient contract, including
// cancellation by the token, and perform the requests one after the other.
// Every request is answered by the handler, which may also block it until the
// token is canceled. A request breaking the caller's side of the HttpClient
// contract fails the test and gets an error without reaching the handler:
// INVALID_ARGUMENT for a URI that IsAllowedUri() rejects (localhost is
// allowed), a missing sink or a framing header (such as Content-Length), and
// INTERNAL for a body breaking the HttpRequestBody contract (e.g. a wrong
// size()). Thread-safe.
class FakeHttpServer {
 public:
  struct Request {
    std::string uri;
    HttpRequest::Method method = HttpRequest::Method::kGet;
    HeaderList headers;
    // Whether the request had a body, its declared size, and its contents.
    bool has_body = false;
    std::optional<int64_t> body_size;
    std::string body;
  };
  struct Response {
    int code = 200;
    std::string body;
    // Content-Length is appended automatically if not already present.
    HeaderList headers;
    // If not OK, no response is delivered: the request fails with this status,
    // as an HttpClient reports a transport error (with any code, e.g. ABORTED
    // for a connection abort).
    absl::Status transport_error;
  };
  // Returns the response to `request`, or nullopt to block the request until
  // the token is canceled; it then fails with CANCELLED. If the token isn't
  // canceled within `blocked_request_timeout`, the request fails the test and
  // returns DEADLINE_EXCEEDED. Called on the thread performing the request,
  // without any lock held, so it may block. Must be thread-safe if requests
  // are performed from several threads.
  using Handler = absl::AnyInvocable<std::optional<Response>(const Request&)>;

  explicit FakeHttpServer(
      Handler handler,
      absl::Duration blocked_request_timeout = absl::Seconds(10));

  // Returns a client sending its requests to `server`.
  static std::unique_ptr<HttpClient> CreateClient(
      std::shared_ptr<FakeHttpServer> server);
  // Returns a factory of such clients.
  static std::unique_ptr<HttpClientFactory> CreateClientFactory(
      std::shared_ptr<FakeHttpServer> server);

  // The requests that reached the handler so far, in order.
  std::vector<Request> requests() const;
  // How many blocked requests were ended by a cancellation.
  int cancellations() const;

 private:
  class Client;

  // Records `request` and returns the handler's answer.
  std::optional<Response> Handle(Request request);
  // Counts a blocked request ended by a cancellation.
  void RecordCancellation();

  Handler handler_;
  const absl::Duration blocked_request_timeout_;
  mutable absl::Mutex mutex_;
  std::vector<Request> requests_ ABSL_GUARDED_BY(mutex_);
  int cancellations_ ABSL_GUARDED_BY(mutex_) = 0;
};

}  // namespace fcp::client::confidentialcompute::internal

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_INTERNAL_HTTP_FAKE_HTTP_SERVER_H_
