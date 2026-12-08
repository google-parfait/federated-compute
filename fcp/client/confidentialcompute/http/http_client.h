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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_HTTP_HTTP_CLIENT_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_HTTP_HTTP_CLIENT_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"

namespace fcp::client::confidentialcompute {

using Header = std::pair<std::string, std::string>;
using HeaderList = std::vector<Header>;

// A request body, pulled by the HttpClient. The calls on one body are made
// one at a time, each happening before the next, but possibly from different
// threads.
class HttpRequestBody {
 public:
  virtual ~HttpRequestBody() = default;

  // The size in bytes if known: the HttpClient then sends it as
  // Content-Length (also when it's 0). If unknown (nullopt), the body is
  // streamed, e.g. with chunked transfer encoding.
  virtual std::optional<int64_t> size() const = 0;

  // Reads up to `max_bytes` (> 0) bytes into `buffer` and returns how many
  // were read (> 0). At the end of the body, returns OUT_OF_RANGE without
  // writing to `buffer`. Any other error fails the request with that error.
  // Should return quickly (it may block briefly, e.g. on a local read).
  virtual absl::StatusOr<int64_t> Read(char* buffer, int64_t max_bytes) = 0;

  // Restarts the body from the beginning. Returns UNIMPLEMENTED if that isn't
  // possible.
  virtual absl::Status Rewind() = 0;
};

// Receives a response, pushed by the HttpClient. The calls for one request are
// made in order, each happening before the next, but the calls for different
// requests may be concurrent. Returning an error cancels that request: no
// further calls are made for it, and the error becomes its status.
class HttpResponseSink {
 public:
  virtual ~HttpResponseSink() = default;

  // The status code and headers of the final response (after redirects).
  virtual absl::Status OnResponseStarted(int code,
                                         const HeaderList& headers) = 0;

  // The next chunk of the decoded response body.
  virtual absl::Status OnResponseBody(absl::string_view decoded_chunk) = 0;
};

struct HttpRequest {
  enum class Method { kGet, kPost, kPut, kDelete };

  // An https:// URI, or http://localhost with an optional port for clients
  // configured to allow it (local test servers).
  std::string uri;
  Method method = Method::kGet;
  // Sent verbatim. Must not contain the framing headers the implementation
  // owns: Content-Length, Transfer-Encoding, Content-Encoding and
  // Accept-Encoding.
  HeaderList headers;
  // Null means no body.
  std::unique_ptr<HttpRequestBody> body;
  // Not owned; must outlive PerformRequests().
  HttpResponseSink* sink = nullptr;
};

// Performs the HTTP requests of the confidential compute client. Implemented
// by the client (the platform). Blocking and thread-safe.
//
// Contract for implementations:
// - Send the request headers verbatim, and the body without compressing it.
//   The framing headers are the implementation's: it sets Content-Length for
//   every body of known size (including 0) and chooses the transfer encoding
//   otherwise.
// - It may negotiate compressed responses, but sinks always receive decoded
//   bodies. If it decodes a response, it removes Content-Length and
//   Content-Encoding from the headers passed to the sink, so that any size the
//   sink sees is a decoded size.
// - Don't cache, don't retry, and don't handle cookies (neither send nor store
//   them; pass Set-Cookie headers through as is).
// - Follow redirects, but only to https:// targets, never downgrading to
//   http (also not to http://localhost), and without forwarding the request's
//   headers to another origin. For a 307 or 308, resend the body using
//   HttpRequestBody::Rewind() (if that fails, so does the request); for a
//   301, 302 or 303, follow the platform's rules for changing the method
//   (dropping the body if the request becomes a GET).
// - Timeouts are implementation-defined.
// - TLS and certificate validation are the implementation's job. Don't trust
//   user-added CAs.
// - Don't log URIs, headers or bodies: they carry credentials.
class HttpClient {
 public:
  virtual ~HttpClient() = default;

  // Performs `requests`, possibly concurrently, and blocks until each has
  // completed, failed or been canceled. Returns one status per request, in
  // order: OK if the full response (with any status code) was delivered to its
  // sink; otherwise the transport error or timeout, the body's or sink's
  // error, or CANCELLED. Implementations observe `token` by polling it
  // (IsCanceled(), WaitForCancellation()): once they see it canceled, they
  // start no more requests and cancel the ones in flight soon; those get
  // CANCELLED. If `token` is already canceled, no request is started.
  //
  // No HttpRequestBody or HttpResponseSink method is called after this
  // returns, also after a cancellation, and the caller sees all the sinks'
  // writes once it has returned.
  //
  // A transport failure may be reported with any error status (e.g. ABORTED
  // for a connection abort); callers treat every non-OK status as "no HTTP
  // response" and never infer an HTTP status from it. So every HTTP status
  // code, including errors, must be delivered to the sink: callers decide
  // from it what the server did (e.g. that it didn't store an upload). For
  // the same reason, once a non-2xx code and its headers were delivered, a
  // transport failure while reading the rest of that response isn't an
  // error: the request's status is OK, with whatever part of the body
  // arrived.
  virtual std::vector<absl::Status> PerformRequests(
      std::vector<HttpRequest> requests, const CancellationToken& token) = 0;
};

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_HTTP_HTTP_CLIENT_H_
