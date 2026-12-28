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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_INTERNAL_HTTP_HTTP_UTIL_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_INTERNAL_HTTP_HTTP_UTIL_H_

#include <memory>
#include <optional>
#include <string>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/http/http_client.h"
#include "fcp/client/confidentialcompute/http/http_client_factory.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"

namespace fcp::client::confidentialcompute::internal {

struct BufferedRequest {
  std::string uri;
  HttpRequest::Method method = HttpRequest::Method::kGet;
  HeaderList headers;
  // Unset sends no body; an empty string sends a zero-length body.
  std::optional<std::string> body;
};

struct BufferedResponse {
  int code = 0;
  HeaderList headers;
  std::string body;
};

// Returns true if `segment` is a non-empty URI path segment other than "." or
// "..".
bool IsValidPathSegment(absl::string_view segment);

// Returns true if `path` is non-empty and every '/'-delimited segment satisfies
// IsValidPathSegment().
bool IsValidMultiSegmentPath(absl::string_view path);

// Strips userinfo, path tokens, query, and fragment from `uri` for logging.
std::string RedactUri(absl::string_view uri);

// Redacts URIs, truncates to the error body limit, and escapes control and
// non-UTF-8 characters in `text`.
std::string SanitizeErrorText(absl::string_view text);

// Returns OK for a 2xx response; otherwise logs a diagnostic code and returns
// a mapped error status with the HTTP code and a redacted body excerpt.
absl::Status CheckHttpStatus(const BufferedResponse& response,
                             diagnostics::DiagnosticLogger& logger);

// Creates an HttpClient via `factory`. Logs a diagnostic error and returns
// INTERNAL if `factory` returns null.
absl::StatusOr<std::unique_ptr<HttpClient>> CreateHttpClient(
    const HttpClientFactory& factory, diagnostics::DiagnosticLogger& logger);

// Performs a single buffered HTTP request and returns any valid HTTP response
// (100-599, including non-2xx; oversized non-2xx bodies are truncated).
//
// Failures:
// - Framing headers or disallowed URIs: INVALID_ARGUMENT (without sending).
// - Oversized 2xx response body: RESOURCE_EXHAUSTED.
// - Transport errors: UNAVAILABLE.
// - Caller cancellation: CANCELLED.
// - HttpClient contract violations: INTERNAL.
//
// Logs a diagnostic code on failure (except cancellation and framing-header
// errors) and redacts URIs in error messages.
absl::StatusOr<BufferedResponse> PerformHttpRequest(
    HttpClient& http_client, bool allow_localhost, BufferedRequest request,
    const CancellationToken& token, diagnostics::DiagnosticLogger& logger);

}  // namespace fcp::client::confidentialcompute::internal

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_INTERNAL_HTTP_HTTP_UTIL_H_
