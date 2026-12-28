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

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/escaping.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/http/http_client.h"
#include "fcp/client/confidentialcompute/http/http_client_factory.h"
#include "fcp/client/confidentialcompute/http/http_helpers.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"

namespace fcp::client::confidentialcompute::internal {
namespace {

using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::DiagnosticLogger;

absl::StatusCode HttpCodeToStatusCode(int code) {
  ABSL_DCHECK(code < 200 || code >= 300);
  switch (code) {
    case 400:
      return absl::StatusCode::kInvalidArgument;
    case 401:
      return absl::StatusCode::kUnauthenticated;
    case 403:
      return absl::StatusCode::kPermissionDenied;
    case 404:
      return absl::StatusCode::kNotFound;
    case 409:
      return absl::StatusCode::kAborted;
    case 429:
      return absl::StatusCode::kResourceExhausted;
    case 499:
      return absl::StatusCode::kCancelled;
    case 501:
      return absl::StatusCode::kUnimplemented;
    case 503:
      return absl::StatusCode::kUnavailable;
    case 504:
      return absl::StatusCode::kDeadlineExceeded;
    default:
      if (code >= 400 && code < 500) {
        return absl::StatusCode::kFailedPrecondition;
      }
      if (code >= 500 && code < 600) {
        return absl::StatusCode::kInternal;
      }
      return absl::StatusCode::kUnknown;
  }
}

std::string RedactUrisInText(absl::string_view text) {
  const std::string lower = absl::AsciiStrToLower(text);
  std::string result;
  size_t position = 0;
  while (true) {
    size_t http = lower.find("http", position);
    if (http == std::string::npos) {
      break;
    }
    absl::string_view rest = absl::string_view(lower).substr(http);
    if (!absl::StartsWith(rest, "http://") &&
        !absl::StartsWith(rest, "https://")) {
      absl::StrAppend(&result, text.substr(position, http + 4 - position));
      position = http + 4;
      continue;
    }
    size_t end = text.find_first_of(" \t\r\n\"'<>`,)];", http);
    absl::string_view uri = text.substr(http, end == absl::string_view::npos
                                                  ? absl::string_view::npos
                                                  : end - http);
    absl::StrAppend(&result, text.substr(position, http - position),
                    RedactUri(uri));
    position = http + uri.size();
  }
  absl::StrAppend(&result, text.substr(position));
  return result;
}

absl::Status HttpCodeToStatus(int code, absl::string_view error_body) {
  ABSL_DCHECK(code < 200 || code >= 300);
  absl::StatusCode status_code = HttpCodeToStatusCode(code);
  std::string message =
      absl::StrCat("Request returned non-OK response (code: ", code, ")");
  if (!error_body.empty()) {
    absl::StrAppend(&message, ": ", SanitizeErrorText(error_body));
  }
  return absl::Status(status_code, message);
}

void LogHttpStatusFailure(int code, DiagnosticLogger& logger) {
  ABSL_DCHECK(code < 200 || code >= 300);
  DiagnosticCode diagnostic_code;
  if (code == 401 || code == 403) {
    diagnostic_code = DiagnosticCode::kErrorHttpPermissionDenied;
  } else if (code == 409) {
    diagnostic_code = DiagnosticCode::kErrorHttpConflict;
  } else if (code == 429) {
    diagnostic_code = DiagnosticCode::kErrorHttpTooManyRequests;
  } else if (code >= 500 && code < 600) {
    diagnostic_code = DiagnosticCode::kErrorHttpServerError;
  } else if (code >= 400 && code < 500) {
    diagnostic_code = DiagnosticCode::kErrorHttpClientError;
  } else {
    diagnostic_code = DiagnosticCode::kErrorHttpUnexpectedStatus;
  }
  logger.LogCode(diagnostic_code);
}

}  // namespace

std::string RedactUri(absl::string_view uri) {
  constexpr absl::string_view kRedacted = "<redacted>";
  std::string redacted(uri.substr(0, uri.find_first_of("?#")));
  if (size_t scheme_end = redacted.find("://");
      scheme_end != std::string::npos) {
    const size_t authority_start = scheme_end + 3;
    const size_t authority_end = redacted.find('/', authority_start);
    const size_t at = redacted.rfind('@', authority_end);
    if (at != std::string::npos && at >= authority_start &&
        (authority_end == std::string::npos || at < authority_end)) {
      redacted.erase(authority_start, at + 1 - authority_start);
    }
  }
  // Path segments after "/clients/" are tokens (':' starts a REST method).
  constexpr absl::string_view kClients = "/clients/";
  size_t position = 0;
  while ((position = redacted.find(kClients, position)) != std::string::npos) {
    const size_t start = position + kClients.size();
    const size_t end = redacted.find_first_of("/:", start);
    redacted.replace(start,
                     end == std::string::npos ? std::string::npos : end - start,
                     kRedacted);
    position = start + kRedacted.size();
  }
  // Everything after "/media/" is a capability-bearing upload resource name.
  constexpr absl::string_view kMedia = "/media/";
  if (size_t media = redacted.find(kMedia); media != std::string::npos) {
    redacted.replace(media + kMedia.size(), std::string::npos, kRedacted);
  }
  return redacted;
}

std::string SanitizeErrorText(absl::string_view text) {
  // Redacted before truncation, so that no URI is cut in half unredacted.
  std::string redacted = RedactUrisInText(text);
  redacted.resize(
      std::min(redacted.size(), static_cast<size_t>(kMaxErrorBodyBytes)));
  return absl::Utf8SafeCHexEscape(redacted);
}

absl::Status CheckHttpStatus(const BufferedResponse& response,
                             DiagnosticLogger& logger) {
  if (response.code >= 200 && response.code < 300) {
    return absl::OkStatus();
  }
  LogHttpStatusFailure(response.code, logger);
  return HttpCodeToStatus(response.code, response.body);
}

absl::StatusOr<std::unique_ptr<HttpClient>> CreateHttpClient(
    const HttpClientFactory& factory, DiagnosticLogger& logger) {
  std::unique_ptr<HttpClient> http_client = factory.CreateHttpClient();
  if (http_client == nullptr) {
    logger.LogCode(DiagnosticCode::kErrorHttpClientUnavailable);
    return absl::InternalError("The HttpClientFactory returned no HttpClient");
  }
  return http_client;
}

absl::StatusOr<BufferedResponse> PerformHttpRequest(
    HttpClient& http_client, bool allow_localhost, BufferedRequest request,
    const CancellationToken& token, DiagnosticLogger& logger) {
  for (const Header& header : request.headers) {
    if (IsFramingHeader(header.first)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "The HttpClient owns the ", header.first, " request header"));
    }
  }
  if (token.IsCanceled()) {
    return absl::CancelledError("Request canceled before it started");
  }
  if (!IsAllowedUri(request.uri, allow_localhost)) {
    logger.LogCode(DiagnosticCode::kErrorInsecureUri);
    return absl::InvalidArgumentError(
        absl::StrCat("URI is not allowed: ",
                     absl::Utf8SafeCHexEscape(RedactUri(request.uri))));
  }
  BoundedResponseSink sink;
  std::vector<HttpRequest> requests(1);
  requests[0].uri = std::move(request.uri);
  requests[0].method = request.method;
  requests[0].headers = std::move(request.headers);
  if (request.body.has_value()) {
    requests[0].body =
        std::make_unique<StringRequestBody>(*std::move(request.body));
  }
  requests[0].sink = &sink;
  std::vector<absl::Status> statuses =
      http_client.PerformRequests(std::move(requests), token);
  if (statuses.size() != 1) {
    logger.LogCode(DiagnosticCode::kErrorHttpClientMisbehaved);
    return absl::InternalError(absl::StrCat("The HttpClient returned ",
                                            statuses.size(),
                                            " statuses for 1 request"));
  }
  const absl::Status& status = statuses[0];
  // The canceled request may report something other than CANCELLED. A
  // request that completed before the cancellation keeps its response.
  if (!status.ok() && token.IsCanceled()) {
    return absl::CancelledError(
        absl::StrCat("Request canceled: ", RedactUrisInText(status.message())));
  }
  // Checked before `!status.ok()`: the sink limit is the root cause.
  if (sink.exceeded_limit()) {
    logger.LogCode(DiagnosticCode::kErrorHttpResponseTooLarge);
    return absl::ResourceExhaustedError(absl::StrCat(
        "Response body larger than ", kMaxResponseBodyBytes, " bytes",
        status.ok() ? ""
                    : absl::StrCat(": ", RedactUrisInText(status.message()))));
  }
  if (!status.ok()) {
    // Whatever code the HttpClient used (e.g. ABORTED for a connection
    // abort), a transport error must not look like an HTTP status.
    logger.LogCode(DiagnosticCode::kErrorHttpTransport);
    return absl::UnavailableError(absl::StrCat(
        "HTTP transport error (", absl::StatusCodeToString(status.code()),
        "): ", RedactUrisInText(status.message())));
  }
  if (sink.code() < 100 || sink.code() > 599) {
    logger.LogCode(DiagnosticCode::kErrorHttpClientMisbehaved);
    return absl::InternalError(
        sink.code() == 0
            ? std::string(
                  "The HttpClient reported success without delivering a "
                  "response")
            : absl::StrCat("The HttpClient delivered an invalid HTTP status "
                           "code: ",
                           sink.code()));
  }
  BufferedResponse response;
  response.code = sink.code();
  response.headers = sink.headers();
  response.body = sink.TakeBody();
  return response;
}

bool IsValidPathSegment(absl::string_view segment) {
  return !segment.empty() && segment != "." && segment != "..";
}

bool IsValidMultiSegmentPath(absl::string_view path) {
  if (path.empty()) {
    return false;
  }
  for (absl::string_view segment : absl::StrSplit(path, '/')) {
    if (!IsValidPathSegment(segment)) {
      return false;
    }
  }
  return true;
}

}  // namespace fcp::client::confidentialcompute::internal
