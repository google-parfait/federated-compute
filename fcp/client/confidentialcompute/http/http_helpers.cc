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
#include "fcp/client/confidentialcompute/http/http_helpers.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "absl/synchronization/mutex.h"
#include "fcp/base/monitoring.h"
#include "fcp/client/confidentialcompute/http/http_client.h"

namespace fcp::client::confidentialcompute {
namespace {

bool IsSuccess(int code) { return code >= 200 && code < 300; }

}  // namespace

std::optional<std::string> FindHeader(const HeaderList& headers,
                                      absl::string_view name) {
  for (const auto& [header_name, value] : headers) {
    if (absl::EqualsIgnoreCase(header_name, name)) {
      return value;
    }
  }
  return std::nullopt;
}

bool IsFramingHeader(absl::string_view name) {
  for (absl::string_view framing_header :
       {"Content-Length", "Transfer-Encoding", "Content-Encoding",
        "Accept-Encoding"}) {
    if (absl::EqualsIgnoreCase(name, framing_header)) {
      return true;
    }
  }
  return false;
}

bool IsAllowedUri(absl::string_view uri, bool allow_localhost) {
  // Only printable ASCII, without whitespace (e.g. CR/LF) or backslashes.
  for (const char c : uri) {
    const unsigned char byte = static_cast<unsigned char>(c);
    if (byte <= 0x20 || byte >= 0x7f || c == '\\') {
      return false;
    }
  }
  constexpr absl::string_view kHttpsScheme = "https://";
  constexpr absl::string_view kHttpScheme = "http://";
  const bool https = absl::StartsWithIgnoreCase(uri, kHttpsScheme);
  if (!https && !absl::StartsWithIgnoreCase(uri, kHttpScheme)) {
    return false;
  }
  absl::string_view rest =
      uri.substr(https ? kHttpsScheme.size() : kHttpScheme.size());
  absl::string_view authority = rest.substr(0, rest.find_first_of("/?#"));
  if (https) {
    // A host is required, and userinfo isn't allowed.
    return !authority.empty() && authority.front() != ':' &&
           !absl::StrContains(authority, '@');
  }
  if (!allow_localhost) {
    return false;
  }
  // The authority must be exactly "localhost" or "localhost:<digits>".
  if (authority == "localhost") {
    return true;
  }
  return absl::ConsumePrefix(&authority, "localhost:") && !authority.empty() &&
         std::all_of(authority.begin(), authority.end(), absl::ascii_isdigit);
}

absl::StatusOr<int64_t> StringRequestBody::Read(char* buffer,
                                                int64_t max_bytes) {
  if (max_bytes <= 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("max_bytes must be positive, got ", max_bytes));
  }
  if (offset_ >= data_.size()) {
    return absl::OutOfRangeError("End of request body");
  }
  // In int64_t, so that a large `max_bytes` isn't truncated where size_t is
  // 32 bits.
  const int64_t remaining = static_cast<int64_t>(data_.size() - offset_);
  const int64_t count = std::min(max_bytes, remaining);
  std::memcpy(buffer, data_.data() + offset_, static_cast<size_t>(count));
  offset_ += static_cast<size_t>(count);
  return count;
}

absl::Status StringRequestBody::Rewind() {
  offset_ = 0;
  return absl::OkStatus();
}

BoundedResponseSink::BoundedResponseSink(int64_t max_bytes)
    : max_bytes_(max_bytes) {
  FCP_CHECK(max_bytes >= 0);
}

absl::Status BoundedResponseSink::OnResponseStarted(int code,
                                                    const HeaderList& headers) {
  absl::MutexLock lock(mutex_);
  code_ = code;
  headers_ = headers;
  if (IsSuccess(code)) {
    std::optional<std::string> content_length =
        FindHeader(headers, "Content-Length");
    int64_t length = 0;
    if (content_length.has_value() &&
        absl::SimpleAtoi(*content_length, &length) && length > max_bytes_) {
      exceeded_limit_ = true;
      return absl::ResourceExhaustedError(
          absl::StrCat("Response body of ", length,
                       " bytes exceeds the limit of ", max_bytes_, " bytes"));
    }
  }
  return absl::OkStatus();
}

absl::Status BoundedResponseSink::OnResponseBody(
    absl::string_view decoded_chunk) {
  absl::MutexLock lock(mutex_);
  // Before OnResponseStarted(), code_ is 0, so the data counts as an error
  // body.
  if (!IsSuccess(code_)) {
    // Keep the start of an error body, for the error message.
    const size_t room =
        static_cast<size_t>(kMaxErrorBodyBytes) -
        std::min(body_.size(), static_cast<size_t>(kMaxErrorBodyBytes));
    body_.append(decoded_chunk.substr(0, room));
    return absl::OkStatus();
  }
  // body_.size() <= max_bytes_, so this can't overflow.
  if (static_cast<int64_t>(decoded_chunk.size()) >
      max_bytes_ - static_cast<int64_t>(body_.size())) {
    exceeded_limit_ = true;
    return absl::ResourceExhaustedError(absl::StrCat(
        "Response body exceeds the limit of ", max_bytes_, " bytes"));
  }
  body_.append(decoded_chunk);
  return absl::OkStatus();
}

int BoundedResponseSink::code() const {
  absl::MutexLock lock(mutex_);
  return code_;
}

bool BoundedResponseSink::exceeded_limit() const {
  absl::MutexLock lock(mutex_);
  return exceeded_limit_;
}

HeaderList BoundedResponseSink::headers() const {
  absl::MutexLock lock(mutex_);
  return headers_;
}

std::string BoundedResponseSink::body() const {
  absl::MutexLock lock(mutex_);
  return body_;
}

std::string BoundedResponseSink::TakeBody() {
  absl::MutexLock lock(mutex_);
  return std::exchange(body_, std::string());
}

}  // namespace fcp::client::confidentialcompute
