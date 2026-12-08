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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_HTTP_HTTP_HELPERS_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_HTTP_HTTP_HELPERS_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "fcp/client/confidentialcompute/http/http_client.h"

namespace fcp::client::confidentialcompute {

// The most bytes of a successful (2xx) response body that are read by
// default.
inline constexpr int64_t kMaxResponseBodyBytes = 16 * 1024 * 1024;
// The most bytes of an error (non-2xx) response body that are kept, for the
// error message.
inline constexpr int64_t kMaxErrorBodyBytes = 2 * 1024;

// Returns the value of the first header named `name` (case-insensitively).
std::optional<std::string> FindHeader(const HeaderList& headers,
                                      absl::string_view name);

// Returns whether `name` (case-insensitively) is one of the framing headers
// that HttpClient implementations own: Content-Length, Transfer-Encoding,
// Content-Encoding and Accept-Encoding.
bool IsFramingHeader(absl::string_view name);

// Returns whether `uri` may be requested: an https:// URI with a host and no
// userinfo, or, only if `allow_localhost` (for local test servers), an
// http:// URI whose authority (up to the first '/', '?' or '#') is exactly
// "localhost" (lowercase) with an optional ":<digits>" port: no userinfo, no
// other host (e.g. not "localhost.evil.com" or 127.0.0.1). A URI that isn't
// printable ASCII, or contains whitespace or a backslash, is never allowed.
bool IsAllowedUri(absl::string_view uri, bool allow_localhost = false);

// A request body held in memory: known size, rewindable. Not thread-safe.
class StringRequestBody : public HttpRequestBody {
 public:
  explicit StringRequestBody(std::string data) : data_(std::move(data)) {}

  std::optional<int64_t> size() const override {
    return static_cast<int64_t>(data_.size());
  }
  // Returns INVALID_ARGUMENT if `max_bytes` <= 0. Doesn't write to `buffer`
  // at the end of the body (OUT_OF_RANGE) or on error.
  absl::StatusOr<int64_t> Read(char* buffer, int64_t max_bytes) override;
  absl::Status Rewind() override;

 private:
  const std::string data_;
  size_t offset_ = 0;
};

// Collects a response in memory, with a size limit. A successful (2xx) body
// may have at most `max_bytes`: a larger Content-Length (the first such
// header, if it parses as a number) is rejected in OnResponseStarted(), and
// more data with RESOURCE_EXHAUSTED as soon as it arrives. Any other status
// code (including 1xx, 3xx, and body data before OnResponseStarted(), which
// counts as code 0) is an error response: only the first kMaxErrorBodyBytes
// of its body are kept, for the error message, and the rest is dropped
// without failing. Thread-safe.
class BoundedResponseSink : public HttpResponseSink {
 public:
  // `max_bytes` must be >= 0.
  explicit BoundedResponseSink(int64_t max_bytes = kMaxResponseBodyBytes);

  absl::Status OnResponseStarted(int code, const HeaderList& headers) override;
  absl::Status OnResponseBody(absl::string_view decoded_chunk) override;

  // 0 until OnResponseStarted() was called.
  int code() const;
  // Whether the sink rejected a successful response for exceeding
  // `max_bytes`. The body then holds what arrived before the rejected data.
  bool exceeded_limit() const;
  HeaderList headers() const;
  std::string body() const;
  // Moves the body out (it's empty afterwards), to avoid copying it.
  std::string TakeBody();

 private:
  const int64_t max_bytes_;
  mutable absl::Mutex mutex_;
  int code_ ABSL_GUARDED_BY(mutex_) = 0;
  HeaderList headers_ ABSL_GUARDED_BY(mutex_);
  std::string body_ ABSL_GUARDED_BY(mutex_);
  bool exceeded_limit_ ABSL_GUARDED_BY(mutex_) = false;
};

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_HTTP_HTTP_HELPERS_H_
