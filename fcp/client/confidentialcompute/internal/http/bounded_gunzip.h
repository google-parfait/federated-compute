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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_INTERNAL_HTTP_BOUNDED_GUNZIP_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_INTERNAL_HTTP_BOUNDED_GUNZIP_H_

#include <cstdint>
#include <string>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "fcp/client/confidentialcompute/http/http_helpers.h"

namespace fcp::client::confidentialcompute::internal {

inline constexpr int64_t kMaxDecompressedResourceBytes = kMaxResponseBodyBytes;

// Decompresses one or more gzip members from `compressed`, failing with
// RESOURCE_EXHAUSTED as soon as output would exceed `max_bytes` or
// INVALID_ARGUMENT if `compressed` is invalid, truncated, or has trailing data.
absl::StatusOr<std::string> BoundedGunzip(
    absl::string_view compressed,
    int64_t max_bytes = kMaxDecompressedResourceBytes);

}  // namespace fcp::client::confidentialcompute::internal

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_INTERNAL_HTTP_BOUNDED_GUNZIP_H_
