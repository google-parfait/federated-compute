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
#include "fcp/client/confidentialcompute/internal/http/bounded_gunzip.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/io/gzip_stream.h"
#include "google/protobuf/io/zero_copy_stream_impl_lite.h"

namespace fcp::client::confidentialcompute::internal {
namespace {

using ::google::protobuf::io::ArrayInputStream;
using ::google::protobuf::io::GzipInputStream;

constexpr int kChunkBytes = 64 * 1024;
// 10-byte header + 2-byte empty deflate block + 8-byte trailer.
constexpr size_t kMinGzipMemberBytes = 20;
// zlib's Z_STREAM_END and Z_BUF_ERROR (avoiding a direct zlib dependency).
constexpr int kZlibStreamEnd = 1;
constexpr int kZlibBufError = -5;

}  // namespace

absl::StatusOr<std::string> BoundedGunzip(absl::string_view compressed,
                                          int64_t max_bytes) {
  if (max_bytes < 0) {
    return absl::InvalidArgumentError("max_bytes must not be negative");
  }
  if (compressed.size() >
      static_cast<size_t>(std::numeric_limits<int>::max())) {
    return absl::InvalidArgumentError("Gzip data too large");
  }
  if (compressed.size() < kMinGzipMemberBytes) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid gzip data: ", compressed.size(), " bytes is too short"));
  }
  // TODO(team): Consider switching to zlib_rs once wired for OSS.
  ArrayInputStream input(compressed.data(),
                         static_cast<int>(compressed.size()));
  GzipInputStream gunzip(&input, GzipInputStream::GZIP, kChunkBytes);
  std::string output;
  const void* chunk;
  int chunk_size;
  bool ended_on_member_boundary = false;
  while (gunzip.Next(&chunk, &chunk_size)) {
    if (chunk_size < 0) {
      return absl::InternalError("Gzip decoder returned a negative size");
    }
    if (chunk_size > max_bytes - static_cast<int64_t>(output.size())) {
      return absl::ResourceExhaustedError(absl::StrCat(
          "Gzip data decompresses to more than ", max_bytes, " bytes"));
    }
    output.append(static_cast<const char*>(chunk), chunk_size);
    const int zlib_code = gunzip.ZlibErrorCode();
    if (zlib_code == kZlibStreamEnd) {
      ended_on_member_boundary = true;
    } else if (zlib_code != kZlibBufError) {
      // Leave unchanged on Z_BUF_ERROR: GzipInputStream::Inflate() calls
      // inflate() once with avail_in == 0 when a chunk filled kChunkBytes.
      ended_on_member_boundary = false;
    }
  }
  if (gunzip.ZlibErrorCode() != kZlibStreamEnd) {
    const char* message = gunzip.ZlibErrorMessage();
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid gzip data: zlib error ", gunzip.ZlibErrorCode(),
        message != nullptr ? absl::StrCat(" (", message, ")") : std::string()));
  }
  if (!ended_on_member_boundary) {
    return absl::InvalidArgumentError(
        "Invalid gzip data: truncated, or followed by other data");
  }
  return output;
}

}  // namespace fcp::client::confidentialcompute::internal
