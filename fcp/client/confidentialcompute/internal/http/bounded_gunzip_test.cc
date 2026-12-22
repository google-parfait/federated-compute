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
#include <string>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "fcp/base/compression.h"

namespace fcp::client::confidentialcompute::internal {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;

std::string Gzip(const std::string& data) {
  absl::StatusOr<std::string> compressed = fcp::CompressWithGzip(data);
  EXPECT_TRUE(compressed.ok()) << compressed.status();
  return compressed.ok() ? *compressed : "";
}

TEST(BoundedGunzipTest, RoundTrips) {
  const std::string data = "some data, some data, some data";
  EXPECT_THAT(BoundedGunzip(Gzip(data)), IsOkAndHolds(data));
}

TEST(BoundedGunzipTest, EmptyContentRoundTrips) {
  EXPECT_THAT(BoundedGunzip(Gzip("")), IsOkAndHolds(""));
}

TEST(BoundedGunzipTest, ConcatenatedMembersAreJoined) {
  EXPECT_THAT(BoundedGunzip(Gzip("first ") + Gzip("second")),
              IsOkAndHolds("first second"));
}

TEST(BoundedGunzipTest, ExactlyTheLimitIsAllowed) {
  const std::string data(1000, 'x');
  EXPECT_THAT(BoundedGunzip(Gzip(data), /*max_bytes=*/1000),
              IsOkAndHolds(data));
  EXPECT_THAT(BoundedGunzip(Gzip(data), /*max_bytes=*/999),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST(BoundedGunzipTest, ZeroLimitAllowsOnlyEmptyContent) {
  EXPECT_THAT(BoundedGunzip(Gzip(""), /*max_bytes=*/0), IsOkAndHolds(""));
  EXPECT_THAT(BoundedGunzip(Gzip("x"), /*max_bytes=*/0),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST(BoundedGunzipTest, NegativeLimitIsInvalid) {
  EXPECT_THAT(BoundedGunzip(Gzip(""), /*max_bytes=*/-1),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BoundedGunzipTest, ExactlyTheDefaultLimitIsAllowed) {
  absl::StatusOr<std::string> output = BoundedGunzip(Gzip(
      std::string(static_cast<size_t>(kMaxDecompressedResourceBytes), '\0')));
  ASSERT_TRUE(output.ok()) << output.status();
  EXPECT_EQ(static_cast<int64_t>(output->size()),
            kMaxDecompressedResourceBytes);
}

TEST(BoundedGunzipTest, GzipBombIsRejected) {
  const std::string bomb = Gzip(std::string(17 * 1024 * 1024, '\0'));
  ASSERT_LT(bomb.size(), 100 * 1024);
  EXPECT_THAT(BoundedGunzip(bomb),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST(BoundedGunzipTest, StopsAtTheLimitWithoutInflatingTheRest) {
  const std::string bomb = Gzip(std::string(64 * 1024 * 1024, '\0'));
  EXPECT_THAT(BoundedGunzip(bomb, /*max_bytes=*/10),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST(BoundedGunzipTest, MalformedDataIsInvalid) {
  EXPECT_THAT(BoundedGunzip("not gzip"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BoundedGunzip(""), StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BoundedGunzipTest, TruncatedDataIsInvalid) {
  // Incompressible-ish data, so that the deflate stream is long.
  std::string data;
  for (int i = 0; i < 10000; ++i) {
    data += static_cast<char>((i * 7919) % 251);
  }
  const std::string compressed = Gzip(data);
  ASSERT_GT(compressed.size(), 100);
  EXPECT_THAT(BoundedGunzip(compressed.substr(0, compressed.size() / 2)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BoundedGunzip(compressed.substr(0, compressed.size() - 8)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BoundedGunzip(compressed.substr(0, compressed.size() - 1)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BoundedGunzipTest, TrailingDataIsInvalid) {
  const std::string compressed = Gzip("some data, some data, some data");
  EXPECT_THAT(BoundedGunzip(compressed + "garbage!"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BoundedGunzip(compressed + "x"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BoundedGunzipTest, TooShortDataIsInvalid) {
  const std::string compressed = Gzip("");
  ASSERT_EQ(compressed.size(), 20);
  EXPECT_THAT(BoundedGunzip(compressed.substr(0, 19)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BoundedGunzipTest, ConcatenatedMembersShareTheLimit) {
  const std::string compressed =
      Gzip(std::string(600, 'a')) + Gzip(std::string(600, 'b'));
  EXPECT_THAT(BoundedGunzip(compressed, /*max_bytes=*/1200),
              IsOkAndHolds(std::string(600, 'a') + std::string(600, 'b')));
  EXPECT_THAT(BoundedGunzip(compressed, /*max_bytes=*/1199),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST(BoundedGunzipTest, LimitNotAtAChunkBoundary) {
  constexpr int64_t kMaxBytes = 64 * 1024 + 1;
  const std::string data(static_cast<size_t>(kMaxBytes), 'x');
  EXPECT_THAT(BoundedGunzip(Gzip(data), kMaxBytes), IsOkAndHolds(data));
  EXPECT_THAT(BoundedGunzip(Gzip(data + "x"), kMaxBytes),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST(BoundedGunzipTest, CorruptCrcIsInvalid) {
  std::string compressed = Gzip("some data, some data, some data");
  // The CRC32 is the first half of the 8-byte trailer.
  compressed[compressed.size() - 8] ^= 0x01;
  EXPECT_THAT(BoundedGunzip(compressed),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BoundedGunzipTest, CorruptDeflateDataIsInvalid) {
  std::string compressed = Gzip("some data, some data, some data");
  // Without optional header fields, the deflate data starts after the 10-byte
  // header. 0xFF starts a block of the reserved type 3.
  ASSERT_EQ(compressed[3], '\0');
  compressed[10] = '\xFF';
  EXPECT_THAT(BoundedGunzip(compressed),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BoundedGunzipTest, WrongSizeInTheTrailerIsInvalid) {
  const std::string compressed = Gzip("some data");
  // Last 4 bytes are little-endian ISIZE (9).
  ASSERT_EQ(compressed[compressed.size() - 4], 9);
  for (int wrong_size : {8, 10}) {
    SCOPED_TRACE(wrong_size);
    std::string tampered = compressed;
    tampered[tampered.size() - 4] = static_cast<char>(wrong_size);
    EXPECT_THAT(BoundedGunzip(tampered),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(BoundedGunzipTest, Exact64KiBMemberRoundTrips) {
  const std::string data(64 * 1024, 'a');
  EXPECT_THAT(BoundedGunzip(Gzip(data)), IsOkAndHolds(data));
}

TEST(BoundedGunzipTest, TruncatedNear64KiBWithTrailingZerosIsInvalid) {
  const std::string data(64 * 1024, '\0');
  const std::string compressed = Gzip(data);
  ASSERT_GT(compressed.size(), 12);
  // Truncate before the trailer and append zero bytes so the last 4 bytes are
  // <= output size (which a naive ISIZE trailer check would miss).
  std::string truncated = compressed.substr(0, compressed.size() - 8);
  truncated.append(4, '\0');
  EXPECT_THAT(BoundedGunzip(truncated),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BoundedGunzipTest, TrailingPartialGzipHeaderIsInvalid) {
  const std::string compressed = Gzip("some data, some data, some data");
  EXPECT_THAT(BoundedGunzip(compressed +
                            std::string("\x1f\x8b\x08\x00\x00\x00\x00\x00", 8)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(BoundedGunzip(compressed + "\x1f"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace fcp::client::confidentialcompute::internal
