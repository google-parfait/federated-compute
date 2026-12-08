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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "fcp/client/confidentialcompute/http/http_client.h"

namespace fcp::client::confidentialcompute {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::IsEmpty;
using ::testing::Optional;

TEST(FindHeaderTest, IsCaseInsensitiveAndReturnsTheFirstMatch) {
  HeaderList headers = {{"Content-Type", "a"}, {"content-type", "b"}};
  EXPECT_THAT(FindHeader(headers, "CONTENT-TYPE"), Optional(std::string("a")));
  EXPECT_THAT(FindHeader(headers, "content-type"), Optional(std::string("a")));
  EXPECT_EQ(FindHeader(headers, "Content-Length"), std::nullopt);
  EXPECT_EQ(FindHeader({}, "Content-Type"), std::nullopt);
}

TEST(StringRequestBodyTest, ReadsInChunks) {
  StringRequestBody body("hello");
  EXPECT_EQ(body.size(), 5);
  char buffer[3];
  EXPECT_THAT(body.Read(buffer, 3), IsOkAndHolds(3));
  EXPECT_EQ(std::string(buffer, 3), "hel");
  EXPECT_THAT(body.Read(buffer, 3), IsOkAndHolds(2));
  EXPECT_EQ(std::string(buffer, 2), "lo");
  EXPECT_THAT(body.Read(buffer, 3), StatusIs(absl::StatusCode::kOutOfRange));
}

TEST(StringRequestBodyTest, RewindsAtTheEnd) {
  StringRequestBody body("hello");
  char buffer[8];
  ASSERT_THAT(body.Read(buffer, 8), IsOkAndHolds(5));
  ASSERT_THAT(body.Read(buffer, 8), StatusIs(absl::StatusCode::kOutOfRange));
  ASSERT_THAT(body.Rewind(), IsOk());
  EXPECT_THAT(body.Read(buffer, 3), IsOkAndHolds(3));
  EXPECT_EQ(std::string(buffer, 3), "hel");
}

TEST(StringRequestBodyTest, EmptyBodyHasKnownSizeZero) {
  StringRequestBody body("");
  EXPECT_EQ(body.size(), 0);
  char buffer[1];
  EXPECT_THAT(body.Read(buffer, 1), StatusIs(absl::StatusCode::kOutOfRange));
}

TEST(StringRequestBodyTest, KeepsBinaryData) {
  const std::string data("a\0b", 3);
  StringRequestBody body(data);
  char buffer[8];
  EXPECT_THAT(body.Read(buffer, 8), IsOkAndHolds(3));
  EXPECT_EQ(std::string(buffer, 3), data);
}

TEST(StringRequestBodyTest, RejectsANonPositiveMax) {
  StringRequestBody body("hello");
  char buffer[1];
  EXPECT_THAT(body.Read(buffer, 0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(body.Read(buffer, -1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Nothing was consumed.
  EXPECT_THAT(body.Read(buffer, 1), IsOkAndHolds(1));
  EXPECT_EQ(buffer[0], 'h');
}

TEST(BoundedResponseSinkTest, StartsEmpty) {
  BoundedResponseSink sink;
  EXPECT_EQ(sink.code(), 0);
  EXPECT_THAT(sink.headers(), IsEmpty());
  EXPECT_EQ(sink.body(), "");
  EXPECT_FALSE(sink.exceeded_limit());
}

TEST(BoundedResponseSinkTest, CollectsTheResponse) {
  BoundedResponseSink sink;
  ASSERT_THAT(sink.OnResponseStarted(200, {{"Content-Type", "x"}}), IsOk());
  ASSERT_THAT(sink.OnResponseBody("ab"), IsOk());
  ASSERT_THAT(sink.OnResponseBody("c"), IsOk());
  EXPECT_EQ(sink.code(), 200);
  EXPECT_EQ(FindHeader(sink.headers(), "content-type"), "x");
  EXPECT_EQ(sink.body(), "abc");
  EXPECT_FALSE(sink.exceeded_limit());
}

TEST(BoundedResponseSinkTest, TakeBodyMovesTheBodyOut) {
  BoundedResponseSink sink;
  ASSERT_THAT(sink.OnResponseStarted(200, {}), IsOk());
  ASSERT_THAT(sink.OnResponseBody("abc"), IsOk());
  EXPECT_EQ(sink.TakeBody(), "abc");
  EXPECT_EQ(sink.body(), "");
}

TEST(BoundedResponseSinkTest, AcceptsABodyOfExactlyTheLimit) {
  BoundedResponseSink sink(/*max_bytes=*/3);
  ASSERT_THAT(sink.OnResponseStarted(200, {{"Content-Length", "3"}}), IsOk());
  EXPECT_THAT(sink.OnResponseBody("abc"), IsOk());
  EXPECT_EQ(sink.body(), "abc");
}

TEST(BoundedResponseSinkTest, RejectsAnOversizedContentLength) {
  BoundedResponseSink sink(/*max_bytes=*/3);
  EXPECT_THAT(sink.OnResponseStarted(200, {{"Content-Length", "4"}}),
              StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_TRUE(sink.exceeded_limit());
}

TEST(BoundedResponseSinkTest, IgnoresAnUnparsableContentLength) {
  BoundedResponseSink sink(/*max_bytes=*/3);
  // The limit still applies to the data.
  ASSERT_THAT(sink.OnResponseStarted(200, {{"Content-Length", "lots"}}),
              IsOk());
  EXPECT_THAT(sink.OnResponseBody("abcd"),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST(BoundedResponseSinkTest, FailsAsSoonAsTheBodyIsTooLarge) {
  BoundedResponseSink sink(/*max_bytes=*/3);
  ASSERT_THAT(sink.OnResponseStarted(200, {}), IsOk());
  ASSERT_THAT(sink.OnResponseBody("abc"), IsOk());
  EXPECT_THAT(sink.OnResponseBody("d"),
              StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_TRUE(sink.exceeded_limit());
  EXPECT_EQ(sink.body(), "abc");
}

TEST(BoundedResponseSinkTest, TruncatesErrorBodies) {
  BoundedResponseSink sink(/*max_bytes=*/3);
  // The success limit doesn't apply to error bodies, not even their
  // Content-Length.
  ASSERT_THAT(
      sink.OnResponseStarted(
          500, {{"Content-Length", std::to_string(kMaxErrorBodyBytes + 10)}}),
      IsOk());
  ASSERT_THAT(sink.OnResponseBody(std::string(kMaxErrorBodyBytes - 1, 'a')),
              IsOk());
  ASSERT_THAT(sink.OnResponseBody("bcd"), IsOk());
  ASSERT_THAT(sink.OnResponseBody("more"), IsOk());
  EXPECT_EQ(sink.body(), std::string(kMaxErrorBodyBytes - 1, 'a') + "b");
  EXPECT_FALSE(sink.exceeded_limit());
}

TEST(BoundedResponseSinkTest, CanBeReadWhileWritten) {
  BoundedResponseSink sink;
  ASSERT_THAT(sink.OnResponseStarted(200, {}), IsOk());
  constexpr int kChunks = 1000;
  std::atomic<bool> writer_done = false;
  std::thread writer([&sink, &writer_done] {
    for (int i = 0; i < kChunks; ++i) {
      EXPECT_THAT(sink.OnResponseBody("x"), IsOk());
    }
    writer_done.store(true, std::memory_order_release);
  });
  size_t last_size = 0;
  while (!writer_done.load(std::memory_order_acquire)) {
    const size_t size = sink.body().size();
    EXPECT_GE(size, last_size);
    last_size = size;
  }
  writer.join();
  EXPECT_EQ(sink.body(), std::string(kChunks, 'x'));
}

TEST(StringRequestBodyTest, RewindsMidStream) {
  StringRequestBody body("hello");
  char buffer[8];
  ASSERT_THAT(body.Read(buffer, 2), IsOkAndHolds(2));
  ASSERT_THAT(body.Rewind(), IsOk());
  EXPECT_THAT(body.Read(buffer, 8), IsOkAndHolds(5));
  EXPECT_EQ(std::string(buffer, 5), "hello");
}

TEST(StringRequestBodyTest, ReadWithAHugeMaxReadsTheRest) {
  StringRequestBody body("hello");
  char buffer[8];
  EXPECT_THAT(body.Read(buffer, std::numeric_limits<int64_t>::max()),
              IsOkAndHolds(5));
  EXPECT_EQ(std::string(buffer, 5), "hello");
}

TEST(StringRequestBodyTest, DoesNotWriteTheBufferAtTheEnd) {
  StringRequestBody body("");
  char buffer[1] = {'z'};
  EXPECT_THAT(body.Read(buffer, 1), StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_EQ(buffer[0], 'z');
}

TEST(BoundedResponseSinkTest, ContentLengthEdgeCases) {
  {
    // A negative length doesn't parse as a size: the data limit applies.
    BoundedResponseSink sink(/*max_bytes=*/3);
    ASSERT_THAT(sink.OnResponseStarted(200, {{"Content-Length", "-5"}}),
                IsOk());
    EXPECT_THAT(sink.OnResponseBody("abcd"),
                StatusIs(absl::StatusCode::kResourceExhausted));
  }
  {
    BoundedResponseSink sink(/*max_bytes=*/3);
    EXPECT_THAT(sink.OnResponseStarted(200, {{"Content-Length", "+4"}}),
                StatusIs(absl::StatusCode::kResourceExhausted));
  }
  {
    // Only the first Content-Length counts.
    BoundedResponseSink sink(/*max_bytes=*/3);
    EXPECT_THAT(sink.OnResponseStarted(
                    200, {{"Content-Length", "1"}, {"content-length", "100"}}),
                IsOk());
  }
}

TEST(BoundedResponseSinkTest, NonSuccessCodesAreErrorResponses) {
  for (int code : {0, 100, 199, 300, 302, 399, 400, 599}) {
    SCOPED_TRACE(code);
    BoundedResponseSink sink(/*max_bytes=*/3);
    // Neither the Content-Length nor the body is held to the success limit.
    ASSERT_THAT(sink.OnResponseStarted(code, {{"Content-Length", "100"}}),
                IsOk());
    ASSERT_THAT(sink.OnResponseBody("abcd"), IsOk());
    EXPECT_EQ(sink.body(), "abcd");
    EXPECT_FALSE(sink.exceeded_limit());
  }
}

TEST(BoundedResponseSinkTest, BodyBeforeOnResponseStartedIsAnErrorBody) {
  BoundedResponseSink sink(/*max_bytes=*/3);
  ASSERT_THAT(sink.OnResponseBody("abcd"), IsOk());
  EXPECT_EQ(sink.code(), 0);
  EXPECT_EQ(sink.body(), "abcd");
}

TEST(BoundedResponseSinkTest, ErrorBodiesAreTruncatedEvenWithALargeLimit) {
  BoundedResponseSink sink(/*max_bytes=*/1024 * 1024);
  ASSERT_THAT(sink.OnResponseStarted(500, {}), IsOk());
  ASSERT_THAT(sink.OnResponseBody(std::string(3 * kMaxErrorBodyBytes, 'e')),
              IsOk());
  EXPECT_EQ(sink.body(), std::string(kMaxErrorBodyBytes, 'e'));
}

TEST(BoundedResponseSinkTest, KeepsTheBodyBeforeTheLimitWasExceeded) {
  BoundedResponseSink sink(/*max_bytes=*/3);
  ASSERT_THAT(sink.OnResponseStarted(200, {}), IsOk());
  ASSERT_THAT(sink.OnResponseBody("ab"), IsOk());
  EXPECT_THAT(sink.OnResponseBody("cd"),
              StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_TRUE(sink.exceeded_limit());
  EXPECT_EQ(sink.body(), "ab");
  EXPECT_EQ(sink.TakeBody(), "ab");
  EXPECT_EQ(sink.body(), "");
}

TEST(BoundedResponseSinkTest, ZeroLimitAcceptsOnlyAnEmptyBody) {
  BoundedResponseSink sink(/*max_bytes=*/0);
  ASSERT_THAT(sink.OnResponseStarted(200, {{"Content-Length", "0"}}), IsOk());
  EXPECT_THAT(sink.OnResponseBody(""), IsOk());
  EXPECT_THAT(sink.OnResponseBody("a"),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST(BoundedResponseSinkDeathTest, NegativeLimitCrashes) {
  EXPECT_DEATH(BoundedResponseSink(/*max_bytes=*/-1), "max_bytes >= 0");
}

TEST(IsFramingHeaderTest, MatchesTheFramingHeadersInAnyCase) {
  for (const char* name : {"Content-Length", "transfer-encoding",
                           "CONTENT-ENCODING", "Accept-Encoding"}) {
    EXPECT_TRUE(IsFramingHeader(name)) << name;
  }
  for (const char* name : {"Content-Type", "x-goog-api-key", "Content", ""}) {
    EXPECT_FALSE(IsFramingHeader(name)) << name;
  }
}

TEST(IsAllowedUriTest, AcceptsHttps) {
  for (const char* uri :
       {"https://anything", "https://server/path?q#f", "HTTPS://SERVER/",
        "https://s", "https://server:8443", "https://server?q",
        "https://server#f", "https://server/%20%0D%0A"}) {
    EXPECT_TRUE(IsAllowedUri(uri)) << uri;
    EXPECT_TRUE(IsAllowedUri(uri, /*allow_localhost=*/true)) << uri;
  }
}

TEST(IsAllowedUriTest, AcceptsStrictLocalhostOnlyIfAllowed) {
  for (const char* uri :
       {"http://localhost", "http://localhost/", "http://localhost:8080/x",
        "HTTP://localhost:1/", "http://localhost?q", "http://localhost#f"}) {
    EXPECT_FALSE(IsAllowedUri(uri)) << uri;
    EXPECT_TRUE(IsAllowedUri(uri, /*allow_localhost=*/true)) << uri;
  }
}

TEST(IsAllowedUriTest, RejectsEverythingElse) {
  for (const char* uri :
       {"http://localhost.evil.com/", "http://localhost@evil.com/",
        "http://user@localhost/", "http://localhost:80@evil.com/",
        "http://localhostx/", "http://localhost:abc/", "http://localhost:/",
        "http://localhost:80:90/", "http://127.0.0.1/",
        "http://evil.com/?localhost", "http://evil.com/localhost", "http://",
        "ftp://localhost/", "localhost", "", "http://LOCALHOST/",
        "http://LocalHost:8080/",
        // No authority.
        "https://", "https:///path", "https://?q", "https://#f",
        // No host, or userinfo.
        "https://:443/path", "https://@/path", "https://user@/path",
        "https://user@server/", "https://user:password@server/",
        // Control characters or whitespace.
        "https://server/a b", "https://server/\r\nX-Injected: 1",
        "https://server\t/", "https:// server/", "https://server/\x7f",
        "https://server/\x01", "http://localhost/\n", "http://localhost /",
        // Non-ASCII bytes or backslashes.
        "https://server/\xc3\xa9", "https://\xef\xbc\xa0server/", "https://\\/",
        "https://server\\path", "http://localhost\\x"}) {
    EXPECT_FALSE(IsAllowedUri(uri, /*allow_localhost=*/true)) << uri;
  }
}

}  // namespace
}  // namespace fcp::client::confidentialcompute
