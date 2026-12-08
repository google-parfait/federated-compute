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
#include "fcp/client/confidentialcompute/common/cancellation_token.h"

#include <atomic>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include "gtest/gtest.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"

namespace fcp::client::confidentialcompute {
namespace {

TEST(CancellationTokenTest, StartsNotCanceled) {
  CancellationToken token;
  EXPECT_FALSE(token.IsCanceled());
}

TEST(CancellationTokenTest, CancelIsPermanentAndIdempotent) {
  CancellationToken token;
  token.Cancel();
  EXPECT_TRUE(token.IsCanceled());
  token.Cancel();
  EXPECT_TRUE(token.IsCanceled());
}

TEST(CancellationTokenTest, NeverTokenIsNotCanceled) {
  EXPECT_FALSE(CancellationToken::Never().IsCanceled());
  EXPECT_FALSE(
      CancellationToken::Never().WaitForCancellation(absl::Milliseconds(1)));
}

TEST(CancellationTokenTest, WaitTimesOutIfNotCanceled) {
  CancellationToken token;
  const absl::Time start = absl::Now();
  EXPECT_FALSE(token.WaitForCancellation(absl::Milliseconds(50)));
  EXPECT_GE(absl::Now() - start, absl::Milliseconds(50));
  EXPECT_FALSE(token.WaitForCancellation(absl::ZeroDuration()));
  EXPECT_FALSE(token.WaitForCancellation(-absl::Seconds(1)));
}

TEST(CancellationTokenTest, WaitReturnsOnCancel) {
  CancellationToken token;
  std::thread cancel_thread([&] {
    absl::SleepFor(absl::Milliseconds(20));
    token.Cancel();
  });
  const absl::Time start = absl::Now();
  EXPECT_TRUE(token.WaitForCancellation(absl::InfiniteDuration()));
  EXPECT_LT(absl::Now() - start, absl::Seconds(30));
  cancel_thread.join();

  // Already canceled: returns immediately.
  EXPECT_TRUE(token.WaitForCancellation(absl::ZeroDuration()));
}

TEST(CancellationTokenTest, CancelWakesEveryWaiter) {
  CancellationToken token;
  constexpr int kWaiters = 8;
  std::atomic<int> woken = 0;
  std::vector<std::thread> waiters;
  for (int waiter = 0; waiter < kWaiters; ++waiter) {
    waiters.emplace_back([&] {
      if (token.WaitForCancellation(absl::InfiniteDuration())) {
        woken.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  token.Cancel();
  for (std::thread& waiter : waiters) {
    waiter.join();
  }
  EXPECT_EQ(woken, kWaiters);
}

}  // namespace
}  // namespace fcp::client::confidentialcompute
