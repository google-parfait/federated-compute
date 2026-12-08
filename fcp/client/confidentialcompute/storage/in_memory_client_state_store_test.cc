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
#include "fcp/client/confidentialcompute/storage/in_memory_client_state_store.h"

#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "fcp/client/confidentialcompute/storage/client_state_store.h"
#include "fcp/client/diagnostics/test_diagnostic_loggers.h"
#include "fcp/testing/testing.h"

namespace fcp::client::confidentialcompute {
namespace {

using ::absl_testing::IsOk;
using ::fcp::client::diagnostics::NoDiagnostics;
using ::testing::Optional;

TEST(InMemoryClientStateStoreTest, NewStoreIsEmpty) {
  InMemoryClientStateStore store;
  FCP_ASSERT_OK_AND_ASSIGN(ClientState state, store.Read());
  EXPECT_EQ(state.privacy_id_seed, std::nullopt);
}

TEST(InMemoryClientStateStoreTest, ReturnsAndKeepsTheUpdatedState) {
  InMemoryClientStateStore store;
  FCP_ASSERT_OK_AND_ASSIGN(
      ClientState updated,
      store.Update([](ClientState& state) { state.privacy_id_seed = "seed"; },
                   NoDiagnostics()));
  EXPECT_THAT(updated.privacy_id_seed, Optional(std::string("seed")));
  FCP_ASSERT_OK_AND_ASSIGN(ClientState stored, store.Read());
  EXPECT_THAT(stored.privacy_id_seed, Optional(std::string("seed")));

  ASSERT_THAT(
      store.Update([](ClientState& state) { state.privacy_id_seed.reset(); },
                   NoDiagnostics()),
      IsOk());
  FCP_ASSERT_OK_AND_ASSIGN(stored, store.Read());
  EXPECT_EQ(stored.privacy_id_seed, std::nullopt);
}

TEST(InMemoryClientStateStoreTest, ConcurrentUpdatesAreSerialized) {
  InMemoryClientStateStore store;
  constexpr int kThreads = 8;
  constexpr int kUpdatesPerThread = 100;
  // Each update appends a byte to the seed.
  std::vector<std::thread> threads;
  for (int thread_index = 0; thread_index < kThreads; ++thread_index) {
    threads.emplace_back([&store] {
      for (int i = 0; i < kUpdatesPerThread; ++i) {
        EXPECT_THAT(store.Update(
                        [](ClientState& state) {
                          state.privacy_id_seed =
                              state.privacy_id_seed.value_or("") + "x";
                        },
                        NoDiagnostics()),
                    IsOk());
      }
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
  FCP_ASSERT_OK_AND_ASSIGN(ClientState state, store.Read());
  EXPECT_THAT(state.privacy_id_seed,
              Optional(std::string(kThreads * kUpdatesPerThread, 'x')));
}

}  // namespace
}  // namespace fcp::client::confidentialcompute
