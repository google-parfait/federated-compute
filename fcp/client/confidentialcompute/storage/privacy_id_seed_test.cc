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
#include "fcp/client/confidentialcompute/storage/privacy_id_seed.h"

#include <string>
#include <utility>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "fcp/client/confidentialcompute/storage/client_state_store.h"
#include "fcp/client/confidentialcompute/storage/in_memory_client_state_store.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/client/diagnostics/test_diagnostic_loggers.h"
#include "fcp/testing/testing.h"

namespace fcp::client::confidentialcompute::internal {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::DiagnosticLogger;
using ::fcp::client::diagnostics::NoDiagnostics;
using ::fcp::client::diagnostics::RecordingDiagnosticLogger;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Optional;
using ::testing::SizeIs;

TEST(PrivacyIdSeedTest, CreatesASeedOnFirstUseAndKeepsIt) {
  InMemoryClientStateStore store;
  RecordingDiagnosticLogger logger;
  FCP_ASSERT_OK_AND_ASSIGN(std::string seed,
                           GetOrCreatePrivacyIdSeed(store, logger));
  EXPECT_THAT(seed, SizeIs(kPrivacyIdSeedSize));
  EXPECT_THAT(GetOrCreatePrivacyIdSeed(store, logger), IsOkAndHolds(seed));
  EXPECT_THAT(logger.codes(), IsEmpty());
  // It's kept in the store.
  FCP_ASSERT_OK_AND_ASSIGN(ClientState state, store.Read());
  EXPECT_THAT(state.privacy_id_seed, Optional(seed));
}

TEST(PrivacyIdSeedTest, NewSeedsDiffer) {
  InMemoryClientStateStore first_store;
  InMemoryClientStateStore second_store;
  FCP_ASSERT_OK_AND_ASSIGN(
      std::string first_seed,
      GetOrCreatePrivacyIdSeed(first_store, NoDiagnostics()));
  FCP_ASSERT_OK_AND_ASSIGN(
      std::string second_seed,
      GetOrCreatePrivacyIdSeed(second_store, NoDiagnostics()));
  EXPECT_NE(first_seed, second_seed);
  EXPECT_NE(first_seed, std::string(kPrivacyIdSeedSize, '\0'));
}

TEST(PrivacyIdSeedTest, KeepsAnExistingSeed) {
  InMemoryClientStateStore store;
  const std::string existing(kPrivacyIdSeedSize, 'x');
  ASSERT_THAT(
      store.Update(
          [&existing](ClientState& state) { state.privacy_id_seed = existing; },
          NoDiagnostics()),
      IsOk());
  EXPECT_THAT(GetOrCreatePrivacyIdSeed(store, NoDiagnostics()),
              IsOkAndHolds(existing));
}

TEST(PrivacyIdSeedTest, ReplacesASeedOfTheWrongSize) {
  for (const std::string& corrupt :
       {std::string(), std::string("short"),
        std::string(kPrivacyIdSeedSize + 1, 'x')}) {
    SCOPED_TRACE(corrupt.size());
    InMemoryClientStateStore store;
    ASSERT_THAT(
        store.Update(
            [&corrupt](ClientState& state) { state.privacy_id_seed = corrupt; },
            NoDiagnostics()),
        IsOk());
    RecordingDiagnosticLogger logger;
    FCP_ASSERT_OK_AND_ASSIGN(std::string seed,
                             GetOrCreatePrivacyIdSeed(store, logger));
    EXPECT_EQ(seed.size(), kPrivacyIdSeedSize);
    EXPECT_NE(seed, corrupt);
    // The new seed is kept.
    EXPECT_THAT(GetOrCreatePrivacyIdSeed(store, logger), IsOkAndHolds(seed));
    EXPECT_THAT(logger.codes(),
                ElementsAre(DiagnosticCode::kInfoCorruptPrivacyIdSeedReplaced));
  }
}

class FailingStore : public ClientStateStore {
 public:
  absl::StatusOr<ClientState> Read() override {
    return absl::UnavailableError("disk error");
  }
  absl::StatusOr<ClientState> Update(absl::FunctionRef<void(ClientState&)>,
                                     DiagnosticLogger&) override {
    return absl::UnavailableError("disk error");
  }
};

TEST(PrivacyIdSeedTest, StoreErrorsArePropagated) {
  FailingStore store;
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(GetOrCreatePrivacyIdSeed(store, logger),
              StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_THAT(logger.codes(), IsEmpty());
}

// A store that runs the update on its initial state, then returns that state
// without the seed, as if it had lost it.
class ForgetfulStore : public ClientStateStore {
 public:
  explicit ForgetfulStore(ClientState initial_state = ClientState())
      : initial_state_(std::move(initial_state)) {}

  absl::StatusOr<ClientState> Read() override { return initial_state_; }
  absl::StatusOr<ClientState> Update(
      absl::FunctionRef<void(ClientState&)> update,
      DiagnosticLogger&) override {
    ClientState state = initial_state_;
    update(state);
    state.privacy_id_seed.reset();
    return state;
  }

 private:
  const ClientState initial_state_;
};

TEST(PrivacyIdSeedTest, AStoreThatDoesNotKeepTheSeedIsAnError) {
  ForgetfulStore store;
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(GetOrCreatePrivacyIdSeed(store, logger),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("no valid privacy ID seed")));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorPrivacyIdSeedCreation));
}

TEST(PrivacyIdSeedTest, ALostReplacementIsNotLoggedAsReplaced) {
  ForgetfulStore store(ClientState{.privacy_id_seed = "too short"});
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(GetOrCreatePrivacyIdSeed(store, logger),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorPrivacyIdSeedCreation));
}

// An InMemoryClientStateStore that counts its updates.
class CountingStore : public ClientStateStore {
 public:
  absl::StatusOr<ClientState> Read() override { return store_.Read(); }
  absl::StatusOr<ClientState> Update(
      absl::FunctionRef<void(ClientState&)> update,
      DiagnosticLogger& logger) override {
    ++updates_;
    return store_.Update(update, logger);
  }
  int updates() const { return updates_; }

 private:
  InMemoryClientStateStore store_;
  int updates_ = 0;
};

TEST(PrivacyIdSeedTest, AnExistingSeedIsOnlyRead) {
  CountingStore store;
  FCP_ASSERT_OK_AND_ASSIGN(std::string seed,
                           GetOrCreatePrivacyIdSeed(store, NoDiagnostics()));
  EXPECT_EQ(store.updates(), 1);
  EXPECT_THAT(GetOrCreatePrivacyIdSeed(store, NoDiagnostics()),
              IsOkAndHolds(seed));
  EXPECT_EQ(store.updates(), 1);
}

}  // namespace
}  // namespace fcp::client::confidentialcompute::internal
