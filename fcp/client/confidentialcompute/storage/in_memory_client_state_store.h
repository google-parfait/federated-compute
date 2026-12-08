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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_STORAGE_IN_MEMORY_CLIENT_STATE_STORE_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_STORAGE_IN_MEMORY_CLIENT_STATE_STORE_H_

#include "absl/base/thread_annotations.h"
#include "absl/functional/function_ref.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "fcp/client/confidentialcompute/storage/client_state_store.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"

namespace fcp::client::confidentialcompute {

// A ClientStateStore that keeps the state in memory, so it's empty again after
// a restart. Thread-safe. For tests, or clients that don't need the state to
// persist.
class InMemoryClientStateStore : public ClientStateStore {
 public:
  absl::StatusOr<ClientState> Read() override {
    absl::MutexLock lock(mutex_);
    return state_;
  }

  absl::StatusOr<ClientState> Update(
      absl::FunctionRef<void(ClientState&)> update,
      diagnostics::DiagnosticLogger& logger) override {
    absl::MutexLock lock(mutex_);
    update(state_);
    return state_;
  }

 private:
  absl::Mutex mutex_;
  ClientState state_ ABSL_GUARDED_BY(mutex_);
};

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_STORAGE_IN_MEMORY_CLIENT_STATE_STORE_H_
