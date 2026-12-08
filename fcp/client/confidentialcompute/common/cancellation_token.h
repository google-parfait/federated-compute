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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_COMMON_CANCELLATION_TOKEN_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_COMMON_CANCELLATION_TOKEN_H_

#include "absl/base/thread_annotations.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"

namespace fcp::client::confidentialcompute {

// Lets one party ask another to stop a running operation, e.g. a client asking
// a running upload to stop. The owner calls Cancel(); the operation checks
// IsCanceled() at safe points and while it waits (e.g. for an HTTP response),
// and uses WaitForCancellation() for interruptible sleeps. Cancellation is
// permanent.
//
// Thread-safe. The operation usually takes a `const CancellationToken&`, so it
// can observe but not cancel the token. The token must outlive the calls on
// it.
class CancellationToken {
 public:
  CancellationToken() = default;
  CancellationToken(const CancellationToken&) = delete;
  CancellationToken& operator=(const CancellationToken&) = delete;

  // Marks the token as canceled. Idempotent.
  void Cancel();

  bool IsCanceled() const;

  // Blocks until the token is canceled or `timeout` has passed. Returns
  // whether the token is canceled.
  bool WaitForCancellation(absl::Duration timeout) const;

  // A token that's never canceled.
  static const CancellationToken& Never();

 private:
  mutable absl::Mutex mutex_;
  bool canceled_ ABSL_GUARDED_BY(mutex_) = false;
};

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_COMMON_CANCELLATION_TOKEN_H_
