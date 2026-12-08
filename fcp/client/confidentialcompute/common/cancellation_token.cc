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

#include "absl/base/no_destructor.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"

namespace fcp::client::confidentialcompute {

void CancellationToken::Cancel() {
  absl::MutexLock lock(mutex_);
  canceled_ = true;
}

bool CancellationToken::IsCanceled() const {
  absl::MutexLock lock(mutex_);
  return canceled_;
}

bool CancellationToken::WaitForCancellation(absl::Duration timeout) const {
  absl::MutexLock lock(mutex_);
  return mutex_.AwaitWithTimeout(absl::Condition(&canceled_), timeout);
}

const CancellationToken& CancellationToken::Never() {
  static const absl::NoDestructor<CancellationToken> kNever;
  return *kNever;
}

}  // namespace fcp::client::confidentialcompute
