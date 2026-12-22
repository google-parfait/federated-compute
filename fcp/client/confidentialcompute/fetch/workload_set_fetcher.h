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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_FETCH_WORKLOAD_SET_FETCHER_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_FETCH_WORKLOAD_SET_FETCHER_H_

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"

namespace fcp::client::confidentialcompute {

// Discovers workload sets the device may upload to and opens their upload
// sessions. Implementations must be thread-safe so a single fetcher can be
// shared across loggers and called concurrently from multiple threads.
class WorkloadSetFetcher {
 public:
  virtual ~WorkloadSetFetcher() = default;

  // Checks in for `log_source_name` and returns the workload sets ready for
  // encoding and upload. Blocking.
  //
  // Each returned WorkloadSet has an open upload session and unverified
  // encryption key material that must be verified before encrypting.
  //
  // Server check-in rejection returns OK with an empty FetchResult. A non-OK
  // status is returned only when the check-in itself fails or is canceled.
  // Post-check-in failures or cancellations before individual workload sets
  // arrive (such as attestation measurement or multiple task assignment) return
  // OK with an empty-`name` entry in `failed_workload_sets`. Individual
  // workload sets that fail to prepare or are skipped due to cancellation are
  // likewise reported in `failed_workload_sets` rather than failing the others.
  //
  // Honors `token` for cooperative cancellation. Implementations log at most
  // one cause diagnostic code per non-cancellation failure and none on
  // cancellation.
  virtual absl::StatusOr<FetchResult> Fetch(absl::string_view log_source_name,
                                            const CancellationToken& token) = 0;
};

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_FETCH_WORKLOAD_SET_FETCHER_H_
