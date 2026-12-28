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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_UPLOAD_PAYLOAD_UPLOAD_RESULT_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_UPLOAD_PAYLOAD_UPLOAD_RESULT_H_

#include "absl/status/status.h"

namespace fcp::client::confidentialcompute {

// Outcome of an upload attempt, indicating whether the payload's inputs may be
// safely retried.
enum class PayloadUploadOutcome {
  // The payload was uploaded and submitted.
  kUploaded,
  // The upload failed and the server definitely did not store the payload; its
  // inputs may be uploaded again.
  kNotStored,
  // The upload failed, but the server may have stored the payload; its inputs
  // must be treated as contributed and not uploaded again to the same workload
  // set.
  kMaybeStored,
};

struct PayloadUploadResult {
  PayloadUploadOutcome outcome = PayloadUploadOutcome::kNotStored;
  // OK for kUploaded; otherwise the error that stopped the upload.
  absl::Status status;
};

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_UPLOAD_PAYLOAD_UPLOAD_RESULT_H_
