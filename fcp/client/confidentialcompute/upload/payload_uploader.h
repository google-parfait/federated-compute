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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_UPLOAD_PAYLOAD_UPLOADER_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_UPLOAD_PAYLOAD_UPLOADER_H_

#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/encode/encoded_payload.h"
#include "fcp/client/confidentialcompute/upload/payload_upload_result.h"

namespace fcp::client::confidentialcompute {

// Uploads an encoded payload to its workload set's single-use upload session.
// Implementations must be thread-safe so a single uploader can be shared across
// loggers and called concurrently from multiple threads.
class PayloadUploader {
 public:
  virtual ~PayloadUploader() = default;

  // Uploads `payload` and reports whether the server stored it. Blocking.
  //
  // Each workload set's upload session is single-use: call at most once per
  // fetched workload set. Returns kNotStored only when the server definitely
  // did not store the payload.
  //
  // Implementations may honor `token` before sending the payload (returning
  // kNotStored with CANCELLED), but must not interrupt an in-flight upload
  // once sending the blob starts through submitting it. Logs diagnostic codes
  // on non-cancellation failures.
  virtual PayloadUploadResult Upload(const EncodedPayload& payload,
                                     const CancellationToken& token) = 0;
};

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_UPLOAD_PAYLOAD_UPLOADER_H_
