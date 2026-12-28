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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_UPLOAD_CONFIDENTIAL_COMPUTE_PAYLOAD_UPLOADER_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_UPLOAD_CONFIDENTIAL_COMPUTE_PAYLOAD_UPLOADER_H_

#include <memory>
#include <string>

#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/encode/encoded_payload.h"
#include "fcp/client/confidentialcompute/http/http_client_factory.h"
#include "fcp/client/confidentialcompute/upload/payload_upload_result.h"
#include "fcp/client/confidentialcompute/upload/payload_uploader.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"

namespace fcp::client::confidentialcompute {

// PayloadUploader implementation for confidential aggregation over the
// Federated Compute HTTP protocol. Uploads the encrypted blob via ByteStream
// and submits the aggregation result. Sends a best-effort session abort on
// pre-send request-creation or URI-validation failures (returning kNotStored)
// and on unknown-outcome blob upload failures, with no abort on HTTP 403/409
// blob rejections or `:submit` failures. Thread-safe if its injected
// dependencies are thread-safe.
class ConfidentialComputePayloadUploader : public PayloadUploader {
 public:
  struct Params {
    // Optional. Sent in the x-goog-api-key header when non-empty.
    std::string api_key;
    // Required. Called once per Upload().
    std::shared_ptr<HttpClientFactory> http_client_factory;
    // Optional. Defaults to a no-op logger when null.
    std::shared_ptr<diagnostics::DiagnosticLogger> diagnostic_logger;
    // Whether to permit http://localhost endpoints (for local tests).
    bool allow_localhost = false;
  };

  // If `http_client_factory` is missing, Upload() returns kNotStored with
  // FAILED_PRECONDITION.
  explicit ConfidentialComputePayloadUploader(Params params);

  // Validates the upload and submit requests before sending anything, checks
  // `token` before starting the blob upload, then runs the blob upload and
  // submit to completion. Returns kNotStored if nothing was sent or if the
  // server rejected the blob with HTTP 403 or 409; returns kMaybeStored on
  // other upload or submit failures.
  PayloadUploadResult Upload(const EncodedPayload& payload,
                             const CancellationToken& token) override;

 private:
  Params params_;
};

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_UPLOAD_CONFIDENTIAL_COMPUTE_PAYLOAD_UPLOADER_H_
