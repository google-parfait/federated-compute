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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_FETCH_INTERNAL_START_DATA_UPLOAD_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_FETCH_INTERNAL_START_DATA_UPLOAD_H_

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"
#include "fcp/client/confidentialcompute/http/http_client.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/protos/federatedcompute/common.pb.h"
#include "fcp/protos/federatedcompute/confidential_encryption_config.pb.h"

namespace fcp::client::confidentialcompute::internal {

struct StartDataUploadParams {
  absl::string_view api_key;
  bool allow_localhost = false;
};

// Open upload session credentials and unverified encryption config returned by
// StartDataUpload().
struct UploadSession {
  UploadTokens tokens;
  google::internal::federatedcompute::v1::ConfidentialEncryptionConfig
      encryption_config;
};

// Opens a confidential aggregation upload session for `aggregation_id` and
// fetches its encryption config. If opening succeeds but a subsequent step
// fails without caller cancellation, sends a best-effort abort for the session.
//
// `aggregation_data_forwarding_info` must already have a resolved absolute URI
// prefix; it is used both for `:startdataupload` and as the base URI when
// resolving the two `ForwardingInfo` fields in `UploadSession::tokens`.
//
// Non-cancellation failures log one diagnostic code to `logger`; caller
// cancellation and best-effort abort failures log nothing.
absl::StatusOr<UploadSession> StartDataUpload(
    const StartDataUploadParams& params, HttpClient& http_client,
    absl::string_view aggregation_id, absl::string_view authorization_token,
    const google::internal::federatedcompute::v1::ForwardingInfo&
        aggregation_data_forwarding_info,
    const CancellationToken& token, diagnostics::DiagnosticLogger& logger);

}  // namespace fcp::client::confidentialcompute::internal

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_FETCH_INTERNAL_START_DATA_UPLOAD_H_
