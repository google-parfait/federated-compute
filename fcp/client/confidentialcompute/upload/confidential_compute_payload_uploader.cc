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
#include "fcp/client/confidentialcompute/upload/confidential_compute_payload_uploader.h"

#include <memory>
#include <string>
#include <utility>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/encode/encoded_payload.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"
#include "fcp/client/confidentialcompute/http/http_client.h"
#include "fcp/client/confidentialcompute/http/http_helpers.h"
#include "fcp/client/confidentialcompute/internal/http/http_util.h"
#include "fcp/client/confidentialcompute/internal/http/protocol.h"
#include "fcp/client/confidentialcompute/upload/payload_upload_result.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/client/http/http_client_util.h"
#include "fcp/protos/federatedcompute/confidential_aggregations.pb.h"

namespace fcp::client::confidentialcompute {
namespace {

using ::fcp::client::confidentialcompute::internal::BufferedRequest;
using ::fcp::client::confidentialcompute::internal::BufferedResponse;
using ::fcp::client::confidentialcompute::internal::CheckHttpStatus;
using ::fcp::client::confidentialcompute::internal::CheckRequestCreation;
using ::fcp::client::confidentialcompute::internal::IsValidMultiSegmentPath;
using ::fcp::client::confidentialcompute::internal::IsValidPathSegment;
using ::fcp::client::confidentialcompute::internal::PerformHttpRequest;
using ::fcp::client::confidentialcompute::internal::ProtocolRequestCreator;
using ::fcp::client::confidentialcompute::internal::RedactUri;
using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::DiagnosticLogger;
using ::fcp::client::diagnostics::NoOpDiagnosticLogger;
using ::fcp::client::http::CreateByteStreamUploadUriSuffix;
using ::fcp::client::http::EncodeUriSinglePathSegment;
using ::google::internal::federatedcompute::v1::
    SubmitConfidentialAggregationResultRequest;

absl::StatusOr<BufferedRequest> BuildUploadRequest(
    absl::string_view api_key, const UploadTokens& tokens,
    absl::string_view encrypted_payload) {
  if (!IsValidPathSegment(tokens.aggregation_id) ||
      !IsValidPathSegment(tokens.client_token) ||
      !IsValidMultiSegmentPath(tokens.resource_name)) {
    return absl::InvalidArgumentError(
        "UploadTokens need valid aggregation_id, client_token and "
        "resource_name");
  }
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<ProtocolRequestCreator> request_creator,
                        ProtocolRequestCreator::Create(
                            api_key, tokens.data_upload_forwarding_info));
  ABSL_ASSIGN_OR_RETURN(std::string upload_uri_suffix,
                        CreateByteStreamUploadUriSuffix(tokens.resource_name));
  return request_creator->CreateRequest(
      upload_uri_suffix, {{"upload_protocol", "raw"}},
      HttpRequest::Method::kPost, std::string(encrypted_payload),
      /*is_protobuf_encoded=*/false,
      {{"Content-Type", "application/octet-stream"}});
}

absl::StatusOr<BufferedRequest> BuildSubmitRequest(absl::string_view api_key,
                                                   const UploadTokens& tokens) {
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<ProtocolRequestCreator> request_creator,
      ProtocolRequestCreator::Create(
          api_key, tokens.aggregation_protocol_forwarding_info));
  ABSL_ASSIGN_OR_RETURN(std::string encoded_aggregation_id,
                        EncodeUriSinglePathSegment(tokens.aggregation_id));
  ABSL_ASSIGN_OR_RETURN(std::string encoded_client_token,
                        EncodeUriSinglePathSegment(tokens.client_token));
  std::string submit_uri_suffix =
      absl::Substitute("/v1/confidentialaggregations/$0/clients/$1:submit",
                       encoded_aggregation_id, encoded_client_token);
  SubmitConfidentialAggregationResultRequest request;
  request.set_resource_name(tokens.resource_name);
  return request_creator->CreateRequest(submit_uri_suffix, {},
                                        HttpRequest::Method::kPost,
                                        request.SerializeAsString(),
                                        /*is_protobuf_encoded=*/true);
}

// Intentionally does not take a CancellationToken: once the blob upload starts,
// it and `:submit` run to completion without honoring cancellation.
PayloadUploadResult UploadAndSubmit(
    HttpClient& client, bool allow_localhost, BufferedRequest upload_request,
    BufferedRequest submit_request,
    absl::FunctionRef<void(const absl::Status&)> abort_session,
    DiagnosticLogger& logger) {
  absl::StatusOr<BufferedResponse> upload_response =
      PerformHttpRequest(client, allow_localhost, std::move(upload_request),
                         CancellationToken::Never(), logger);
  if (!upload_response.ok()) {
    abort_session(upload_response.status());
    return {PayloadUploadOutcome::kMaybeStored, upload_response.status()};
  }
  absl::Status upload_status = CheckHttpStatus(*upload_response, logger);
  if (!upload_status.ok()) {
    // HTTP 409 (conflict/aborted) and HTTP 403 (permission denied, e.g. expired
    // session token) prove the server did not store the blob; nothing to abort.
    if (upload_response->code == 409 || upload_response->code == 403) {
      return {PayloadUploadOutcome::kNotStored, upload_status};
    }
    abort_session(upload_status);
    return {PayloadUploadOutcome::kMaybeStored, upload_status};
  }

  // The blob is stored; a failed submit sends no abort.
  absl::StatusOr<BufferedResponse> submit_response =
      PerformHttpRequest(client, allow_localhost, std::move(submit_request),
                         CancellationToken::Never(), logger);
  if (!submit_response.ok()) {
    return {PayloadUploadOutcome::kMaybeStored, submit_response.status()};
  }
  absl::Status submit_status = CheckHttpStatus(*submit_response, logger);
  if (!submit_status.ok()) {
    return {PayloadUploadOutcome::kMaybeStored, submit_status};
  }
  return {PayloadUploadOutcome::kUploaded, absl::OkStatus()};
}

}  // namespace

ConfidentialComputePayloadUploader::ConfidentialComputePayloadUploader(
    Params params)
    : params_(std::move(params)) {
  if (params_.diagnostic_logger == nullptr) {
    params_.diagnostic_logger = std::make_shared<NoOpDiagnosticLogger>();
  }
}

PayloadUploadResult ConfidentialComputePayloadUploader::Upload(
    const EncodedPayload& payload, const CancellationToken& token) {
  // 1. Validate dependencies and check cancellation before creating a client.
  DiagnosticLogger& logger = *params_.diagnostic_logger;
  if (params_.http_client_factory == nullptr) {
    logger.LogCode(DiagnosticCode::kErrorUploaderMissingDependency);
    return {PayloadUploadOutcome::kNotStored,
            absl::FailedPreconditionError(
                "ConfidentialComputePayloadUploader requires "
                "http_client_factory")};
  }
  if (token.IsCanceled()) {
    return {PayloadUploadOutcome::kNotStored,
            absl::CancelledError("Upload canceled")};
  }
  absl::StatusOr<std::unique_ptr<HttpClient>> http_client =
      internal::CreateHttpClient(*params_.http_client_factory, logger);
  if (!http_client.ok()) {
    return {PayloadUploadOutcome::kNotStored, http_client.status()};
  }
  HttpClient& client = **http_client;

  const UploadTokens& tokens = payload.workload_set().upload_tokens();
  auto abort_session = [&](const absl::Status& reason) {
    if (token.IsCanceled() || !IsValidPathSegment(tokens.aggregation_id) ||
        !IsValidPathSegment(tokens.client_token)) {
      return;
    }
    internal::AbortSession(client, params_.allow_localhost, params_.api_key,
                           tokens.aggregation_protocol_forwarding_info,
                           tokens.aggregation_id, tokens.client_token, reason,
                           token);
  };

  // 2. Build and validate upload and submit requests before sending anything so
  // a failure building `:submit` never strands an already-uploaded blob.
  absl::StatusOr<BufferedRequest> upload_request = CheckRequestCreation(
      BuildUploadRequest(params_.api_key, tokens, payload.encrypted_payload()),
      logger);
  absl::StatusOr<BufferedRequest> submit_request =
      upload_request.ok()
          ? CheckRequestCreation(BuildSubmitRequest(params_.api_key, tokens),
                                 logger)
          : absl::StatusOr<BufferedRequest>(upload_request.status());
  if (!upload_request.ok() || !submit_request.ok()) {
    absl::Status status = !upload_request.ok() ? upload_request.status()
                                               : submit_request.status();
    abort_session(status);
    return {PayloadUploadOutcome::kNotStored, status};
  }
  if (!IsAllowedUri(upload_request->uri, params_.allow_localhost) ||
      !IsAllowedUri(submit_request->uri, params_.allow_localhost)) {
    const std::string& bad_uri =
        !IsAllowedUri(upload_request->uri, params_.allow_localhost)
            ? upload_request->uri
            : submit_request->uri;
    logger.LogCode(DiagnosticCode::kErrorInsecureUri);
    absl::Status status = absl::InvalidArgumentError(absl::StrCat(
        "Disallowed URI: ", absl::Utf8SafeCHexEscape(RedactUri(bad_uri))));
    abort_session(status);
    return {PayloadUploadOutcome::kNotStored, status};
  }

  // 3. Upload blob and submit (point of no return).
  if (token.IsCanceled()) {
    return {PayloadUploadOutcome::kNotStored,
            absl::CancelledError("Upload canceled")};
  }
  return UploadAndSubmit(client, params_.allow_localhost,
                         *std::move(upload_request), *std::move(submit_request),
                         abort_session, logger);
}

}  // namespace fcp::client::confidentialcompute
