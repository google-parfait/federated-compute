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
#include "fcp/client/confidentialcompute/fetch/internal/start_data_upload.h"

#include <memory>
#include <string>
#include <utility>

#include "google/longrunning/operations.pb.h"
#include "google/protobuf/any.pb.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"
#include "fcp/client/confidentialcompute/http/http_client.h"
#include "fcp/client/confidentialcompute/internal/http/http_util.h"
#include "fcp/client/confidentialcompute/internal/http/protocol.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/client/http/http_client_util.h"
#include "fcp/protos/federatedcompute/common.pb.h"
#include "fcp/protos/federatedcompute/confidential_aggregations.pb.h"
#include "fcp/protos/federatedcompute/confidential_encryption_config.pb.h"

namespace fcp::client::confidentialcompute::internal {
namespace {

using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::DiagnosticLogger;
using ::fcp::client::http::EncodeUriSinglePathSegment;
using ::google::internal::federatedcompute::v1::ForwardingInfo;
using ::google::internal::federatedcompute::v1::
    StartConfidentialAggregationDataUploadRequest;
using ::google::internal::federatedcompute::v1::
    StartConfidentialAggregationDataUploadResponse;
using ::google::longrunning::Operation;

absl::StatusOr<StartConfidentialAggregationDataUploadResponse>
RequestAndPollStartUpload(
    const StartDataUploadParams& params, HttpClient& http_client,
    absl::string_view aggregation_id, absl::string_view authorization_token,
    const ForwardingInfo& aggregation_data_forwarding_info,
    const CancellationToken& token, DiagnosticLogger& logger) {
  // EncodeUriSinglePathSegment leaves "." and ".." unencoded, so reject them
  // explicitly to prevent a malformed aggregation_id from traversing out of
  // /v1/confidentialaggregations/.
  if (aggregation_id.empty() || aggregation_id == "." ||
      aggregation_id == ".." || authorization_token.empty()) {
    logger.LogCode(DiagnosticCode::kErrorRequestCreation);
    return absl::InvalidArgumentError(
        "StartDataUpload requires valid aggregation_id and "
        "authorization_token");
  }
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<ProtocolRequestCreator> request_creator,
      CheckRequestCreation(
          ProtocolRequestCreator::Create(params.api_key,
                                         aggregation_data_forwarding_info),
          logger));

  ABSL_ASSIGN_OR_RETURN(
      std::string encoded_aggregation_id,
      CheckRequestCreation(EncodeUriSinglePathSegment(aggregation_id), logger));
  ABSL_ASSIGN_OR_RETURN(
      std::string encoded_auth_token,
      CheckRequestCreation(EncodeUriSinglePathSegment(authorization_token),
                           logger));
  std::string uri_suffix = absl::Substitute(
      "/v1/confidentialaggregations/$0/clients/$1:startdataupload",
      encoded_aggregation_id, encoded_auth_token);

  StartConfidentialAggregationDataUploadRequest start_request;
  start_request.set_aggregation_id(aggregation_id);
  ABSL_ASSIGN_OR_RETURN(
      BufferedResponse http_response,
      PerformProtocolRequest(
          http_client, params.allow_localhost, *request_creator, uri_suffix, {},
          HttpRequest::Method::kPost, start_request.SerializeAsString(),
          /*is_protobuf_encoded=*/true, token, logger));

  Operation initial_operation;
  if (!initial_operation.ParseFromString(http_response.body)) {
    return InvalidResponseError(
        "Failed to parse StartConfidentialAggregationDataUpload Operation",
        logger);
  }

  ABSL_ASSIGN_OR_RETURN(
      Operation done_operation,
      PollOperationUntilDone(http_client, params.allow_localhost,
                             *request_creator, std::move(initial_operation),
                             token, logger));

  StartConfidentialAggregationDataUploadResponse start_response;
  if (!done_operation.response().UnpackTo(&start_response)) {
    return InvalidResponseError(
        "Failed to unpack StartConfidentialAggregationDataUploadResponse",
        logger);
  }
  return start_response;
}

absl::Status PopulateOpenSession(
    const StartDataUploadParams& params, HttpClient& http_client,
    absl::string_view base_uri,
    const StartConfidentialAggregationDataUploadResponse& start_response,
    const CancellationToken& token, DiagnosticLogger& logger,
    UploadSession& session) {
  if (start_response.resource().resource_name().empty()) {
    return MissingFieldError(
        "StartConfidentialAggregationDataUploadResponse missing resource_name",
        logger);
  }
  session.tokens.resource_name = start_response.resource().resource_name();

  ABSL_ASSIGN_OR_RETURN(
      session.tokens.data_upload_forwarding_info,
      ResolveForwardingInfo(
          base_uri, start_response.resource().data_upload_forwarding_info(),
          logger));

  ABSL_ASSIGN_OR_RETURN(
      std::string serialized_config,
      FetchResource(http_client, params.allow_localhost,
                    start_response.encryption_config(), token, logger));
  if (serialized_config.empty()) {
    return MissingFieldError(
        "StartConfidentialAggregationDataUploadResponse missing "
        "encryption_config",
        logger);
  }
  if (!session.encryption_config.ParseFromString(serialized_config)) {
    return InvalidResponseError("Failed to parse ConfidentialEncryptionConfig",
                                logger);
  }
  if (!session.encryption_config.has_encryption_key()) {
    return MissingFieldError(
        "ConfidentialEncryptionConfig missing encryption_key", logger);
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<UploadSession> StartDataUpload(
    const StartDataUploadParams& params, HttpClient& http_client,
    absl::string_view aggregation_id, absl::string_view authorization_token,
    const ForwardingInfo& aggregation_data_forwarding_info,
    const CancellationToken& token, DiagnosticLogger& logger) {
  ABSL_ASSIGN_OR_RETURN(
      StartConfidentialAggregationDataUploadResponse start_response,
      RequestAndPollStartUpload(
          params, http_client, aggregation_id, authorization_token,
          aggregation_data_forwarding_info, token, logger));

  if (start_response.client_token().empty()) {
    return MissingFieldError(
        "StartConfidentialAggregationDataUploadResponse missing client_token",
        logger);
  }

  ABSL_ASSIGN_OR_RETURN(
      ForwardingInfo protocol_forwarding_info,
      ResolveForwardingInfo(
          aggregation_data_forwarding_info.target_uri_prefix(),
          start_response.aggregation_protocol_forwarding_info(), logger));

  UploadSession session;
  session.tokens.aggregation_id = std::string(aggregation_id);
  session.tokens.client_token = start_response.client_token();
  session.tokens.aggregation_protocol_forwarding_info =
      std::move(protocol_forwarding_info);

  absl::Status status = PopulateOpenSession(
      params, http_client, aggregation_data_forwarding_info.target_uri_prefix(),
      start_response, token, logger, session);
  if (!status.ok()) {
    if (!token.IsCanceled()) {
      AbortSession(http_client, params.allow_localhost, params.api_key,
                   session.tokens.aggregation_protocol_forwarding_info,
                   session.tokens.aggregation_id, session.tokens.client_token,
                   status, token);
    }
    return status;
  }
  return session;
}

}  // namespace fcp::client::confidentialcompute::internal
