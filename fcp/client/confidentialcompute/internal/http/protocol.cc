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
#include "fcp/client/confidentialcompute/internal/http/protocol.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "google/longrunning/operations.pb.h"
#include "google/rpc/status.pb.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/escaping.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "absl/strings/substitute.h"
#include "absl/time/time.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/http/http_client.h"
#include "fcp/client/confidentialcompute/http/http_helpers.h"
#include "fcp/client/confidentialcompute/internal/http/bounded_gunzip.h"
#include "fcp/client/confidentialcompute/internal/http/http_util.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/client/http/http_client_util.h"
#include "fcp/protos/federatedcompute/common.pb.h"
#include "fcp/protos/federatedcompute/confidential_aggregations.pb.h"

namespace fcp::client::confidentialcompute::internal {
namespace {

using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::DiagnosticLogger;
using ::fcp::client::http::EncodeUriMultiplePathSegments;
using ::fcp::client::http::EncodeUriSinglePathSegment;
using ::fcp::client::http::JoinBaseUriWithSuffix;
using ::google::internal::federatedcompute::v1::
    AbortConfidentialAggregationRequest;
using ::google::internal::federatedcompute::v1::ForwardingInfo;
using ::google::internal::federatedcompute::v1::Resource;
using ::google::internal::federatedcompute::v1::ResourceCompressionFormat;

constexpr absl::string_view kApiKeyHeader = "x-goog-api-key";
constexpr absl::string_view kContentTypeHeader = "Content-Type";
constexpr absl::string_view kProtobufContentType = "application/x-protobuf";
constexpr absl::string_view kClientDecodedGzipSuffix = "+gzip";

// RFC 9110 token character (tchar).
bool IsTokenChar(char c) {
  return absl::ascii_isalnum(static_cast<unsigned char>(c)) ||
         absl::StrContains("!#$%&'*+-.^_`|~", c);
}

bool IsValidHeaderValue(absl::string_view value) {
  for (const char c : value) {
    if ((static_cast<unsigned char>(c) < 0x20 && c != '\t') || c == 0x7f) {
      return false;
    }
  }
  return true;
}

absl::Status CheckHeaders(const HeaderList& headers, bool allow_content_type) {
  bool saw_content_type = false;
  for (const auto& [name, value] : headers) {
    if (name.empty() || !std::all_of(name.begin(), name.end(), IsTokenChar)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Invalid request header name \"", absl::CHexEscape(name), "\""));
    }
    if (!IsValidHeaderValue(value)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid value for request header ", name));
    }
    if (IsFramingHeader(name)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Requests can't set the framing header ", name));
    }
    if (absl::EqualsIgnoreCase(name, kApiKeyHeader) ||
        absl::EqualsIgnoreCase(name, "Host")) {
      return absl::InvalidArgumentError(
          absl::StrCat("Extra request headers can't set ", name));
    }
    if (absl::EqualsIgnoreCase(name, kContentTypeHeader)) {
      if (!allow_content_type) {
        return absl::InvalidArgumentError(
            absl::StrCat("Extra request headers can't set ", name));
      }
      if (saw_content_type) {
        return absl::InvalidArgumentError(
            "Requests can't set duplicate Content-Type headers");
      }
      saw_content_type = true;
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateBaseUri(absl::string_view base_uri) {
  if (base_uri.empty()) {
    return absl::InvalidArgumentError("Base URI must not be empty");
  }
  if (base_uri.find_first_of("?#") != absl::string_view::npos) {
    return absl::InvalidArgumentError(
        "Base URI must not contain a query or fragment");
  }
  size_t scheme_end = base_uri.find("://");
  if (scheme_end != absl::string_view::npos &&
      (scheme_end + 3 >= base_uri.size() || base_uri[scheme_end + 3] == '/')) {
    return absl::InvalidArgumentError("Base URI has an empty authority");
  }
  return absl::OkStatus();
}

absl::Status ValidateOperationName(absl::string_view operation_name) {
  constexpr absl::string_view kPrefix = "operations/";
  absl::string_view rest = operation_name;
  if (!absl::ConsumePrefix(&rest, kPrefix) || rest.empty()) {
    return absl::InvalidArgumentError(
        "Operation names must start with \"operations/\" and have a suffix");
  }
  for (const char c : rest) {
    const unsigned char byte = static_cast<unsigned char>(c);
    if (byte <= 0x20 || byte >= 0x7f || c == '?' || c == '#' || c == '\\') {
      return absl::InvalidArgumentError(
          "Operation name contains an invalid character");
    }
  }
  for (absl::string_view segment : absl::StrSplit(rest, '/')) {
    if (segment.empty() || segment == "." || segment == "..") {
      return absl::InvalidArgumentError(
          "Operation name contains an empty, \".\" or \"..\" path segment");
    }
  }
  return absl::OkStatus();
}

}  // namespace

ProtocolRequestCreator::ProtocolRequestCreator(std::string base_uri,
                                               std::string api_key,
                                               HeaderList headers)
    : base_uri_(std::move(base_uri)),
      api_key_(std::move(api_key)),
      headers_(std::move(headers)) {}

absl::StatusOr<std::unique_ptr<ProtocolRequestCreator>>
ProtocolRequestCreator::Create(absl::string_view api_key,
                               const ForwardingInfo& forwarding_info) {
  ABSL_RETURN_IF_ERROR(ValidateBaseUri(forwarding_info.target_uri_prefix()));
  HeaderList headers(forwarding_info.extra_request_headers().begin(),
                     forwarding_info.extra_request_headers().end());
  return std::make_unique<ProtocolRequestCreator>(
      forwarding_info.target_uri_prefix(), std::string(api_key),
      std::move(headers));
}

absl::StatusOr<BufferedRequest> ProtocolRequestCreator::CreateRequest(
    absl::string_view uri_path_suffix, const QueryParams& params,
    HttpRequest::Method method, std::string body, bool is_protobuf_encoded,
    const HeaderList& additional_headers) const {
  ABSL_RETURN_IF_ERROR(ValidateBaseUri(base_uri_));
  if (!IsValidHeaderValue(api_key_)) {
    return absl::InvalidArgumentError("Invalid API key header value");
  }
  if (method == HttpRequest::Method::kGet && !body.empty()) {
    return absl::InvalidArgumentError("GET requests can't have a body");
  }
  ABSL_RETURN_IF_ERROR(CheckHeaders(headers_, /*allow_content_type=*/false));
  ABSL_RETURN_IF_ERROR(CheckHeaders(
      additional_headers,
      /*allow_content_type=*/!(is_protobuf_encoded && !body.empty())));
  BufferedRequest request;
  request.method = method;
  request.headers = headers_;
  request.headers.push_back({std::string(kApiKeyHeader), api_key_});
  QueryParams all_params = params;
  if (is_protobuf_encoded) {
    if (!body.empty()) {
      request.headers.push_back(
          {std::string(kContentTypeHeader), std::string(kProtobufContentType)});
    }
    // "$alt" is a Google API system parameter, pre-percent-encoded as "%24alt".
    all_params["%24alt"] = "proto";
  }
  request.headers.insert(request.headers.end(), additional_headers.begin(),
                         additional_headers.end());
  std::string suffix(uri_path_suffix);
  if (!all_params.empty()) {
    absl::StrAppend(&suffix, "?",
                    absl::StrJoin(all_params, "&", absl::PairFormatter("=")));
  }
  ABSL_ASSIGN_OR_RETURN(request.uri, JoinBaseUriWithSuffix(base_uri_, suffix));
  if (method != HttpRequest::Method::kGet) {
    request.body = std::move(body);
  }
  return request;
}

absl::StatusOr<BufferedRequest>
ProtocolRequestCreator::CreateGetOperationRequest(
    absl::string_view operation_name) const {
  ABSL_RETURN_IF_ERROR(ValidateOperationName(operation_name));
  ABSL_ASSIGN_OR_RETURN(std::string encoded_operation_name,
                        EncodeUriMultiplePathSegments(operation_name));
  return CreateRequest(absl::StrCat("/v1/", encoded_operation_name), {},
                       HttpRequest::Method::kGet, "",
                       /*is_protobuf_encoded=*/true);
}

absl::Status InvalidResponseError(absl::string_view message,
                                  DiagnosticLogger& logger) {
  logger.LogCode(DiagnosticCode::kErrorInvalidResponse);
  return absl::InvalidArgumentError(message);
}

absl::Status MissingFieldError(absl::string_view message,
                               DiagnosticLogger& logger) {
  logger.LogCode(DiagnosticCode::kErrorResponseMissingField);
  return absl::InvalidArgumentError(message);
}

absl::StatusOr<BufferedResponse> PerformProtocolRequest(
    HttpClient& http_client, bool allow_localhost,
    const ProtocolRequestCreator& request_creator, absl::string_view uri_suffix,
    const QueryParams& query_params, HttpRequest::Method method,
    std::string request_body, bool is_protobuf_encoded,
    const CancellationToken& token, DiagnosticLogger& logger) {
  ABSL_ASSIGN_OR_RETURN(
      BufferedRequest request,
      CheckRequestCreation(request_creator.CreateRequest(
                               uri_suffix, query_params, method,
                               std::move(request_body), is_protobuf_encoded),
                           logger));
  ABSL_ASSIGN_OR_RETURN(BufferedResponse response,
                        PerformHttpRequest(http_client, allow_localhost,
                                           std::move(request), token, logger));
  ABSL_RETURN_IF_ERROR(CheckHttpStatus(response, logger));
  return response;
}

absl::StatusOr<google::longrunning::Operation> PollOperationUntilDone(
    HttpClient& http_client, bool allow_localhost,
    const ProtocolRequestCreator& request_creator,
    google::longrunning::Operation initial_operation,
    const CancellationToken& token, DiagnosticLogger& logger,
    absl::Duration polling_interval, int max_poll_attempts) {
  google::longrunning::Operation operation = std::move(initial_operation);
  for (int attempt = 0; !operation.done(); ++attempt) {
    if (operation.name().empty()) {
      return MissingFieldError("Pending operation without a name", logger);
    }
    if (absl::Status status = ValidateOperationName(operation.name());
        !status.ok()) {
      logger.LogCode(DiagnosticCode::kErrorRequestCreation);
      return status;
    }
    if (attempt >= max_poll_attempts) {
      logger.LogCode(DiagnosticCode::kErrorOperationTimeout);
      return absl::DeadlineExceededError(
          absl::StrCat("Operation ", operation.name(), " not done after ",
                       max_poll_attempts, " polls"));
    }
    if (token.WaitForCancellation(polling_interval)) {
      return absl::CancelledError(
          absl::StrCat("Canceled while polling operation ", operation.name()));
    }
    ABSL_ASSIGN_OR_RETURN(
        BufferedRequest request,
        CheckRequestCreation(
            request_creator.CreateGetOperationRequest(operation.name()),
            logger));
    ABSL_ASSIGN_OR_RETURN(
        BufferedResponse response,
        PerformHttpRequest(http_client, allow_localhost, std::move(request),
                           token, logger));
    ABSL_RETURN_IF_ERROR(CheckHttpStatus(response, logger));
    if (!operation.ParseFromString(response.body)) {
      return InvalidResponseError("Failed to parse Operation proto", logger);
    }
  }
  if (operation.has_error()) {
    // An "error" with code OK would become an OK status inside the StatusOr.
    if (operation.error().code() == 0) {
      return InvalidResponseError("Operation failed with an OK status code",
                                  logger);
    }
    logger.LogCode(DiagnosticCode::kErrorOperationFailed);
    absl::Status status =
        fcp::client::http::ConvertRpcStatusToAbslStatus(operation.error());
    return absl::Status(status.code(),
                        status.message().empty()
                            ? std::string()
                            : SanitizeErrorText(status.message()));
  }
  if (!operation.has_response()) {
    return MissingFieldError("Operation completed without response", logger);
  }
  return operation;
}

absl::StatusOr<std::string> FetchResource(HttpClient& http_client,
                                          bool allow_localhost,
                                          const Resource& resource,
                                          const CancellationToken& token,
                                          DiagnosticLogger& logger) {
  auto gunzip =
      [&logger](absl::string_view data) -> absl::StatusOr<std::string> {
    absl::StatusOr<std::string> uncompressed = BoundedGunzip(data);
    if (absl::IsResourceExhausted(uncompressed.status())) {
      logger.LogCode(DiagnosticCode::kErrorResourceDecompressedTooLarge);
    } else if (!uncompressed.ok()) {
      logger.LogCode(DiagnosticCode::kErrorResourceDecompression);
      return absl::InvalidArgumentError(uncompressed.status().message());
    }
    return uncompressed;
  };
  switch (resource.resource_case()) {
    case Resource::RESOURCE_NOT_SET:
      return "";
    case Resource::kInlineResource: {
      const ResourceCompressionFormat compression_format =
          resource.inline_resource().compression_format();
      if (compression_format ==
          ResourceCompressionFormat::RESOURCE_COMPRESSION_FORMAT_GZIP) {
        return gunzip(std::string(resource.inline_resource().data()));
      }
      if (compression_format !=
          ResourceCompressionFormat::RESOURCE_COMPRESSION_FORMAT_UNSPECIFIED) {
        return InvalidResponseError(
            "Unknown inline resource compression format", logger);
      }
      return std::string(resource.inline_resource().data());
    }
    case Resource::kUri: {
      if (resource.uri().empty()) {
        return InvalidResponseError("Resource URI is empty", logger);
      }
      BufferedRequest request;
      request.uri = resource.uri();
      request.method = HttpRequest::Method::kGet;
      ABSL_ASSIGN_OR_RETURN(
          BufferedResponse response,
          PerformHttpRequest(http_client, allow_localhost, std::move(request),
                             token, logger));
      ABSL_RETURN_IF_ERROR(CheckHttpStatus(response, logger));
      // A "+gzip" content type is the resource's format, not HTTP-level
      // compression: the HttpClient doesn't decode it.
      std::optional<std::string> content_type =
          FindHeader(response.headers, kContentTypeHeader);
      const absl::string_view media_type =
          content_type.has_value()
              ? absl::StripAsciiWhitespace(
                    absl::string_view(*content_type)
                        .substr(0, content_type->find(';')))
              : absl::string_view();
      if (absl::EndsWithIgnoreCase(media_type, kClientDecodedGzipSuffix)) {
        return gunzip(response.body);
      }
      return std::move(response.body);
    }
  }
  return InvalidResponseError("Unknown Resource kind", logger);
}

void AddSupportedResourceCompressionFormats(
    google::internal::federatedcompute::v1::ResourceCapabilities&
        capabilities) {
  capabilities.add_supported_compression_formats(
      ResourceCompressionFormat::RESOURCE_COMPRESSION_FORMAT_GZIP);
}

absl::StatusOr<ForwardingInfo> ResolveForwardingInfo(
    absl::string_view previous_uri, ForwardingInfo forwarding_info,
    DiagnosticLogger& logger) {
  const std::string& prefix = forwarding_info.target_uri_prefix();
  if (prefix.empty()) {
    return MissingFieldError("Missing ForwardingInfo.target_uri_prefix",
                             logger);
  }
  if (prefix[0] == '/') {
    if (absl::StartsWith(prefix, "//")) {
      return InvalidResponseError(
          "ForwardingInfo.target_uri_prefix must not be protocol-relative",
          logger);
    }
    size_t authority_start = previous_uri.find("//");
    if (authority_start == absl::string_view::npos) {
      return InvalidResponseError(
          "Previous URI has no authority for relative ForwardingInfo", logger);
    }
    size_t path_start = previous_uri.find_first_of("/?#", authority_start + 2);
    absl::string_view origin = previous_uri.substr(0, path_start);
    if (origin.size() <= authority_start + 2) {
      return InvalidResponseError(
          "Previous URI has empty authority for relative ForwardingInfo",
          logger);
    }
    forwarding_info.set_target_uri_prefix(absl::StrCat(origin, prefix));
  }
  return forwarding_info;
}

void AbortSession(HttpClient& http_client, bool allow_localhost,
                  absl::string_view api_key,
                  const ForwardingInfo& aggregation_protocol_forwarding_info,
                  absl::string_view aggregation_id,
                  absl::string_view client_token, const absl::Status& reason,
                  const CancellationToken& token) {
  if (aggregation_id.empty() || aggregation_id == "." ||
      aggregation_id == ".." || client_token.empty()) {
    return;
  }
  diagnostics::NoOpDiagnosticLogger no_logger;
  absl::Status status = [&]() -> absl::Status {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<ProtocolRequestCreator> request_creator,
        ProtocolRequestCreator::Create(api_key,
                                       aggregation_protocol_forwarding_info));
    ABSL_ASSIGN_OR_RETURN(std::string encoded_aggregation_id,
                          EncodeUriSinglePathSegment(aggregation_id));
    ABSL_ASSIGN_OR_RETURN(std::string encoded_client_token,
                          EncodeUriSinglePathSegment(client_token));
    std::string abort_uri_suffix =
        absl::Substitute("/v1/confidentialaggregations/$0/clients/$1:abort",
                         encoded_aggregation_id, encoded_client_token);
    // Only the code: the message may contain local details.
    AbortConfidentialAggregationRequest request;
    *request.mutable_status() = fcp::client::http::ConvertAbslStatusToRpcStatus(
        absl::Status(reason.code(), ""));
    return PerformProtocolRequest(
               http_client, allow_localhost, *request_creator, abort_uri_suffix,
               {}, HttpRequest::Method::kPost, request.SerializeAsString(),
               /*is_protobuf_encoded=*/true, token, no_logger)
        .status();
  }();
  status.IgnoreError();
}

}  // namespace fcp::client::confidentialcompute::internal
