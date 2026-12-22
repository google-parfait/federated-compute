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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_INTERNAL_HTTP_PROTOCOL_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_INTERNAL_HTTP_PROTOCOL_H_

#include <memory>
#include <string>

#include "google/longrunning/operations.pb.h"
#include "absl/container/btree_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/http/http_client.h"
#include "fcp/client/confidentialcompute/internal/http/http_util.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/protos/federatedcompute/common.pb.h"

namespace fcp::client::confidentialcompute::internal {

inline constexpr absl::Duration kLroPollingInterval = absl::Milliseconds(500);
inline constexpr int kMaxLroPollAttempts = 30;

// Percent-encoded URI query parameters.
using QueryParams = absl::btree_map<std::string, std::string>;

// Builds HTTP requests for Federated Compute protocol endpoints sharing a base
// URI, API key, and optional extra headers.
class ProtocolRequestCreator {
 public:
  ProtocolRequestCreator(std::string base_uri, std::string api_key,
                         HeaderList headers = {});

  // Creates a request creator using `forwarding_info`'s target URI prefix and
  // extra headers. Fails with INVALID_ARGUMENT if the prefix is empty or
  // contains a query or fragment.
  static absl::StatusOr<std::unique_ptr<ProtocolRequestCreator>> Create(
      absl::string_view api_key,
      const google::internal::federatedcompute::v1::ForwardingInfo&
          forwarding_info);

  // Builds a request for `uri_path_suffix` (starting with '/') with query
  // parameters, headers, and optional body. Attaches the API key and, for
  // protobuf requests, protobuf encoding headers and parameters; rejects
  // invalid headers or a non-empty GET body with INVALID_ARGUMENT.
  absl::StatusOr<BufferedRequest> CreateRequest(
      absl::string_view uri_path_suffix, const QueryParams& params,
      HttpRequest::Method method, std::string body, bool is_protobuf_encoded,
      const HeaderList& additional_headers = {}) const;

  // Builds a GET request to poll a long-running operation by its
  // "operations/..." resource name.
  absl::StatusOr<BufferedRequest> CreateGetOperationRequest(
      absl::string_view operation_name) const;

 private:
  const std::string base_uri_;
  const std::string api_key_;
  const HeaderList headers_;
};

// Logs an invalid-response diagnostic and returns INVALID_ARGUMENT.
absl::Status InvalidResponseError(absl::string_view message,
                                  diagnostics::DiagnosticLogger& logger);

// Logs a missing-field diagnostic and returns INVALID_ARGUMENT.
absl::Status MissingFieldError(absl::string_view message,
                               diagnostics::DiagnosticLogger& logger);

// Logs a request-creation diagnostic if `result` is an error and returns it.
template <typename T>
absl::StatusOr<T> CheckRequestCreation(absl::StatusOr<T> result,
                                       diagnostics::DiagnosticLogger& logger) {
  if (!result.ok()) {
    logger.LogCode(diagnostics::DiagnosticCode::kErrorRequestCreation);
  }
  return result;
}

// Builds and sends a protocol request, returning the response on 2xx and
// logging a diagnostic code on failure.
absl::StatusOr<BufferedResponse> PerformProtocolRequest(
    HttpClient& http_client, bool allow_localhost,
    const ProtocolRequestCreator& request_creator, absl::string_view uri_suffix,
    const QueryParams& query_params, HttpRequest::Method method,
    std::string request_body, bool is_protobuf_encoded,
    const CancellationToken& token, diagnostics::DiagnosticLogger& logger);

// Polls a long-running operation until it completes, times out
// (DEADLINE_EXCEEDED), fails, or is canceled via `token` (CANCELLED). Logs a
// diagnostic code on non-cancellation failures.
absl::StatusOr<google::longrunning::Operation> PollOperationUntilDone(
    HttpClient& http_client, bool allow_localhost,
    const ProtocolRequestCreator& request_creator,
    google::longrunning::Operation initial_operation,
    const CancellationToken& token, diagnostics::DiagnosticLogger& logger,
    absl::Duration polling_interval = kLroPollingInterval,
    int max_poll_attempts = kMaxLroPollAttempts);

// Returns `resource`'s inline data or downloads it via GET (an unset resource
// returns empty), decompressing gzip-encoded inline resources and downloaded
// resources with a `+gzip` media type. Fails with RESOURCE_EXHAUSTED if
// decompressed data exceeds the size limit or INVALID_ARGUMENT for invalid
// gzip, unknown compression format, or an empty URI, logging diagnostics.
absl::StatusOr<std::string> FetchResource(
    HttpClient& http_client, bool allow_localhost,
    const google::internal::federatedcompute::v1::Resource& resource,
    const CancellationToken& token, diagnostics::DiagnosticLogger& logger);

// Adds the compression formats supported by FetchResource() to `capabilities`.
void AddSupportedResourceCompressionFormats(
    google::internal::federatedcompute::v1::ResourceCapabilities& capabilities);

// Resolves a relative `forwarding_info.target_uri_prefix()` against
// `previous_uri`'s origin, leaving absolute prefixes unchanged.
absl::StatusOr<google::internal::federatedcompute::v1::ForwardingInfo>
ResolveForwardingInfo(
    absl::string_view previous_uri,
    google::internal::federatedcompute::v1::ForwardingInfo forwarding_info,
    diagnostics::DiagnosticLogger& logger);

// Sends a best-effort abort for an upload session, reporting only
// `reason.code()` to the server. Ignores and does not log errors; callers
// should bound `token` with a deadline.
void AbortSession(HttpClient& http_client, bool allow_localhost,
                  absl::string_view api_key,
                  const google::internal::federatedcompute::v1::ForwardingInfo&
                      aggregation_protocol_forwarding_info,
                  absl::string_view aggregation_id,
                  absl::string_view client_token, const absl::Status& reason,
                  const CancellationToken& token);

}  // namespace fcp::client::confidentialcompute::internal

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_INTERNAL_HTTP_PROTOCOL_H_
