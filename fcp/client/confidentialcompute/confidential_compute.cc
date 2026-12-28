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
#include "fcp/client/confidentialcompute/confidential_compute.h"

#include <memory>
#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "fcp/client/confidentialcompute/encode/confidential_compute_payload_encoder.h"
#include "fcp/client/confidentialcompute/fetch/confidential_compute_workload_set_fetcher.h"
#include "fcp/client/confidentialcompute/http/http_helpers.h"
#include "fcp/client/confidentialcompute/upload/confidential_compute_payload_uploader.h"

namespace fcp::client::confidentialcompute {

absl::StatusOr<ConfidentialComputeStages> CreateConfidentialComputeStages(
    ConfidentialComputeConfig config, ConfidentialComputeStages overrides) {
  const bool need_fetcher = overrides.fetcher == nullptr;
  const bool need_encoder = overrides.encoder == nullptr;
  const bool need_uploader = overrides.uploader == nullptr;

  if ((need_fetcher || need_uploader) && !config.allow_localhost &&
      config.api_key.empty()) {
    return absl::InvalidArgumentError(
        "ConfidentialComputeConfig.api_key is required");
  }
  if (need_fetcher) {
    if (!IsAllowedUri(config.server_uri, config.allow_localhost) ||
        config.server_uri.find_first_of("?#") != std::string::npos) {
      return absl::InvalidArgumentError(
          "ConfidentialComputeConfig.server_uri must be a valid allowed URI "
          "without query or fragment");
    }
    if (config.http_client_factory == nullptr) {
      return absl::InvalidArgumentError(
          "ConfidentialComputeConfig.http_client_factory is required");
    }
  }
  if (need_encoder) {
    if (!config.endorsement_options.has_value()) {
      return absl::InvalidArgumentError(
          "ConfidentialComputeConfig.endorsement_options is required");
    }
    if (config.client_state_store == nullptr) {
      return absl::InvalidArgumentError(
          "ConfidentialComputeConfig.client_state_store is required");
    }
  }
  if (need_uploader && config.http_client_factory == nullptr) {
    return absl::InvalidArgumentError(
        "ConfidentialComputeConfig.http_client_factory is required");
  }

  ConfidentialComputeStages stages = std::move(overrides);
  if (need_fetcher) {
    stages.fetcher = std::make_shared<ConfidentialComputeWorkloadSetFetcher>(
        ConfidentialComputeWorkloadSetFetcher::Params{
            .server_uri = std::move(config.server_uri),
            .api_key = config.api_key,
            .client_version = std::move(config.client_version),
            .attestation_measurement_provider =
                std::move(config.attestation_measurement_provider),
            .http_client_factory = config.http_client_factory,
            .diagnostic_logger = config.diagnostic_logger,
            .allow_localhost = config.allow_localhost,
        });
  }
  if (need_encoder) {
    stages.encoder = std::make_shared<ConfidentialComputePayloadEncoder>(
        ConfidentialComputePayloadEncoder::Params{
            .endorsement_options = std::move(config.endorsement_options),
            .client_state_store = std::move(config.client_state_store),
            .verification_record_logger =
                std::move(config.verification_record_logger),
            .diagnostic_logger = config.diagnostic_logger,
        });
  }
  if (need_uploader) {
    stages.uploader = std::make_shared<ConfidentialComputePayloadUploader>(
        ConfidentialComputePayloadUploader::Params{
            .api_key = std::move(config.api_key),
            .http_client_factory = std::move(config.http_client_factory),
            .diagnostic_logger = std::move(config.diagnostic_logger),
            .allow_localhost = config.allow_localhost,
        });
  }
  return stages;
}

}  // namespace fcp::client::confidentialcompute
