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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_FETCH_WORKLOAD_SET_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_FETCH_WORKLOAD_SET_H_

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "fcp/protos/confidentialcompute/payload_transparency.pb.h"
#include "fcp/protos/federatedcompute/common.pb.h"

namespace fcp::client::confidentialcompute {

// How privacy IDs are derived for payloads encoded for a WorkloadSet.
enum class PrivacyIdMode {
  // No privacy ID is included in the payload.
  kNone,
  // A static per-device, per-workload-set privacy ID is included.
  kStatic,
};

// Server-provided encryption key material for a workload set. Unverified:
// callers must verify both signed payloads before encrypting any data.
struct UnverifiedEncryptionKey {
  fcp::confidentialcompute::SignedPayload signed_encryption_key;
  fcp::confidentialcompute::SignedPayload signed_pipeline_configuration;
};

// Single-use bearer credentials and endpoints for an open upload session.
// Do not log these fields. Both `data_upload_forwarding_info.target_uri_prefix`
// and `aggregation_protocol_forwarding_info.target_uri_prefix` must already be
// resolved absolute URIs (not relative `/...` paths).
struct UploadTokens {
  std::string aggregation_id;
  std::string client_token;
  std::string resource_name;
  google::internal::federatedcompute::v1::ForwardingInfo
      data_upload_forwarding_info;
  google::internal::federatedcompute::v1::ForwardingInfo
      aggregation_protocol_forwarding_info;
};

// A workload set ready for encoding and upload, carrying its plan metadata,
// unverified encryption key material, and open upload session.
class WorkloadSet {
 public:
  WorkloadSet(std::string log_source_name, std::string name,
              absl::btree_map<std::string, std::string> output_vector_names,
              int64_t min_output_row_count,
              UnverifiedEncryptionKey unverified_encryption_key,
              UploadTokens upload_tokens,
              PrivacyIdMode privacy_id_mode = PrivacyIdMode::kNone)
      : log_source_name_(std::move(log_source_name)),
        name_(std::move(name)),
        output_vector_names_(std::move(output_vector_names)),
        min_output_row_count_(min_output_row_count),
        unverified_encryption_key_(std::move(unverified_encryption_key)),
        upload_tokens_(std::move(upload_tokens)),
        privacy_id_mode_(privacy_id_mode) {}

  absl::string_view log_source_name() const { return log_source_name_; }
  absl::string_view name() const { return name_; }

  // Maps checkpoint output tensor names to column names (optionally prefixed
  // with "<query name>/").
  const absl::btree_map<std::string, std::string>& output_vector_names() const {
    return output_vector_names_;
  }

  int64_t min_output_row_count() const { return min_output_row_count_; }

  // Must be verified before encrypting any data.
  const UnverifiedEncryptionKey& unverified_encryption_key() const {
    return unverified_encryption_key_;
  }

  const UploadTokens& upload_tokens() const { return upload_tokens_; }

  PrivacyIdMode privacy_id_mode() const { return privacy_id_mode_; }

 private:
  std::string log_source_name_;
  std::string name_;
  absl::btree_map<std::string, std::string> output_vector_names_;
  int64_t min_output_row_count_;
  UnverifiedEncryptionKey unverified_encryption_key_;
  UploadTokens upload_tokens_;
  PrivacyIdMode privacy_id_mode_;
};

// A workload set that could not be prepared during a fetch. `name` is empty if
// the failure occurred before individual workload sets were received.
struct FailedWorkloadSet {
  std::string name;
  absl::Status status;
};

struct FetchResult {
  std::vector<WorkloadSet> workload_sets;
  std::vector<FailedWorkloadSet> failed_workload_sets;
};

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_FETCH_WORKLOAD_SET_H_
