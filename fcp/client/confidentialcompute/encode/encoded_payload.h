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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_ENCODE_ENCODED_PAYLOAD_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_ENCODE_ENCODED_PAYLOAD_H_

#include <string>
#include <utility>

#include "absl/strings/string_view.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"

namespace fcp::client::confidentialcompute {

// An encrypted payload bound to a verified workload set, ready for upload.
class EncodedPayload {
 public:
  EncodedPayload(WorkloadSet workload_set, std::string encrypted_payload)
      : workload_set_(std::move(workload_set)),
        encrypted_payload_(std::move(encrypted_payload)) {}

  const WorkloadSet& workload_set() const { return workload_set_; }
  absl::string_view encrypted_payload() const { return encrypted_payload_; }

 private:
  WorkloadSet workload_set_;
  std::string encrypted_payload_;
};

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_ENCODE_ENCODED_PAYLOAD_H_
