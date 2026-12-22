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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_COMMON_ATTESTATION_MEASUREMENT_PROVIDER_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_COMMON_ATTESTATION_MEASUREMENT_PROVIDER_H_

#include <string>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"

namespace fcp::client::confidentialcompute {

// Provides the device's attestation measurement (an opaque, platform-specific
// token, e.g. a device integrity verdict). Implemented by the client (the
// platform). Must be thread-safe: GetMeasurement() may be called concurrently.
class AttestationMeasurementProvider {
 public:
  virtual ~AttestationMeasurementProvider() = default;

  // Returns the measurement for `log_source_name` bound to `content_binding`,
  // the ID of the server session the measurement is sent in. Taking
  // `log_source_name` allows a single provider to be shared across log sources.
  // The measurement must be bound to `content_binding`, so that it can't be
  // replayed for another session. Honors `token` for cooperative cancellation
  // of blocking or asynchronous attestation requests.
  //
  // An empty string means no measurement. An error means the measurement
  // isn't available; the operation that needs it then fails.
  virtual absl::StatusOr<std::string> GetMeasurement(
      absl::string_view log_source_name, absl::string_view content_binding,
      const CancellationToken& token) const = 0;
};

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_COMMON_ATTESTATION_MEASUREMENT_PROVIDER_H_
