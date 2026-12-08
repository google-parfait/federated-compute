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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_COMMON_VERIFICATION_RECORD_LOGGER_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_COMMON_VERIFICATION_RECORD_LOGGER_H_

#include "absl/strings/string_view.h"

namespace fcp::client::confidentialcompute {

// Receives the verification record of each encryption key the confidential
// compute client verified, so that what the device uploaded to can be
// audited: the record lets auditors replay the verification and look up the
// binaries (pipelines) that may process the uploaded data. Called only after
// a successful verification, before anything is encrypted.
//
// Implemented by the client: how (and whether) records are logged is its
// choice, and there's no default implementation; without a logger, records
// aren't logged.
//
// Must be thread-safe: it may be called concurrently. Log() is called on the
// upload path, so it should be fast (e.g. hand the record off rather than do
// I/O).
class VerificationRecordLogger {
 public:
  virtual ~VerificationRecordLogger() = default;

  // `record` is opaque bytes, to be stored or logged unchanged. FCP's tooling
  // decodes it.
  virtual void Log(absl::string_view record) = 0;
};

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_COMMON_VERIFICATION_RECORD_LOGGER_H_
