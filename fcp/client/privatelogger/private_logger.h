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
#ifndef FCP_CLIENT_PRIVATELOGGER_PRIVATE_LOGGER_H_
#define FCP_CLIENT_PRIVATELOGGER_PRIVATE_LOGGER_H_

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/time/clock_interface.h"
#include "absl/time/time.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/confidential_compute.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/client/privatelogger/log/log_storage.h"
#include "google/protobuf/message_lite.h"

namespace fcp::client::privatelogger {

// Outcome for the entries selected for one workload set in an Upload().
enum class UploadOutcome {
  // The payload was uploaded and submitted.
  kSucceeded,
  // The entries were definitely not contributed and were rolled back for a
  // later upload.
  kFailedRequeued,
  // The entries may have been contributed (or rollback failed) and remain
  // marked as contributed so they are never uploaded to this workload set
  // again.
  kFailedNotRequeued,
};

struct WorkloadSetUploadReport {
  std::string workload_set_name;
  UploadOutcome outcome = UploadOutcome::kFailedNotRequeued;
  int64_t entry_count = 0;
};

// Summary of an Upload() call.
struct UploadReport {
  // One entry per workload set for which an upload was attempted (or dropped
  // due to byte-budget or rollback failure), in fetch order. Workload sets
  // skipped due to insufficient rows are omitted unless rollback fails.
  std::vector<WorkloadSetUploadReport> workload_sets;
  // Number of entries in the retention window when Upload() started; 0 means
  // nothing was pending and no check-in was performed.
  int64_t pending_entries = 0;
};

inline constexpr int64_t kDefaultMaxBytesPerUpload = int64_t{4} << 20;
inline constexpr int64_t kMaxBytesPerUploadLimit = int64_t{1} << 30;

// Configuration for PrivateLogger::Create().
struct PrivateLoggerConfig {
  // Required. Log source to upload to.
  std::string log_source_name;
  // Required. Thread-safe storage for logged entries.
  std::unique_ptr<LogStorage> log_storage;
  // Settings used to construct any default confidential compute stage left null
  // in `stages`. If `confidential_compute.diagnostic_logger` is null,
  // `diagnostic_logger` is forwarded to it.
  confidentialcompute::ConfidentialComputeConfig confidential_compute;
  // Optional overrides for the fetch, encode, and upload stages. Any null stage
  // is constructed from `confidential_compute`.
  confidentialcompute::ConfidentialComputeStages stages;
  // Required, positive and finite. Entries older than `retention_period` are
  // never uploaded and are deleted during cleanup. Must match the server-side
  // window size for the log source.
  absl::Duration retention_period;
  // Optional. Defaults to a no-op logger when null. Must be thread-safe.
  std::shared_ptr<diagnostics::DiagnosticLogger> diagnostic_logger;
  // Optional clock used to timestamp entries and evaluate retention. Null uses
  // the real clock. Must outlive the PrivateLogger.
  absl::Clock* clock = nullptr;
  // Maximum total value bytes selected per workload set per upload (at least
  // one entry is always selected). Must be in (0, kMaxBytesPerUploadLimit].
  int64_t max_bytes_per_upload = kDefaultMaxBytesPerUpload;
};

// Logs events locally and uploads them to confidential aggregation workload
// sets.
//
// Thread-safe: Log() may be called concurrently from any thread, including
// while Upload() is running. At most one Upload() runs at a time; concurrent
// calls return FAILED_PRECONDITION without blocking.
class PrivateLogger {
 public:
  // Validates `config`, constructs any default confidential compute stages,
  // runs an immediate retention cleanup, and returns a new PrivateLogger. Fails
  // with INVALID_ARGUMENT on invalid configuration.
  static absl::StatusOr<std::unique_ptr<PrivateLogger>> Create(
      PrivateLoggerConfig config);

  virtual ~PrivateLogger() = default;

  // Serializes and stores `event` with the current timestamp, then triggers
  // periodic retention cleanup. Returns an error only if serialization or
  // storing fails; cleanup failures are logged but do not fail Log().
  virtual absl::Status Log(const google::protobuf::MessageLite& event);
  virtual absl::Status Log(absl::string_view serialized_event);

  // Fetches workload sets, encodes and uploads uncontributed entries within the
  // retention window to each, and runs immediate retention cleanup. Blocking.
  //
  // Returns an empty report without network traffic if no entries are pending.
  // Returns a non-OK status if:
  // - another Upload() is already running (FAILED_PRECONDITION),
  // - `token` is canceled before or during check-in (CANCELLED), or
  // - CountPendingEntries() or Fetch() fails at check-in.
  //
  // Otherwise returns an OK UploadReport with per-workload-set outcomes.
  // Cancellation after check-in stops further workload sets, skips the final
  // cleanup, and returns an OK UploadReport with work completed so far.
  virtual absl::StatusOr<UploadReport> Upload(
      const confidentialcompute::CancellationToken& token);

  absl::StatusOr<UploadReport> Upload() {
    return Upload(confidentialcompute::CancellationToken::Never());
  }

 protected:
  explicit PrivateLogger(PrivateLoggerConfig config)
      : log_source_name_(std::move(config.log_source_name)),
        log_storage_(std::move(config.log_storage)),
        stages_(std::move(config.stages)),
        retention_period_(config.retention_period),
        diagnostic_logger_(
            config.diagnostic_logger != nullptr
                ? std::move(config.diagnostic_logger)
                : std::make_shared<diagnostics::NoOpDiagnosticLogger>()),
        clock_(config.clock != nullptr ? *config.clock
                                       : absl::Clock::GetRealClock()),
        max_bytes_per_upload_(config.max_bytes_per_upload) {}

 private:
  absl::Time RetentionCutoff() const;
  absl::StatusOr<UploadReport> DoUpload(
      const confidentialcompute::CancellationToken& token);

  std::string log_source_name_;
  std::unique_ptr<LogStorage> log_storage_;
  confidentialcompute::ConfidentialComputeStages stages_;
  const absl::Duration retention_period_;
  std::shared_ptr<diagnostics::DiagnosticLogger> diagnostic_logger_;
  absl::Clock& clock_;
  const int64_t max_bytes_per_upload_;
  std::atomic<bool> upload_in_progress_ = false;
};

}  // namespace fcp::client::privatelogger

#endif  // FCP_CLIENT_PRIVATELOGGER_PRIVATE_LOGGER_H_
