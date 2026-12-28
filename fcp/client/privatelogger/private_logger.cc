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
#include "fcp/client/privatelogger/private_logger.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/confidential_compute.h"
#include "fcp/client/confidentialcompute/encode/encoded_payload.h"
#include "fcp/client/confidentialcompute/encode/payload_encoder.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"
#include "fcp/client/confidentialcompute/upload/payload_upload_result.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/client/privatelogger/common/log_entry.h"
#include "fcp/client/privatelogger/log/log_storage.h"
#include "google/protobuf/message_lite.h"

namespace fcp::client::privatelogger {
namespace {

using ::fcp::client::confidentialcompute::CancellationToken;
using ::fcp::client::confidentialcompute::ConfidentialComputeStages;
using ::fcp::client::confidentialcompute::CreateConfidentialComputeStages;
using ::fcp::client::confidentialcompute::EncodedPayload;
using ::fcp::client::confidentialcompute::FailedWorkloadSet;
using ::fcp::client::confidentialcompute::FetchResult;
using ::fcp::client::confidentialcompute::PayloadUploadOutcome;
using ::fcp::client::confidentialcompute::PayloadUploadResult;
using ::fcp::client::confidentialcompute::TimestampedInput;
using ::fcp::client::confidentialcompute::WorkloadSet;
using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::DiagnosticLogger;
using ::fcp::client::diagnostics::NoOpDiagnosticLogger;

absl::Status ValidateConfig(const PrivateLoggerConfig& config) {
  if (config.log_source_name.empty()) {
    return absl::InvalidArgumentError(
        "PrivateLoggerConfig.log_source_name must be set");
  }
  if (config.log_storage == nullptr) {
    return absl::InvalidArgumentError(
        "PrivateLoggerConfig.log_storage must be set");
  }
  if (config.retention_period <= absl::ZeroDuration() ||
      config.retention_period == absl::InfiniteDuration()) {
    return absl::InvalidArgumentError(
        absl::StrCat("PrivateLoggerConfig.retention_period must be positive "
                     "and finite, got ",
                     absl::FormatDuration(config.retention_period)));
  }
  if (config.max_bytes_per_upload <= 0 ||
      config.max_bytes_per_upload > kMaxBytesPerUploadLimit) {
    return absl::InvalidArgumentError(absl::StrCat(
        "PrivateLoggerConfig.max_bytes_per_upload must be positive and at "
        "most ",
        kMaxBytesPerUploadLimit, ", got ", config.max_bytes_per_upload));
  }
  return absl::OkStatus();
}

void CleanUpAndReport(LogStorage& storage, CleanupMode mode,
                      absl::Time cutoff_time, DiagnosticLogger& logger) {
  absl::StatusOr<int64_t> result = storage.CleanUp(mode, cutoff_time, logger);
  if (result.ok() && *result > 0) {
    logger.LogCode(DiagnosticCode::kInfoEntriesExpiredUncontributed);
  }
}

}  // namespace

absl::StatusOr<std::unique_ptr<PrivateLogger>> PrivateLogger::Create(
    PrivateLoggerConfig config) {
  if (config.diagnostic_logger == nullptr) {
    config.diagnostic_logger = std::make_shared<NoOpDiagnosticLogger>();
  }
  if (absl::Status status = ValidateConfig(config); !status.ok()) {
    config.diagnostic_logger->LogCode(DiagnosticCode::kErrorInvalidConfig);
    return status;
  }
  if (config.confidential_compute.diagnostic_logger == nullptr) {
    config.confidential_compute.diagnostic_logger = config.diagnostic_logger;
  }
  absl::StatusOr<ConfidentialComputeStages> stages =
      CreateConfidentialComputeStages(std::move(config.confidential_compute),
                                      std::move(config.stages));
  if (!stages.ok()) {
    config.diagnostic_logger->LogCode(DiagnosticCode::kErrorInvalidConfig);
    return stages.status();
  }
  config.stages = *std::move(stages);
  std::unique_ptr<PrivateLogger> logger =
      absl::WrapUnique(new PrivateLogger(std::move(config)));
  // Apply retention immediately; a failure does not prevent using the logger.
  CleanUpAndReport(*logger->log_storage_, CleanupMode::kImmediate,
                   logger->RetentionCutoff(), *logger->diagnostic_logger_);
  return logger;
}

absl::Time PrivateLogger::RetentionCutoff() const {
  return clock_.TimeNow() - retention_period_;
}

absl::Status PrivateLogger::Log(const google::protobuf::MessageLite& event) {
  std::string serialized;
  if (!event.SerializeToString(&serialized)) {
    diagnostic_logger_->LogCode(DiagnosticCode::kErrorSerialization);
    return absl::InvalidArgumentError("Failed to serialize event proto");
  }
  return Log(absl::string_view(serialized));
}

absl::Status PrivateLogger::Log(absl::string_view serialized_event) {
  LogEntry entry{
      .timestamp = clock_.TimeNow(),
      .value = std::string(serialized_event),
  };
  if (absl::Status status = log_storage_->Log(entry, *diagnostic_logger_);
      !status.ok()) {
    return status;
  }
  CleanUpAndReport(*log_storage_, CleanupMode::kPeriodic, RetentionCutoff(),
                   *diagnostic_logger_);
  diagnostic_logger_->LogCode(DiagnosticCode::kSuccessLogged);
  return absl::OkStatus();
}

absl::StatusOr<UploadReport> PrivateLogger::Upload(
    const CancellationToken& token) {
  if (upload_in_progress_.exchange(true, std::memory_order_acq_rel)) {
    diagnostic_logger_->LogCode(DiagnosticCode::kErrorUploadAlreadyRunning);
    return absl::FailedPreconditionError("Another Upload() is in progress");
  }
  absl::Cleanup upload_done = [this] {
    upload_in_progress_.store(false, std::memory_order_release);
  };
  return DoUpload(token);
}

absl::StatusOr<UploadReport> PrivateLogger::DoUpload(
    const CancellationToken& token) {
  if (token.IsCanceled()) {
    diagnostic_logger_->LogCode(DiagnosticCode::kErrorAborted);
    return absl::CancelledError("Upload canceled before the check-in");
  }
  UploadReport report;
  absl::StatusOr<int64_t> pending_entries =
      log_storage_->CountPendingEntries(RetentionCutoff());
  if (!pending_entries.ok()) {
    diagnostic_logger_->LogCode(DiagnosticCode::kErrorStorageCount);
    return pending_entries.status();
  }
  report.pending_entries = *pending_entries;
  if (report.pending_entries == 0) {
    diagnostic_logger_->LogCode(DiagnosticCode::kInfoNothingToUpload);
    CleanUpAndReport(*log_storage_, CleanupMode::kImmediate, RetentionCutoff(),
                     *diagnostic_logger_);
    return report;
  }

  bool abort_logged = false;
  auto log_aborted = [&] {
    if (!abort_logged) {
      abort_logged = true;
      diagnostic_logger_->LogCode(DiagnosticCode::kErrorAborted);
    }
  };
  auto log_if_aborted = [&](const absl::Status& status) {
    if (absl::IsCancelled(status) && token.IsCanceled()) {
      log_aborted();
    }
  };

  absl::StatusOr<FetchResult> fetch_result =
      stages_.fetcher->Fetch(log_source_name_, token);
  if (!fetch_result.ok()) {
    log_if_aborted(fetch_result.status());
    if (!token.IsCanceled()) {
      CleanUpAndReport(*log_storage_, CleanupMode::kImmediate,
                       RetentionCutoff(), *diagnostic_logger_);
    }
    return fetch_result.status();
  }
  for (const FailedWorkloadSet& failed : fetch_result->failed_workload_sets) {
    log_if_aborted(failed.status);
  }

  auto roll_back = [this](UploadBatch& batch) {
    return batch.RollBack(*diagnostic_logger_).ok()
               ? UploadOutcome::kFailedRequeued
               : UploadOutcome::kFailedNotRequeued;
  };

  for (const WorkloadSet& workload_set : fetch_result->workload_sets) {
    if (token.IsCanceled()) {
      log_aborted();
      break;
    }
    absl::StatusOr<UploadBatch> batch = log_storage_->GetLogsToUpload(
        workload_set.name(), RetentionCutoff(), max_bytes_per_upload_,
        *diagnostic_logger_);
    if (!batch.ok()) {
      continue;
    }
    UploadBatch& upload_batch = *batch;
    if (upload_batch.empty()) {
      continue;
    }
    auto add_to_report = [&](UploadOutcome outcome) {
      report.workload_sets.push_back(
          {.workload_set_name = std::string(workload_set.name()),
           .outcome = outcome,
           .entry_count = static_cast<int64_t>(upload_batch.entries().size())});
      switch (outcome) {
        case UploadOutcome::kSucceeded:
          diagnostic_logger_->LogCode(DiagnosticCode::kSuccessUploaded);
          break;
        case UploadOutcome::kFailedRequeued:
          diagnostic_logger_->LogCode(DiagnosticCode::kErrorUploadRequeued);
          break;
        case UploadOutcome::kFailedNotRequeued:
          diagnostic_logger_->LogCode(DiagnosticCode::kErrorUploadNotRequeued);
          break;
      }
    };
    // Leave the batch marked contributed so an oversized entry at the head of
    // the queue does not block smaller entries behind it until expiration.
    // TODO(team): Skip only oversized entries instead of dropping the
    // whole batch when the byte budget cuts below min_output_row_count.
    if (upload_batch.byte_limit_reached() &&
        static_cast<int64_t>(upload_batch.entries().size()) <
            workload_set.min_output_row_count()) {
      diagnostic_logger_->LogCode(DiagnosticCode::kErrorBatchLimitBelowMinRows);
      add_to_report(UploadOutcome::kFailedNotRequeued);
      continue;
    }
    if (static_cast<int64_t>(upload_batch.entries().size()) <
        workload_set.min_output_row_count()) {
      diagnostic_logger_->LogCode(DiagnosticCode::kInfoInsufficientEntries);
      if (!upload_batch.RollBack(*diagnostic_logger_).ok()) {
        add_to_report(UploadOutcome::kFailedNotRequeued);
      }
      continue;
    }

    if (token.IsCanceled()) {
      log_aborted();
      add_to_report(roll_back(upload_batch));
      break;
    }
    std::vector<TimestampedInput> inputs;
    inputs.reserve(upload_batch.entries().size());
    for (const LogEntry& entry : upload_batch.entries()) {
      inputs.push_back({.timestamp = entry.timestamp, .value = entry.value});
    }
    absl::StatusOr<EncodedPayload> encoded_payload =
        stages_.encoder->Encode(workload_set, inputs);
    if (!encoded_payload.ok()) {
      add_to_report(roll_back(upload_batch));
      continue;
    }
    if (token.IsCanceled()) {
      log_aborted();
      add_to_report(roll_back(upload_batch));
      break;
    }

    PayloadUploadResult payload_result =
        stages_.uploader->Upload(*encoded_payload, token);
    switch (payload_result.outcome) {
      case PayloadUploadOutcome::kUploaded:
        add_to_report(UploadOutcome::kSucceeded);
        break;
      case PayloadUploadOutcome::kNotStored:
        log_if_aborted(payload_result.status);
        add_to_report(roll_back(upload_batch));
        break;
      case PayloadUploadOutcome::kMaybeStored:
        add_to_report(UploadOutcome::kFailedNotRequeued);
        break;
    }
  }

  if (!token.IsCanceled()) {
    CleanUpAndReport(*log_storage_, CleanupMode::kImmediate, RetentionCutoff(),
                     *diagnostic_logger_);
  }
  return report;
}

}  // namespace fcp::client::privatelogger
