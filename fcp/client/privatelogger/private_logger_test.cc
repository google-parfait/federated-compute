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

#include <cstdint>
#include <memory>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "absl/time/simulated_clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/confidential_compute.h"
#include "fcp/client/confidentialcompute/encode/encoded_payload.h"
#include "fcp/client/confidentialcompute/encode/payload_encoder.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"
#include "fcp/client/confidentialcompute/fetch/workload_set_fetcher.h"
#include "fcp/client/confidentialcompute/upload/payload_upload_result.h"
#include "fcp/client/confidentialcompute/upload/payload_uploader.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/client/diagnostics/test_diagnostic_loggers.h"
#include "fcp/client/privatelogger/common/log_entry.h"
#include "fcp/client/privatelogger/log/database_log_storage.h"
#include "fcp/client/privatelogger/log/log_storage.h"
#include "fcp/client/privatelogger/log/sqlite_log_database.h"
#include "fcp/protos/federatedcompute/common.pb.h"

namespace fcp::client::privatelogger {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::fcp::client::confidentialcompute::CancellationToken;
using ::fcp::client::confidentialcompute::ConfidentialComputeConfig;
using ::fcp::client::confidentialcompute::ConfidentialComputeStages;
using ::fcp::client::confidentialcompute::EncodedPayload;
using ::fcp::client::confidentialcompute::FetchResult;
using ::fcp::client::confidentialcompute::PayloadEncoder;
using ::fcp::client::confidentialcompute::PayloadUploader;
using ::fcp::client::confidentialcompute::PayloadUploadOutcome;
using ::fcp::client::confidentialcompute::PayloadUploadResult;
using ::fcp::client::confidentialcompute::TimestampedInput;
using ::fcp::client::confidentialcompute::UnverifiedEncryptionKey;
using ::fcp::client::confidentialcompute::UploadTokens;
using ::fcp::client::confidentialcompute::WorkloadSet;
using ::fcp::client::confidentialcompute::WorkloadSetFetcher;
using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::RecordingDiagnosticLogger;
using ::google::internal::federatedcompute::v1::ForwardingInfo;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::IsEmpty;

class FakeFetcher : public WorkloadSetFetcher {
 public:
  explicit FakeFetcher(absl::AnyInvocable<absl::StatusOr<FetchResult>(
                           absl::string_view, const CancellationToken&)>
                           callback)
      : callback_(std::move(callback)) {}

  absl::StatusOr<FetchResult> Fetch(absl::string_view log_source_name,
                                    const CancellationToken& token) override {
    ++calls_;
    return callback_(log_source_name, token);
  }

  int calls() const { return calls_; }

 private:
  absl::AnyInvocable<absl::StatusOr<FetchResult>(absl::string_view,
                                                 const CancellationToken&)>
      callback_;
  int calls_ = 0;
};

class FakeEncoder : public PayloadEncoder {
 public:
  explicit FakeEncoder(
      absl::AnyInvocable<absl::StatusOr<EncodedPayload>(
          const WorkloadSet&, absl::Span<const TimestampedInput>)>
          callback = nullptr)
      : callback_(std::move(callback)) {}

  absl::StatusOr<EncodedPayload> Encode(
      const WorkloadSet& workload_set,
      absl::Span<const TimestampedInput> inputs) override {
    encoded_values_.emplace_back();
    for (const TimestampedInput& input : inputs) {
      encoded_values_.back().push_back(input.value);
    }
    if (callback_ != nullptr) {
      return callback_(workload_set, inputs);
    }
    return EncodedPayload(workload_set, "payload");
  }

  const std::vector<std::vector<std::string>>& encoded_values() const {
    return encoded_values_;
  }

 private:
  absl::AnyInvocable<absl::StatusOr<EncodedPayload>(
      const WorkloadSet&, absl::Span<const TimestampedInput>)>
      callback_;
  std::vector<std::vector<std::string>> encoded_values_;
};

class FakeUploader : public PayloadUploader {
 public:
  explicit FakeUploader(absl::AnyInvocable<PayloadUploadResult(
                            const EncodedPayload&, const CancellationToken&)>
                            callback = nullptr)
      : callback_(std::move(callback)) {}

  PayloadUploadResult Upload(const EncodedPayload& payload,
                             const CancellationToken& token) override {
    ++calls_;
    if (callback_ != nullptr) {
      return callback_(payload, token);
    }
    return {PayloadUploadOutcome::kUploaded, absl::OkStatus()};
  }

  int calls() const { return calls_; }

 private:
  absl::AnyInvocable<PayloadUploadResult(const EncodedPayload&,
                                         const CancellationToken&)>
      callback_;
  int calls_ = 0;
};

WorkloadSet MakeWorkloadSet(std::string name,
                            int64_t min_output_row_count = 0) {
  return WorkloadSet("log_source", std::move(name), /*output_vector_names=*/{},
                     min_output_row_count, UnverifiedEncryptionKey{},
                     UploadTokens{});
}

std::unique_ptr<LogStorage> InMemoryLogStorage() {
  absl::StatusOr<std::unique_ptr<SqliteLogDatabase>> database =
      SqliteLogDatabase::Create(":memory:");
  EXPECT_THAT(database, IsOk());
  if (!database.ok()) {
    return nullptr;
  }
  return std::make_unique<DatabaseLogStorage>(*std::move(database));
}

class PrivateLoggerTest : public ::testing::Test {
 protected:
  PrivateLoggerConfig BaseConfig(
      std::shared_ptr<WorkloadSetFetcher> fetcher = nullptr,
      std::shared_ptr<PayloadEncoder> encoder = nullptr,
      std::shared_ptr<PayloadUploader> uploader = nullptr) {
    if (fetcher == nullptr) {
      fetcher = std::make_shared<FakeFetcher>(
          [](absl::string_view, const CancellationToken&) {
            FetchResult result;
            result.workload_sets.push_back(MakeWorkloadSet("ws1"));
            return result;
          });
    }
    if (encoder == nullptr) {
      encoder = std::make_shared<FakeEncoder>();
    }
    if (uploader == nullptr) {
      uploader = std::make_shared<FakeUploader>();
    }
    return PrivateLoggerConfig{
        .log_source_name = "log_source",
        .log_storage = InMemoryLogStorage(),
        .stages = {.fetcher = std::move(fetcher),
                   .encoder = std::move(encoder),
                   .uploader = std::move(uploader)},
        .retention_period = absl::Hours(24),
        .diagnostic_logger = diag_logger_,
        .clock = &clock_,
    };
  }

  absl::SimulatedClock clock_{absl::FromUnixSeconds(1'700'000'000)};
  std::shared_ptr<RecordingDiagnosticLogger> diag_logger_ =
      std::make_shared<RecordingDiagnosticLogger>();
};

TEST_F(PrivateLoggerTest, ValidatesConfiguration) {
  struct Case {
    absl::string_view name;
    void (*mutate)(PrivateLoggerConfig&);
  };
  const Case cases[] = {
      {"empty log_source_name",
       [](PrivateLoggerConfig& config) { config.log_source_name = ""; }},
      {"null log_storage",
       [](PrivateLoggerConfig& config) { config.log_storage = nullptr; }},
      {"zero retention_period",
       [](PrivateLoggerConfig& config) {
         config.retention_period = absl::ZeroDuration();
       }},
      {"infinite retention_period",
       [](PrivateLoggerConfig& config) {
         config.retention_period = absl::InfiniteDuration();
       }},
      {"non-positive max_bytes_per_upload",
       [](PrivateLoggerConfig& config) { config.max_bytes_per_upload = 0; }},
      {"excessive max_bytes_per_upload",
       [](PrivateLoggerConfig& config) {
         config.max_bytes_per_upload = kMaxBytesPerUploadLimit + 1;
       }},
      {"missing default stage config",
       [](PrivateLoggerConfig& config) {
         config.stages = ConfidentialComputeStages{};
         config.confidential_compute = ConfidentialComputeConfig{};
       }},
  };
  for (const Case& test_case : cases) {
    SCOPED_TRACE(test_case.name);
    diag_logger_ = std::make_shared<RecordingDiagnosticLogger>();
    PrivateLoggerConfig config = BaseConfig();
    test_case.mutate(config);
    EXPECT_THAT(PrivateLogger::Create(std::move(config)),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(diag_logger_->codes(),
                ElementsAre(DiagnosticCode::kErrorInvalidConfig));
  }
}

TEST_F(PrivateLoggerTest, LogProtoAndRawBytesAndEmptyUploadSkipsCheckIn) {
  auto fetcher = std::make_shared<FakeFetcher>(
      [](absl::string_view, const CancellationToken&) {
        return FetchResult{};
      });
  auto encoder = std::make_shared<FakeEncoder>();
  absl::StatusOr<std::unique_ptr<PrivateLogger>> logger =
      PrivateLogger::Create(BaseConfig(fetcher, encoder));
  ASSERT_THAT(logger, IsOk());

  // Empty log: no network traffic.
  absl::StatusOr<UploadReport> empty_report = (*logger)->Upload();
  ASSERT_THAT(empty_report, IsOk());
  EXPECT_EQ(empty_report->pending_entries, 0);
  EXPECT_THAT(empty_report->workload_sets, IsEmpty());
  EXPECT_EQ(fetcher->calls(), 0);
  EXPECT_THAT(diag_logger_->codes(),
              ElementsAre(DiagnosticCode::kInfoNothingToUpload));

  // Log a proto and raw bytes.
  ForwardingInfo event;
  event.set_target_uri_prefix("https://example");
  ASSERT_THAT((*logger)->Log(event), IsOk());
  ASSERT_THAT((*logger)->Log("raw"), IsOk());
  EXPECT_THAT(diag_logger_->codes(),
              ElementsAre(DiagnosticCode::kInfoNothingToUpload,
                          DiagnosticCode::kSuccessLogged,
                          DiagnosticCode::kSuccessLogged));
}

TEST_F(PrivateLoggerTest, UploadCommitAndRollbackSemantics) {
  PayloadUploadOutcome next_outcome = PayloadUploadOutcome::kNotStored;
  bool fail_encode = false;
  auto encoder = std::make_shared<FakeEncoder>(
      [&fail_encode](const WorkloadSet& workload_set,
                     absl::Span<const TimestampedInput>)
          -> absl::StatusOr<EncodedPayload> {
        if (fail_encode) {
          return absl::InternalError("encode failed");
        }
        return EncodedPayload(workload_set, "payload");
      });
  auto uploader = std::make_shared<FakeUploader>(
      [&next_outcome](const EncodedPayload&, const CancellationToken&) {
        return PayloadUploadResult{
            .outcome = next_outcome,
            .status = next_outcome == PayloadUploadOutcome::kUploaded
                          ? absl::OkStatus()
                          : absl::UnavailableError("upload failed"),
        };
      });
  absl::StatusOr<std::unique_ptr<PrivateLogger>> logger =
      PrivateLogger::Create(BaseConfig(nullptr, encoder, uploader));
  ASSERT_THAT(logger, IsOk());
  ASSERT_THAT((*logger)->Log("e1"), IsOk());

  // Encode failure rolls back entries.
  fail_encode = true;
  absl::StatusOr<UploadReport> report1 = (*logger)->Upload();
  ASSERT_THAT(report1, IsOk());
  EXPECT_THAT(report1->workload_sets,
              ElementsAre(AllOf(
                  Field(&WorkloadSetUploadReport::workload_set_name, "ws1"),
                  Field(&WorkloadSetUploadReport::outcome,
                        UploadOutcome::kFailedRequeued),
                  Field(&WorkloadSetUploadReport::entry_count, 1))));
  EXPECT_THAT(diag_logger_->codes(),
              Contains(DiagnosticCode::kErrorUploadRequeued));

  // kNotStored also rolls back entries.
  fail_encode = false;
  next_outcome = PayloadUploadOutcome::kNotStored;
  absl::StatusOr<UploadReport> report2 = (*logger)->Upload();
  ASSERT_THAT(report2, IsOk());
  EXPECT_THAT(report2->workload_sets,
              ElementsAre(Field(&WorkloadSetUploadReport::outcome,
                                UploadOutcome::kFailedRequeued)));

  // kUploaded commits entries so a subsequent Upload() selects nothing for ws1.
  next_outcome = PayloadUploadOutcome::kUploaded;
  absl::StatusOr<UploadReport> report3 = (*logger)->Upload();
  ASSERT_THAT(report3, IsOk());
  EXPECT_THAT(report3->workload_sets,
              ElementsAre(Field(&WorkloadSetUploadReport::outcome,
                                UploadOutcome::kSucceeded)));
  EXPECT_THAT(diag_logger_->codes(),
              Contains(DiagnosticCode::kSuccessUploaded));

  absl::StatusOr<UploadReport> report4 = (*logger)->Upload();
  ASSERT_THAT(report4, IsOk());
  EXPECT_THAT(report4->workload_sets, IsEmpty());

  // kMaybeStored commits entries so they are not re-uploaded.
  ASSERT_THAT((*logger)->Log("e2"), IsOk());
  next_outcome = PayloadUploadOutcome::kMaybeStored;
  absl::StatusOr<UploadReport> report5 = (*logger)->Upload();
  ASSERT_THAT(report5, IsOk());
  EXPECT_THAT(report5->workload_sets,
              ElementsAre(Field(&WorkloadSetUploadReport::outcome,
                                UploadOutcome::kFailedNotRequeued)));
  EXPECT_THAT(diag_logger_->codes(),
              Contains(DiagnosticCode::kErrorUploadNotRequeued));

  next_outcome = PayloadUploadOutcome::kUploaded;
  absl::StatusOr<UploadReport> report6 = (*logger)->Upload();
  ASSERT_THAT(report6, IsOk());
  EXPECT_THAT(report6->workload_sets, IsEmpty());
}

TEST_F(PrivateLoggerTest, ExpiredEntriesAreNotUploadedAndCleanedUp) {
  auto fetcher = std::make_shared<FakeFetcher>(
      [](absl::string_view, const CancellationToken&) {
        FetchResult result;
        result.workload_sets.push_back(MakeWorkloadSet("ws1"));
        return result;
      });
  absl::StatusOr<std::unique_ptr<PrivateLogger>> logger =
      PrivateLogger::Create(BaseConfig(fetcher));
  ASSERT_THAT(logger, IsOk());
  ASSERT_THAT((*logger)->Log("old"), IsOk());
  clock_.AdvanceTime(absl::Hours(25));

  absl::StatusOr<UploadReport> report = (*logger)->Upload();
  ASSERT_THAT(report, IsOk());
  EXPECT_EQ(report->pending_entries, 0);
  EXPECT_EQ(fetcher->calls(), 0);
  EXPECT_THAT(diag_logger_->codes(),
              Contains(DiagnosticCode::kInfoEntriesExpiredUncontributed));
}

TEST_F(PrivateLoggerTest,
       BatchLimitBelowMinRowsDropsBatchWithoutBlockingLaterEntries) {
  auto fetcher = std::make_shared<FakeFetcher>(
      [](absl::string_view, const CancellationToken&) {
        FetchResult result;
        result.workload_sets.push_back(
            MakeWorkloadSet("ws1", /*min_output_row_count=*/2));
        return result;
      });
  auto uploader = std::make_shared<FakeUploader>();
  PrivateLoggerConfig config = BaseConfig(fetcher, nullptr, uploader);
  config.max_bytes_per_upload = 5;
  absl::StatusOr<std::unique_ptr<PrivateLogger>> logger =
      PrivateLogger::Create(std::move(config));
  ASSERT_THAT(logger, IsOk());
  ASSERT_THAT((*logger)->Log("aaaa"), IsOk());
  ASSERT_THAT((*logger)->Log("bb"), IsOk());
  ASSERT_THAT((*logger)->Log("cc"), IsOk());

  absl::StatusOr<UploadReport> first = (*logger)->Upload();
  ASSERT_THAT(first, IsOk());
  EXPECT_THAT(first->workload_sets,
              ElementsAre(AllOf(
                  Field(&WorkloadSetUploadReport::workload_set_name, "ws1"),
                  Field(&WorkloadSetUploadReport::outcome,
                        UploadOutcome::kFailedNotRequeued),
                  Field(&WorkloadSetUploadReport::entry_count, 1))));
  EXPECT_EQ(uploader->calls(), 0);
  EXPECT_THAT(diag_logger_->codes(),
              Contains(DiagnosticCode::kErrorBatchLimitBelowMinRows));
  EXPECT_THAT(diag_logger_->codes(),
              Contains(DiagnosticCode::kErrorUploadNotRequeued));

  absl::StatusOr<UploadReport> second = (*logger)->Upload();
  ASSERT_THAT(second, IsOk());
  EXPECT_THAT(
      second->workload_sets,
      ElementsAre(AllOf(
          Field(&WorkloadSetUploadReport::workload_set_name, "ws1"),
          Field(&WorkloadSetUploadReport::outcome, UploadOutcome::kSucceeded),
          Field(&WorkloadSetUploadReport::entry_count, 2))));
  EXPECT_EQ(uploader->calls(), 1);
}

TEST_F(PrivateLoggerTest, ConcurrentUploadFailsImmediately) {
  absl::Notification upload_started;
  absl::Notification release_upload;
  auto fetcher = std::make_shared<FakeFetcher>(
      [&](absl::string_view, const CancellationToken&) {
        upload_started.Notify();
        release_upload.WaitForNotification();
        return FetchResult{};
      });
  absl::StatusOr<std::unique_ptr<PrivateLogger>> logger =
      PrivateLogger::Create(BaseConfig(fetcher));
  ASSERT_THAT(logger, IsOk());
  PrivateLogger& private_logger = **logger;
  ASSERT_THAT(private_logger.Log("entry"), IsOk());

  absl::StatusOr<UploadReport> first_result;
  std::thread first_thread([&] { first_result = private_logger.Upload(); });
  upload_started.WaitForNotification();

  EXPECT_THAT(private_logger.Upload(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(diag_logger_->codes(),
              Contains(DiagnosticCode::kErrorUploadAlreadyRunning));

  release_upload.Notify();
  first_thread.join();
  EXPECT_THAT(first_result, IsOk());
}

TEST_F(PrivateLoggerTest, PreCanceledUploadSkipsCheckIn) {
  auto fetcher = std::make_shared<FakeFetcher>(
      [](absl::string_view, const CancellationToken&) {
        return FetchResult{};
      });
  absl::StatusOr<std::unique_ptr<PrivateLogger>> logger =
      PrivateLogger::Create(BaseConfig(fetcher));
  ASSERT_THAT(logger, IsOk());
  ASSERT_THAT((*logger)->Log("entry"), IsOk());

  CancellationToken token;
  token.Cancel();
  EXPECT_THAT((*logger)->Upload(token), StatusIs(absl::StatusCode::kCancelled));
  EXPECT_EQ(fetcher->calls(), 0);
  EXPECT_THAT(diag_logger_->codes(), Contains(DiagnosticCode::kErrorAborted));
}

struct FailingCountAndForwardingLogStorage : public LogStorage {
  bool fail_count = false;
  bool fail_log = false;
  int log_logger_calls = 0;

  absl::Status Log(const LogEntry&,
                   diagnostics::DiagnosticLogger& logger) override {
    ++log_logger_calls;
    if (fail_log) {
      logger.LogCode(DiagnosticCode::kErrorSqliteTransactionOpen);
      return absl::FailedPreconditionError("tx open");
    }
    return absl::OkStatus();
  }

  absl::StatusOr<UploadBatch> GetLogsToUpload(
      absl::string_view, absl::Time, int64_t,
      diagnostics::DiagnosticLogger&) override {
    return UploadBatch();
  }

  absl::StatusOr<int64_t> CleanUp(CleanupMode, absl::Time,
                                  diagnostics::DiagnosticLogger&) override {
    return 0;
  }

  absl::StatusOr<int64_t> CountPendingEntries(absl::Time) override {
    if (fail_count) {
      return absl::InternalError("count failed");
    }
    return 0;
  }
};

TEST_F(PrivateLoggerTest,
       ForwardsDiagnosticLoggerToStorageAndLogsCountErrorItself) {
  auto storage = std::make_unique<FailingCountAndForwardingLogStorage>();
  FailingCountAndForwardingLogStorage* storage_ptr = storage.get();
  PrivateLoggerConfig config = BaseConfig();
  config.log_storage = std::move(storage);
  absl::StatusOr<std::unique_ptr<PrivateLogger>> logger =
      PrivateLogger::Create(std::move(config));
  ASSERT_THAT(logger, IsOk());

  storage_ptr->fail_log = true;
  EXPECT_THAT((*logger)->Log("x"),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_EQ(storage_ptr->log_logger_calls, 1);
  EXPECT_THAT(diag_logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorSqliteTransactionOpen));

  storage_ptr->fail_count = true;
  EXPECT_THAT((*logger)->Upload(), StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(diag_logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorSqliteTransactionOpen,
                          DiagnosticCode::kErrorStorageCount));
}

struct ScriptedLogStorage : public LogStorage {
  int64_t pending_count = 1;
  bool fail_get_for_ws1 = false;
  bool fail_rollback = false;
  int immediate_cleanup_calls = 0;

  absl::Status Log(const LogEntry&, diagnostics::DiagnosticLogger&) override {
    return absl::OkStatus();
  }

  absl::StatusOr<UploadBatch> GetLogsToUpload(
      absl::string_view workload_set_name, absl::Time, int64_t,
      diagnostics::DiagnosticLogger& logger) override {
    if (fail_get_for_ws1 && workload_set_name == "ws1") {
      logger.LogCode(DiagnosticCode::kErrorStorageSelect);
      return absl::InternalError("select failed");
    }
    return UploadBatch(
        {LogEntry{.timestamp = absl::FromUnixSeconds(1), .value = "entry"}},
        [this](diagnostics::DiagnosticLogger& rb_logger) -> absl::Status {
          if (fail_rollback) {
            rb_logger.LogCode(DiagnosticCode::kErrorStorageRollback);
            return absl::InternalError("rollback failed");
          }
          return absl::OkStatus();
        });
  }

  absl::StatusOr<int64_t> CleanUp(CleanupMode mode, absl::Time,
                                  diagnostics::DiagnosticLogger&) override {
    if (mode == CleanupMode::kImmediate) {
      ++immediate_cleanup_calls;
    }
    return 0;
  }

  absl::StatusOr<int64_t> CountPendingEntries(absl::Time) override {
    return pending_count;
  }
};

TEST_F(PrivateLoggerTest, InsufficientEntriesShortCircuitsBeforeEncode) {
  auto fetcher = std::make_shared<FakeFetcher>(
      [](absl::string_view, const CancellationToken&) {
        FetchResult result;
        result.workload_sets.push_back(
            MakeWorkloadSet("ws1", /*min_output_row_count=*/2));
        return result;
      });
  auto encoder = std::make_shared<FakeEncoder>();
  auto uploader = std::make_shared<FakeUploader>();
  absl::StatusOr<std::unique_ptr<PrivateLogger>> logger =
      PrivateLogger::Create(BaseConfig(fetcher, encoder, uploader));
  ASSERT_THAT(logger, IsOk());
  ASSERT_THAT((*logger)->Log("e1"), IsOk());

  // Only 1 entry < min_output_row_count (2) without hitting byte limit:
  // skips Encode(), rolls back entry, omits from report.
  absl::StatusOr<UploadReport> first = (*logger)->Upload();
  ASSERT_THAT(first, IsOk());
  EXPECT_THAT(first->workload_sets, IsEmpty());
  EXPECT_THAT(encoder->encoded_values(), IsEmpty());
  EXPECT_EQ(uploader->calls(), 0);
  EXPECT_THAT(diag_logger_->codes(),
              ElementsAre(DiagnosticCode::kSuccessLogged,
                          DiagnosticCode::kInfoInsufficientEntries));

  // Logging a second entry allows both entries to be uploaded together.
  ASSERT_THAT((*logger)->Log("e2"), IsOk());
  absl::StatusOr<UploadReport> second = (*logger)->Upload();
  ASSERT_THAT(second, IsOk());
  EXPECT_THAT(
      second->workload_sets,
      ElementsAre(AllOf(
          Field(&WorkloadSetUploadReport::workload_set_name, "ws1"),
          Field(&WorkloadSetUploadReport::outcome, UploadOutcome::kSucceeded),
          Field(&WorkloadSetUploadReport::entry_count, 2))));
  EXPECT_EQ(uploader->calls(), 1);
}

TEST_F(PrivateLoggerTest, InsufficientEntriesWithRollbackFailureReportsError) {
  auto fetcher = std::make_shared<FakeFetcher>(
      [](absl::string_view, const CancellationToken&) {
        FetchResult result;
        result.workload_sets.push_back(
            MakeWorkloadSet("ws1", /*min_output_row_count=*/2));
        return result;
      });
  auto encoder = std::make_shared<FakeEncoder>();
  auto storage = std::make_unique<ScriptedLogStorage>();
  storage->fail_rollback = true;
  PrivateLoggerConfig config = BaseConfig(fetcher, encoder);
  config.log_storage = std::move(storage);
  absl::StatusOr<std::unique_ptr<PrivateLogger>> logger =
      PrivateLogger::Create(std::move(config));
  ASSERT_THAT(logger, IsOk());

  absl::StatusOr<UploadReport> report = (*logger)->Upload();
  ASSERT_THAT(report, IsOk());
  EXPECT_THAT(encoder->encoded_values(), IsEmpty());
  EXPECT_THAT(report->workload_sets,
              ElementsAre(Field(&WorkloadSetUploadReport::outcome,
                                UploadOutcome::kFailedNotRequeued)));
  EXPECT_THAT(diag_logger_->codes(),
              ElementsAre(DiagnosticCode::kInfoInsufficientEntries,
                          DiagnosticCode::kErrorStorageRollback,
                          DiagnosticCode::kErrorUploadNotRequeued));
}

TEST_F(PrivateLoggerTest, RollbackFailureAfterEncodeOrNotStoredReportsError) {
  for (bool fail_encode : {true, false}) {
    SCOPED_TRACE(fail_encode);
    diag_logger_ = std::make_shared<RecordingDiagnosticLogger>();
    auto encoder = std::make_shared<FakeEncoder>(
        [fail_encode](const WorkloadSet& ws, absl::Span<const TimestampedInput>)
            -> absl::StatusOr<EncodedPayload> {
          if (fail_encode) {
            return absl::InternalError("encode failed");
          }
          return EncodedPayload(ws, "payload");
        });
    auto uploader = std::make_shared<FakeUploader>(
        [](const EncodedPayload&, const CancellationToken&) {
          return PayloadUploadResult{
              .outcome = PayloadUploadOutcome::kNotStored,
              .status = absl::UnavailableError("not stored"),
          };
        });
    auto storage = std::make_unique<ScriptedLogStorage>();
    storage->fail_rollback = true;
    PrivateLoggerConfig config = BaseConfig(nullptr, encoder, uploader);
    config.log_storage = std::move(storage);
    absl::StatusOr<std::unique_ptr<PrivateLogger>> logger =
        PrivateLogger::Create(std::move(config));
    ASSERT_THAT(logger, IsOk());

    absl::StatusOr<UploadReport> report = (*logger)->Upload();
    ASSERT_THAT(report, IsOk());
    EXPECT_THAT(report->workload_sets,
                ElementsAre(Field(&WorkloadSetUploadReport::outcome,
                                  UploadOutcome::kFailedNotRequeued)));
    EXPECT_THAT(diag_logger_->codes(),
                ElementsAre(DiagnosticCode::kErrorStorageRollback,
                            DiagnosticCode::kErrorUploadNotRequeued));
  }
}

TEST_F(PrivateLoggerTest, MultiWorkloadSetIsolatesFailuresAndSharesEntries) {
  auto fetcher = std::make_shared<FakeFetcher>(
      [](absl::string_view, const CancellationToken&) {
        FetchResult result;
        result.workload_sets.push_back(MakeWorkloadSet("ws1"));
        result.workload_sets.push_back(MakeWorkloadSet("ws2"));
        return result;
      });
  // 1. Real storage: encode failure on ws1 does not stop ws2; both see "e1".
  {
    auto encoder = std::make_shared<FakeEncoder>(
        [](const WorkloadSet& ws, absl::Span<const TimestampedInput>)
            -> absl::StatusOr<EncodedPayload> {
          if (ws.name() == "ws1") {
            return absl::InternalError("ws1 encode failed");
          }
          return EncodedPayload(ws, "payload");
        });
    absl::StatusOr<std::unique_ptr<PrivateLogger>> logger =
        PrivateLogger::Create(BaseConfig(fetcher, encoder));
    ASSERT_THAT(logger, IsOk());
    ASSERT_THAT((*logger)->Log("e1"), IsOk());

    absl::StatusOr<UploadReport> report = (*logger)->Upload();
    ASSERT_THAT(report, IsOk());
    EXPECT_THAT(
        report->workload_sets,
        ElementsAre(
            AllOf(Field(&WorkloadSetUploadReport::workload_set_name, "ws1"),
                  Field(&WorkloadSetUploadReport::outcome,
                        UploadOutcome::kFailedRequeued)),
            AllOf(Field(&WorkloadSetUploadReport::workload_set_name, "ws2"),
                  Field(&WorkloadSetUploadReport::outcome,
                        UploadOutcome::kSucceeded))));
    EXPECT_THAT(encoder->encoded_values(),
                ElementsAre(ElementsAre("e1"), ElementsAre("e1")));
  }

  // 2. Real storage: upload failure on ws1 does not stop ws2; entries
  // contributed to ws1 are still selected for ws2.
  {
    auto uploader = std::make_shared<FakeUploader>(
        [](const EncodedPayload& payload, const CancellationToken&) {
          if (payload.workload_set().name() == "ws1") {
            return PayloadUploadResult{
                .outcome = PayloadUploadOutcome::kMaybeStored,
                .status = absl::InternalError("ws1 upload failed"),
            };
          }
          return PayloadUploadResult{.outcome = PayloadUploadOutcome::kUploaded,
                                     .status = absl::OkStatus()};
        });
    absl::StatusOr<std::unique_ptr<PrivateLogger>> logger =
        PrivateLogger::Create(BaseConfig(fetcher, nullptr, uploader));
    ASSERT_THAT(logger, IsOk());
    ASSERT_THAT((*logger)->Log("e1"), IsOk());

    absl::StatusOr<UploadReport> report = (*logger)->Upload();
    ASSERT_THAT(report, IsOk());
    EXPECT_THAT(
        report->workload_sets,
        ElementsAre(
            AllOf(Field(&WorkloadSetUploadReport::workload_set_name, "ws1"),
                  Field(&WorkloadSetUploadReport::outcome,
                        UploadOutcome::kFailedNotRequeued)),
            AllOf(Field(&WorkloadSetUploadReport::workload_set_name, "ws2"),
                  Field(&WorkloadSetUploadReport::outcome,
                        UploadOutcome::kSucceeded))));
  }

  // 3. GetLogsToUpload failure on ws1 does not stop ws2.
  {
    auto storage = std::make_unique<ScriptedLogStorage>();
    storage->fail_get_for_ws1 = true;
    PrivateLoggerConfig config = BaseConfig(fetcher);
    config.log_storage = std::move(storage);
    absl::StatusOr<std::unique_ptr<PrivateLogger>> logger =
        PrivateLogger::Create(std::move(config));
    ASSERT_THAT(logger, IsOk());

    absl::StatusOr<UploadReport> report = (*logger)->Upload();
    ASSERT_THAT(report, IsOk());
    EXPECT_THAT(report->workload_sets,
                ElementsAre(AllOf(
                    Field(&WorkloadSetUploadReport::workload_set_name, "ws2"),
                    Field(&WorkloadSetUploadReport::outcome,
                          UploadOutcome::kSucceeded))));
  }
}

TEST_F(PrivateLoggerTest,
       MidFetchCancellationSkipsPartialSetsLogsAbortedOnceAndSkipsCleanup) {
  CancellationToken token;
  auto fetcher = std::make_shared<FakeFetcher>(
      [&token](absl::string_view, const CancellationToken&) {
        token.Cancel();
        FetchResult result;
        result.workload_sets.push_back(MakeWorkloadSet("ws1"));
        result.failed_workload_sets.push_back(
            {.name = "ws2", .status = absl::CancelledError("canceled")});
        return result;
      });
  auto uploader = std::make_shared<FakeUploader>();
  auto storage = std::make_unique<ScriptedLogStorage>();
  ScriptedLogStorage* storage_ptr = storage.get();
  PrivateLoggerConfig config = BaseConfig(fetcher, nullptr, uploader);
  config.log_storage = std::move(storage);
  absl::StatusOr<std::unique_ptr<PrivateLogger>> logger =
      PrivateLogger::Create(std::move(config));
  ASSERT_THAT(logger, IsOk());
  ASSERT_EQ(storage_ptr->immediate_cleanup_calls, 1);

  absl::StatusOr<UploadReport> report = (*logger)->Upload(token);
  ASSERT_THAT(report, IsOk());
  EXPECT_THAT(report->workload_sets, IsEmpty());
  EXPECT_EQ(uploader->calls(), 0);
  EXPECT_EQ(storage_ptr->immediate_cleanup_calls, 1);
  EXPECT_THAT(diag_logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorAborted));
}

TEST_F(PrivateLoggerTest, NonCanceledFetchFailureRunsImmediateCleanup) {
  auto fetcher = std::make_shared<FakeFetcher>(
      [](absl::string_view,
         const CancellationToken&) -> absl::StatusOr<FetchResult> {
        return absl::UnavailableError("server down");
      });
  absl::StatusOr<std::unique_ptr<PrivateLogger>> logger =
      PrivateLogger::Create(BaseConfig(fetcher));
  ASSERT_THAT(logger, IsOk());
  ASSERT_THAT((*logger)->Log("expired"), IsOk());
  clock_.AdvanceTime(absl::Hours(25));
  ASSERT_THAT((*logger)->Log("fresh"), IsOk());

  const auto codes_before = diag_logger_->codes().size();
  EXPECT_THAT((*logger)->Upload(), StatusIs(absl::StatusCode::kUnavailable));
  const std::vector<DiagnosticCode> all_codes = diag_logger_->codes();
  std::vector<DiagnosticCode> new_codes(all_codes.begin() + codes_before,
                                        all_codes.end());
  EXPECT_THAT(new_codes,
              ElementsAre(DiagnosticCode::kInfoEntriesExpiredUncontributed));
}

TEST_F(PrivateLoggerTest,
       MaybeStoredWithCanceledTokenDoesNotLogAbortedAndSkipsFinalCleanup) {
  CancellationToken token;
  auto uploader = std::make_shared<FakeUploader>(
      [&token](const EncodedPayload&, const CancellationToken&) {
        token.Cancel();
        return PayloadUploadResult{
            .outcome = PayloadUploadOutcome::kMaybeStored,
            .status = absl::CancelledError("canceled"),
        };
      });
  auto storage = std::make_unique<ScriptedLogStorage>();
  ScriptedLogStorage* storage_ptr = storage.get();
  PrivateLoggerConfig config = BaseConfig(nullptr, nullptr, uploader);
  config.log_storage = std::move(storage);
  absl::StatusOr<std::unique_ptr<PrivateLogger>> logger =
      PrivateLogger::Create(std::move(config));
  ASSERT_THAT(logger, IsOk());
  ASSERT_EQ(storage_ptr->immediate_cleanup_calls, 1);

  absl::StatusOr<UploadReport> report = (*logger)->Upload(token);
  ASSERT_THAT(report, IsOk());
  EXPECT_THAT(report->workload_sets,
              ElementsAre(Field(&WorkloadSetUploadReport::outcome,
                                UploadOutcome::kFailedNotRequeued)));
  EXPECT_EQ(storage_ptr->immediate_cleanup_calls, 1);
  EXPECT_THAT(diag_logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorUploadNotRequeued));
}

}  // namespace
}  // namespace fcp::client::privatelogger
