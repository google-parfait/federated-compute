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
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "google/longrunning/operations.pb.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "fcp/client/confidentialcompute/common/attestation_measurement_provider.h"
#include "fcp/client/confidentialcompute/common/cancellation_token.h"
#include "fcp/client/confidentialcompute/common/verification_record_logger.h"
#include "fcp/client/confidentialcompute/encode/encoded_payload.h"
#include "fcp/client/confidentialcompute/encode/payload_encoder.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"
#include "fcp/client/confidentialcompute/fetch/workload_set_fetcher.h"
#include "fcp/client/confidentialcompute/http/http_helpers.h"
#include "fcp/client/confidentialcompute/internal/http/fake_http_server.h"
#include "fcp/client/confidentialcompute/storage/client_state_store.h"
#include "fcp/client/confidentialcompute/storage/in_memory_client_state_store.h"
#include "fcp/client/confidentialcompute/upload/payload_upload_result.h"
#include "fcp/client/confidentialcompute/upload/payload_uploader.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/client/diagnostics/test_diagnostic_loggers.h"
#include "fcp/confidentialcompute/client_payload.h"
#include "fcp/confidentialcompute/constants.h"
#include "fcp/confidentialcompute/crypto.h"
#include "fcp/confidentialcompute/crypto_test_util.h"
#include "fcp/confidentialcompute/payload_transparency/payload_transparency.h"
#include "fcp/protos/confidentialcompute/access_policy_endorsement_options.pb.h"
#include "fcp/protos/confidentialcompute/blob_header.pb.h"
#include "fcp/protos/confidentialcompute/key.pb.h"
#include "fcp/protos/confidentialcompute/payload_transparency.pb.h"
#include "fcp/protos/confidentialcompute/signed_endorsements.pb.h"
#include "fcp/protos/confidentialcompute/verification_record.pb.h"
#include "fcp/protos/data_type.pb.h"
#include "fcp/protos/federatedcompute/common.pb.h"
#include "fcp/protos/federatedcompute/confidential_aggregations.pb.h"
#include "fcp/protos/federatedcompute/confidential_encryption_config.pb.h"
#include "fcp/protos/federatedcompute/eligibility_eval_tasks.pb.h"
#include "fcp/protos/federatedcompute/task_assignments.pb.h"
#include "fcp/protos/plan.pb.h"
#include "fcp/protos/population_eligibility_spec.pb.h"

#ifdef FCP_SUPPORT_CBOR
#include "absl/strings/cord.h"
#include "fcp/aggregation/checkpoint/checkpoint_parser.h"
#include "fcp/aggregation/checkpoint/federated_compute_checkpoint_parser.h"
#include "fcp/aggregation/core/tensor.h"
#include "fcp/aggregation/core/tensor_shape.h"
#include "fcp/base/compression.h"
#include "fcp/base/digest.h"
#endif  // FCP_SUPPORT_CBOR

namespace fcp::client::confidentialcompute {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
#ifdef FCP_SUPPORT_CBOR
using ::fcp::aggregation::CheckpointParser;
using ::fcp::aggregation::DT_STRING;
using ::fcp::aggregation::FederatedComputeCheckpointParserFactory;
using ::fcp::aggregation::Tensor;
using ::fcp::aggregation::TensorShape;
using ::fcp::client::diagnostics::NoOpDiagnosticLogger;
using ::testing::Eq;
#endif  // FCP_SUPPORT_CBOR
using ::fcp::client::confidentialcompute::internal::FakeHttpServer;
using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::RecordingDiagnosticLogger;
using ::fcp::confidential_compute::EcdsaP256R1Signer;
using ::fcp::confidential_compute::payload_transparency::
    GetSignedPayloadSigStructureEmitter;
using ::fcp::confidentialcompute::AccessPolicyEndorsementOptions;
using ::fcp::confidentialcompute::AttestationVerificationRecord;
using ::fcp::confidentialcompute::BlobHeader;
using ::fcp::confidentialcompute::Key;
using ::fcp::confidentialcompute::SignedEndorsements;
using ::fcp::confidentialcompute::SignedPayload;
using ::google::internal::federated::plan::ClientOnlyPlan;
using ::google::internal::federated::plan::DataType;
using ::google::internal::federated::plan::ExampleQuerySpec;
using ::google::internal::federated::plan::PopulationEligibilitySpec;
using ::google::internal::federatedcompute::v1::ConfidentialEncryptionConfig;
using ::google::internal::federatedcompute::v1::EligibilityEvalTaskRequest;
using ::google::internal::federatedcompute::v1::EligibilityEvalTaskResponse;
using ::google::internal::federatedcompute::v1::ForwardingInfo;
using ::google::internal::federatedcompute::v1::
    PerformMultipleTaskAssignmentsRequest;
using ::google::internal::federatedcompute::v1::
    PerformMultipleTaskAssignmentsResponse;
using ::google::internal::federatedcompute::v1::
    StartConfidentialAggregationDataUploadResponse;
using ::google::internal::federatedcompute::v1::TaskAssignment;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Optional;
using ::testing::SizeIs;

constexpr absl::string_view kAccessPolicySha256 = "access policy hash";
constexpr absl::string_view kKeyId = "key-id";

class StubFetcher : public WorkloadSetFetcher {
 public:
  absl::StatusOr<FetchResult> Fetch(absl::string_view,
                                    const CancellationToken&) override {
    return FetchResult{};
  }
};

class StubEncoder : public PayloadEncoder {
 public:
  absl::StatusOr<EncodedPayload> Encode(
      const WorkloadSet& workload_set,
      absl::Span<const TimestampedInput>) override {
    return EncodedPayload(workload_set, "");
  }
};

class StubUploader : public PayloadUploader {
 public:
  PayloadUploadResult Upload(const EncodedPayload&,
                             const CancellationToken&) override {
    return {PayloadUploadOutcome::kUploaded, absl::OkStatus()};
  }
};

class FixedAttestationMeasurementProvider
    : public AttestationMeasurementProvider {
 public:
  explicit FixedAttestationMeasurementProvider(std::string measurement)
      : measurement_(std::move(measurement)) {}

  absl::StatusOr<std::string> GetMeasurement(
      absl::string_view, absl::string_view,
      const CancellationToken&) const override {
    return measurement_;
  }

 private:
  std::string measurement_;
};

class RecordingVerificationRecordLogger : public VerificationRecordLogger {
 public:
  void Log(absl::string_view record) override {
    records_.push_back(std::string(record));
  }

  const std::vector<std::string>& records() const { return records_; }

 private:
  std::vector<std::string> records_;
};

std::shared_ptr<FakeHttpServer> DummyServer() {
  return std::make_shared<FakeHttpServer>(
      [](const FakeHttpServer::Request&)
          -> std::optional<FakeHttpServer::Response> {
        return FakeHttpServer::Response{.code = 503};
      });
}

ConfidentialComputeConfig ValidConfig(
    std::shared_ptr<FakeHttpServer> server = DummyServer()) {
  return ConfidentialComputeConfig{
      .server_uri = "https://server",
      .api_key = "api_key",
      .endorsement_options = AccessPolicyEndorsementOptions(),
      .http_client_factory =
          FakeHttpServer::CreateClientFactory(std::move(server)),
      .client_state_store = std::make_shared<InMemoryClientStateStore>(),
  };
}

std::tuple<SignedPayload, Key> CreateSignedPayload(
    std::string payload, SignedPayload::Signature::Headers headers = {}) {
  auto signer = EcdsaP256R1Signer::Create();
  Key verifying_key;
  verifying_key.set_algorithm(Key::ECDSA_P256);
  verifying_key.set_purpose(Key::VERIFY);
  verifying_key.set_key_material(signer.GetPublicKey());
  verifying_key.set_key_id(verifying_key.key_material().substr(0, 6));
  headers.set_algorithm(verifying_key.algorithm());

  SignedPayload signed_payload;
  signed_payload.set_payload(std::move(payload));
  SignedPayload::Signature* signature = signed_payload.add_signatures();
  signature->set_headers(headers.SerializeAsString());
  signature->set_verifying_key_id(verifying_key.key_id());
  std::string to_sign;
  GetSignedPayloadSigStructureEmitter(signature->headers(),
                                      signed_payload.payload())(
      [&to_sign](absl::string_view part) { absl::StrAppend(&to_sign, part); });
  signature->set_raw_signature(signer.Sign(to_sign));
  return {std::move(signed_payload), std::move(verifying_key)};
}

TEST(CreateConfidentialComputeStagesTest, ValidatesRequiredConfigFields) {
  struct Case {
    absl::string_view name;
    void (*mutate)(ConfidentialComputeConfig&);
  };
  const Case cases[] = {
      {"empty server_uri",
       [](ConfidentialComputeConfig& config) { config.server_uri = ""; }},
      {"insecure http server_uri",
       [](ConfidentialComputeConfig& config) {
         config.server_uri = "http://server";
       }},
      {"http localhost disallowed by default",
       [](ConfidentialComputeConfig& config) {
         config.server_uri = "http://localhost:8080";
       }},
      {"server_uri with query",
       [](ConfidentialComputeConfig& config) {
         config.server_uri = "https://server?a=1";
       }},
      {"server_uri with fragment",
       [](ConfidentialComputeConfig& config) {
         config.server_uri = "https://server#frag";
       }},
      {"empty api_key",
       [](ConfidentialComputeConfig& config) { config.api_key = ""; }},
      {"missing http_client_factory",
       [](ConfidentialComputeConfig& config) {
         config.http_client_factory = nullptr;
       }},
      {"missing endorsement_options",
       [](ConfidentialComputeConfig& config) {
         config.endorsement_options = std::nullopt;
       }},
      {"missing client_state_store",
       [](ConfidentialComputeConfig& config) {
         config.client_state_store = nullptr;
       }},
  };
  for (const Case& test_case : cases) {
    SCOPED_TRACE(test_case.name);
    auto diag_logger = std::make_shared<RecordingDiagnosticLogger>();
    ConfidentialComputeConfig config = ValidConfig();
    config.diagnostic_logger = diag_logger;
    test_case.mutate(config);
    EXPECT_THAT(CreateConfidentialComputeStages(std::move(config)),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(diag_logger->codes(), IsEmpty());
  }
}

TEST(CreateConfidentialComputeStagesTest, AllowsLocalhostWhenConfigured) {
  EligibilityEvalTaskResponse check_in;
  check_in.mutable_rejection_info();
  auto server = std::make_shared<FakeHttpServer>(
      [check_in_body =
           check_in.SerializeAsString()](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        if (absl::StrContains(request.uri, "/upload/") ||
            absl::StrContains(request.uri, ":submit")) {
          return FakeHttpServer::Response{.code = 200};
        }
        return FakeHttpServer::Response{.code = 200, .body = check_in_body};
      });

  auto diag_logger = std::make_shared<RecordingDiagnosticLogger>();
  ConfidentialComputeConfig config = ValidConfig(server);
  config.server_uri = "http://localhost:8080";
  config.api_key = "";
  config.allow_localhost = true;
  config.diagnostic_logger = diag_logger;
  absl::StatusOr<ConfidentialComputeStages> stages =
      CreateConfidentialComputeStages(std::move(config));
  ASSERT_THAT(stages, IsOk());

  EXPECT_THAT(stages->fetcher->Fetch("population", CancellationToken::Never()),
              IsOk());

  ForwardingInfo localhost_forwarding;
  localhost_forwarding.set_target_uri_prefix("http://localhost:8080");
  EncodedPayload payload(
      WorkloadSet(
          "population", "workload_set", /*output_vector_names=*/{},
          /*min_output_row_count=*/0, UnverifiedEncryptionKey{},
          UploadTokens{
              .aggregation_id = "agg",
              .client_token = "tok",
              .resource_name = "res",
              .data_upload_forwarding_info = localhost_forwarding,
              .aggregation_protocol_forwarding_info = localhost_forwarding,
          }),
      "encrypted");
  PayloadUploadResult upload_result =
      stages->uploader->Upload(payload, CancellationToken::Never());
  EXPECT_EQ(upload_result.outcome, PayloadUploadOutcome::kUploaded);
  EXPECT_THAT(upload_result.status, IsOk());
  EXPECT_THAT(server->requests(), SizeIs(3));
  EXPECT_THAT(diag_logger->codes(),
              ElementsAre(DiagnosticCode::kInfoCheckinRejected));
}

TEST(CreateConfidentialComputeStagesTest, AllOverridesNeedEmptyConfig) {
  auto fetcher = std::make_shared<StubFetcher>();
  auto encoder = std::make_shared<StubEncoder>();
  auto uploader = std::make_shared<StubUploader>();
  absl::StatusOr<ConfidentialComputeStages> stages =
      CreateConfidentialComputeStages(
          ConfidentialComputeConfig{},
          ConfidentialComputeStages{
              .fetcher = fetcher, .encoder = encoder, .uploader = uploader});
  ASSERT_THAT(stages, IsOk());
  EXPECT_EQ(stages->fetcher, fetcher);
  EXPECT_EQ(stages->encoder, encoder);
  EXPECT_EQ(stages->uploader, uploader);
}

TEST(CreateConfidentialComputeStagesTest,
     PartialOverridesSkipOnlyUnneededFields) {
  // Custom fetcher + encoder: only uploader needs api_key and
  // http_client_factory.
  auto fetcher = std::make_shared<StubFetcher>();
  auto encoder = std::make_shared<StubEncoder>();
  auto uploader = std::make_shared<StubUploader>();
  {
    ConfidentialComputeConfig config;
    config.api_key = "api_key";
    config.http_client_factory =
        FakeHttpServer::CreateClientFactory(DummyServer());
    absl::StatusOr<ConfidentialComputeStages> stages =
        CreateConfidentialComputeStages(
            std::move(config),
            ConfidentialComputeStages{.fetcher = fetcher, .encoder = encoder});
    ASSERT_THAT(stages, IsOk());
    EXPECT_EQ(stages->fetcher, fetcher);
    EXPECT_EQ(stages->encoder, encoder);
    EXPECT_NE(stages->uploader, nullptr);
  }

  // Fails if uploader's required api_key or http_client_factory is missing.
  {
    ConfidentialComputeConfig missing_api_key;
    missing_api_key.http_client_factory =
        FakeHttpServer::CreateClientFactory(DummyServer());
    EXPECT_THAT(
        CreateConfidentialComputeStages(
            std::move(missing_api_key),
            ConfidentialComputeStages{.fetcher = fetcher, .encoder = encoder}),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    ConfidentialComputeConfig missing_factory;
    missing_factory.api_key = "api_key";
    EXPECT_THAT(
        CreateConfidentialComputeStages(
            std::move(missing_factory),
            ConfidentialComputeStages{.fetcher = fetcher, .encoder = encoder}),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Custom encoder + uploader: default fetcher still requires api_key.
  {
    ConfidentialComputeConfig missing_api_key;
    missing_api_key.server_uri = "https://server";
    missing_api_key.http_client_factory =
        FakeHttpServer::CreateClientFactory(DummyServer());
    EXPECT_THAT(CreateConfidentialComputeStages(
                    std::move(missing_api_key),
                    ConfidentialComputeStages{.encoder = encoder,
                                              .uploader = uploader}),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Custom fetcher + uploader: default encoder does not require api_key.
  {
    ConfidentialComputeConfig encoder_only;
    encoder_only.endorsement_options = AccessPolicyEndorsementOptions();
    encoder_only.client_state_store =
        std::make_shared<InMemoryClientStateStore>();
    EXPECT_THAT(CreateConfidentialComputeStages(
                    std::move(encoder_only),
                    ConfidentialComputeStages{.fetcher = fetcher,
                                              .uploader = uploader}),
                IsOk());
  }
}

TEST(CreateConfidentialComputeStagesTest,
     DefaultStagesLogToSharedDiagnosticLogger) {
  auto server = DummyServer();
  auto diag_logger = std::make_shared<RecordingDiagnosticLogger>();
  ConfidentialComputeConfig config = ValidConfig(server);
  config.diagnostic_logger = diag_logger;
  absl::StatusOr<ConfidentialComputeStages> stages =
      CreateConfidentialComputeStages(std::move(config));
  ASSERT_THAT(stages, IsOk());

  // 1. Default fetcher logs HTTP 503.
  EXPECT_THAT(stages->fetcher->Fetch("population", CancellationToken::Never()),
              StatusIs(absl::StatusCode::kUnavailable));

  // 2. Default encoder logs missing entry column.
  WorkloadSet empty_columns("population", "ws", /*output_vector_names=*/{},
                            /*min_output_row_count=*/0,
                            UnverifiedEncryptionKey{}, UploadTokens{});
  EXPECT_THAT(stages->encoder->Encode(
                  empty_columns,
                  {{.timestamp = absl::FromUnixSeconds(1), .value = "v"}}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // 3. Default uploader logs request creation error on empty UploadTokens.
  PayloadUploadResult upload_result = stages->uploader->Upload(
      EncodedPayload(empty_columns, "payload"), CancellationToken::Never());
  EXPECT_EQ(upload_result.outcome, PayloadUploadOutcome::kNotStored);
  EXPECT_THAT(upload_result.status,
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(diag_logger->codes(),
              ElementsAre(DiagnosticCode::kErrorHttpServerError,
                          DiagnosticCode::kErrorPlanMissingEntryColumn,
                          DiagnosticCode::kErrorRequestCreation));
}

TEST(CreateConfidentialComputeStagesTest, EndToEndFetchEncodeAndUpload) {
  auto [public_key, private_key] =
      fcp::confidential_compute::GenerateHpkeKeyProtoPair(kKeyId);
  AccessPolicyEndorsementOptions endorsement_options;
  SignedPayload::Signature::Headers key_headers;
  key_headers.set_access_policy_sha256(std::string(kAccessPolicySha256));
  key_headers.add_claims(
      "https://github.com/project-oak/oak/blob/main/docs/tr/claim/92939.md");
  SignedPayload::Signature::Headers oak_headers;
  oak_headers.set_endorsed_evidence_sha256("endorsed evidence hash");
  key_headers.mutable_oak_application_signature()->set_headers(
      oak_headers.SerializeAsString());
  ConfidentialEncryptionConfig encryption_config;
  std::tie(*encryption_config.mutable_encryption_key(),
           *endorsement_options.add_kms_verifying_keys()) =
      CreateSignedPayload(public_key.SerializeAsString(), key_headers);

  SignedEndorsements::PipelineConfiguration pipeline_configuration;
  pipeline_configuration.set_access_policy_sha256(
      std::string(kAccessPolicySha256));
  SignedEndorsements signed_endorsements;
  std::tie(*signed_endorsements.mutable_pipeline_configuration(),
           *endorsement_options.add_access_policy_verifying_keys()) =
      CreateSignedPayload(pipeline_configuration.SerializeAsString());

  ClientOnlyPlan plan;
  ExampleQuerySpec* query_spec =
      plan.mutable_phase()->mutable_example_query_spec();
  query_spec->mutable_privacy_id_config();
  ExampleQuerySpec::ExampleQuery* query = query_spec->add_example_queries();
  ExampleQuerySpec::OutputVectorSpec entry_spec;
  entry_spec.set_vector_name(fcp::confidential_compute::kPrivateLoggerEntryKey);
  entry_spec.set_data_type(DataType::STRING);
  (*query->mutable_output_vector_specs())["q/entry"] = entry_spec;
  ExampleQuerySpec::OutputVectorSpec time_spec;
  time_spec.set_vector_name(fcp::confidential_compute::kEventTimeColumnName);
  time_spec.set_data_type(DataType::STRING);
  (*query->mutable_output_vector_specs())["q/time"] = time_spec;

  PopulationEligibilitySpec pop_spec;
  PopulationEligibilitySpec::TaskInfo* task_info = pop_spec.add_task_info();
  task_info->set_task_name("task_1");
  task_info->set_task_assignment_mode(
      PopulationEligibilitySpec::TaskInfo::TASK_ASSIGNMENT_MODE_MULTIPLE);

  EligibilityEvalTaskResponse check_in;
  check_in.set_session_id("session");
  check_in.mutable_task_assignment_forwarding_info()->set_target_uri_prefix(
      "https://server");
  check_in.mutable_eligibility_eval_task()
      ->mutable_population_eligibility_spec()
      ->mutable_inline_resource()
      ->set_data(pop_spec.SerializeAsString());

  PerformMultipleTaskAssignmentsResponse assignments;
  TaskAssignment* assignment = assignments.add_task_assignments();
  assignment->set_task_name("task_1");
  assignment->set_aggregation_id("agg_1");
  assignment->set_authorization_token("auth_1");
  assignment->mutable_plan()->mutable_inline_resource()->set_data(
      plan.SerializeAsString());
  assignment->mutable_confidential_aggregation_info()
      ->mutable_signed_endorsements()
      ->mutable_inline_resource()
      ->set_data(signed_endorsements.SerializeAsString());
  assignment->mutable_aggregation_data_forwarding_info()->set_target_uri_prefix(
      "https://server");

  StartConfidentialAggregationDataUploadResponse start_response;
  start_response.set_client_token("client_1");
  start_response.mutable_resource()->set_resource_name("res_1");
  start_response.mutable_resource()
      ->mutable_data_upload_forwarding_info()
      ->set_target_uri_prefix("https://server");
  start_response.mutable_aggregation_protocol_forwarding_info()
      ->set_target_uri_prefix("https://server");
  start_response.mutable_encryption_config()
      ->mutable_inline_resource()
      ->set_data(encryption_config.SerializeAsString());
  google::longrunning::Operation start_op;
  start_op.set_done(true);
  start_op.mutable_response()->PackFrom(start_response);

  std::string uploaded_blob;
  bool submitted = false;
  bool saw_checkin = false;
  bool saw_task_assignment = false;
  auto server = std::make_shared<FakeHttpServer>(
      [&, check_in_body = check_in.SerializeAsString(),
       assignments_body = assignments.SerializeAsString(),
       start_body =
           start_op.SerializeAsString()](const FakeHttpServer::Request& request)
          -> std::optional<FakeHttpServer::Response> {
        EXPECT_THAT(FindHeader(request.headers, "x-goog-api-key"),
                    Optional(std::string("test-api-key")));
        if (absl::StrContains(request.uri, ":performmultiple")) {
          saw_task_assignment = true;
          PerformMultipleTaskAssignmentsRequest parsed;
          EXPECT_TRUE(parsed.ParseFromString(request.body));
          EXPECT_EQ(parsed.client_version().version_code(), "v1.2");
          EXPECT_EQ(parsed.attestation_measurement().value(),
                    "device-measurement");
          return FakeHttpServer::Response{.code = 200,
                                          .body = assignments_body};
        }
        if (absl::StrContains(request.uri, ":startdataupload")) {
          return FakeHttpServer::Response{.code = 200, .body = start_body};
        }
        if (absl::StrContains(request.uri, "/upload/")) {
          uploaded_blob = request.body;
          return FakeHttpServer::Response{.code = 200};
        }
        if (absl::StrContains(request.uri, ":submit")) {
          submitted = true;
          return FakeHttpServer::Response{.code = 200};
        }
        saw_checkin = true;
        EligibilityEvalTaskRequest parsed;
        EXPECT_TRUE(parsed.ParseFromString(request.body));
        EXPECT_EQ(parsed.client_version().version_code(), "v1.2");
        return FakeHttpServer::Response{.code = 200, .body = check_in_body};
      });

  auto state_store = std::make_shared<InMemoryClientStateStore>();
  auto record_logger = std::make_shared<RecordingVerificationRecordLogger>();
  auto diag_logger = std::make_shared<RecordingDiagnosticLogger>();

  absl::StatusOr<ConfidentialComputeStages> stages =
      CreateConfidentialComputeStages(ConfidentialComputeConfig{
          .server_uri = "https://server",
          .api_key = "test-api-key",
          .client_version = "v1.2",
          .attestation_measurement_provider =
              std::make_shared<FixedAttestationMeasurementProvider>(
                  "device-measurement"),
          .endorsement_options = endorsement_options,
          .http_client_factory = FakeHttpServer::CreateClientFactory(server),
          .client_state_store = state_store,
          .verification_record_logger = record_logger,
          .diagnostic_logger = diag_logger,
      });
  ASSERT_THAT(stages, IsOk());

  absl::StatusOr<FetchResult> fetch_result =
      stages->fetcher->Fetch("population", CancellationToken::Never());
  ASSERT_THAT(fetch_result, IsOk());
  ASSERT_THAT(fetch_result->workload_sets, SizeIs(1));
  EXPECT_EQ(fetch_result->workload_sets[0].privacy_id_mode(),
            PrivacyIdMode::kStatic);

  std::vector<TimestampedInput> inputs = {
      {.timestamp = absl::FromUnixSeconds(10), .value = "hello"},
      {.timestamp = absl::FromUnixSeconds(20), .value = "world"},
  };
  absl::StatusOr<EncodedPayload> encoded =
      stages->encoder->Encode(fetch_result->workload_sets[0], inputs);
  ASSERT_THAT(encoded, IsOk());

  PayloadUploadResult upload_result =
      stages->uploader->Upload(*encoded, CancellationToken::Never());
  EXPECT_EQ(upload_result.outcome, PayloadUploadOutcome::kUploaded);
  EXPECT_THAT(upload_result.status, IsOk());
  EXPECT_TRUE(saw_checkin);
  EXPECT_TRUE(saw_task_assignment);
  EXPECT_TRUE(submitted);
  EXPECT_THAT(diag_logger->codes(), IsEmpty());

  ASSERT_THAT(record_logger->records(), SizeIs(1));
  AttestationVerificationRecord record;
  ASSERT_TRUE(record.ParseFromString(record_logger->records()[0]));
  EXPECT_EQ(record.encryption_key().SerializeAsString(),
            encryption_config.encryption_key().SerializeAsString());

  absl::string_view remaining = uploaded_blob;
  absl::StatusOr<fcp::confidential_compute::ClientPayloadHeader> header =
      fcp::confidential_compute::DecodeAndConsumeClientPayloadHeader(remaining);
  ASSERT_THAT(header, IsOk());
  EXPECT_TRUE(header->is_gzip_compressed);
  BlobHeader blob_header;
  ASSERT_TRUE(blob_header.ParseFromString(header->serialized_blob_header));
  EXPECT_THAT(blob_header.blob_id(), Not(IsEmpty()));
  EXPECT_EQ(blob_header.key_id(), kKeyId);
  EXPECT_EQ(blob_header.access_policy_sha256(), kAccessPolicySha256);

#ifdef FCP_SUPPORT_CBOR
  fcp::confidential_compute::MessageDecryptor decryptor({private_key});
  absl::StatusOr<std::string> decrypted = decryptor.Decrypt(
      remaining, header->serialized_blob_header,
      header->encrypted_symmetric_key, header->serialized_blob_header,
      header->encapsulated_public_key, kKeyId);
  ASSERT_THAT(decrypted, IsOk());
  absl::StatusOr<absl::Cord> checkpoint = fcp::UncompressWithGzip(*decrypted);
  ASSERT_THAT(checkpoint, IsOk());

  FederatedComputeCheckpointParserFactory parser_factory;
  absl::StatusOr<std::unique_ptr<CheckpointParser>> parser =
      parser_factory.Create(*checkpoint);
  ASSERT_THAT(parser, IsOk());
  absl::StatusOr<Tensor> entries = (*parser)->GetTensor("q/entry");
  ASSERT_THAT(entries, IsOk());
  EXPECT_THAT(entries->AsSpan<absl::string_view>(),
              ElementsAre("hello", "world"));

  NoOpDiagnosticLogger no_logger;
  absl::StatusOr<ClientState> state =
      state_store->Update([](ClientState&) {}, no_logger);
  ASSERT_THAT(state, IsOk());
  ASSERT_TRUE(state->privacy_id_seed.has_value());
  const std::string expected_privacy_id =
      fcp::ComputeSHA256(
          fcp::ComputeSHA256(absl::StrCat(*state->privacy_id_seed, "task_1")))
          .substr(0, 16);
  absl::StatusOr<Tensor> privacy_id =
      (*parser)->GetTensor(fcp::confidential_compute::kPrivacyIdColumnName);
  ASSERT_THAT(privacy_id, IsOk());
  EXPECT_THAT(privacy_id->dtype(), Eq(DT_STRING));
  EXPECT_THAT(privacy_id->shape(), Eq(TensorShape({1})));
  EXPECT_THAT(privacy_id->AsSpan<absl::string_view>(),
              ElementsAre(expected_privacy_id));
#else
  (void)private_key;
#endif  // FCP_SUPPORT_CBOR
}

}  // namespace
}  // namespace fcp::client::confidentialcompute
