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
#include "fcp/client/confidentialcompute/encode/confidential_compute_payload_encoder.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/container/btree_map.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "fcp/client/confidentialcompute/common/verification_record_logger.h"
#include "fcp/client/confidentialcompute/encode/encoded_payload.h"
#include "fcp/client/confidentialcompute/encode/payload_encoder.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"
#include "fcp/client/confidentialcompute/storage/client_state_store.h"
#include "fcp/client/confidentialcompute/storage/in_memory_client_state_store.h"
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
using ::testing::Eq;
#endif  // FCP_SUPPORT_CBOR
using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::NoOpDiagnosticLogger;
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
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::SizeIs;

constexpr absl::string_view kAccessPolicySha256 = "access policy hash";
constexpr absl::string_view kKeyId = "key-id";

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

SignedPayload::Signature::Headers EncryptionKeyHeaders() {
  SignedPayload::Signature::Headers headers;
  headers.set_access_policy_sha256(std::string(kAccessPolicySha256));
  headers.add_claims(
      "https://github.com/project-oak/oak/blob/main/docs/tr/claim/92939.md");
  SignedPayload::Signature::Headers oak_headers;
  oak_headers.set_endorsed_evidence_sha256("endorsed evidence hash");
  headers.mutable_oak_application_signature()->set_headers(
      oak_headers.SerializeAsString());
  return headers;
}

struct TestKey {
  UnverifiedEncryptionKey unverified_key;
  AccessPolicyEndorsementOptions options;
  std::string private_key;
};

TestKey CreateTestKey() {
  TestKey test_key;
  auto [public_key, private_key] =
      fcp::confidential_compute::GenerateHpkeKeyProtoPair(kKeyId);
  test_key.private_key = std::move(private_key);
  std::tie(test_key.unverified_key.signed_encryption_key,
           *test_key.options.add_kms_verifying_keys()) =
      CreateSignedPayload(public_key.SerializeAsString(),
                          EncryptionKeyHeaders());
  SignedEndorsements::PipelineConfiguration pipeline_configuration;
  pipeline_configuration.set_access_policy_sha256(
      std::string(kAccessPolicySha256));
  std::tie(test_key.unverified_key.signed_pipeline_configuration,
           *test_key.options.add_access_policy_verifying_keys()) =
      CreateSignedPayload(pipeline_configuration.SerializeAsString());
  return test_key;
}

WorkloadSet MakeWorkloadSet(
    UnverifiedEncryptionKey key, int64_t min_output_row_count = 0,
    PrivacyIdMode privacy_id_mode = PrivacyIdMode::kNone,
    std::string name = "workload_set") {
  return WorkloadSet(
      "population", std::move(name),
      {{"out", std::string(fcp::confidential_compute::kPrivateLoggerEntryKey)},
       {"time", std::string(fcp::confidential_compute::kEventTimeColumnName)}},
      min_output_row_count, std::move(key), UploadTokens{}, privacy_id_mode);
}

std::vector<TimestampedInput> Inputs() {
  return {{.timestamp = absl::FromUnixSeconds(1), .value = "first"},
          {.timestamp = absl::FromUnixSeconds(2), .value = "second"}};
}

absl::StatusOr<BlobHeader> DecodeAndCheckClientPayloadHeader(
    absl::string_view encrypted_payload) {
  absl::string_view encoded = encrypted_payload;
  absl::StatusOr<fcp::confidential_compute::ClientPayloadHeader> header =
      fcp::confidential_compute::DecodeAndConsumeClientPayloadHeader(encoded);
  if (!header.ok()) {
    return header.status();
  }
  EXPECT_TRUE(header->is_gzip_compressed);
  EXPECT_THAT(header->encrypted_symmetric_key, Not(IsEmpty()));
  EXPECT_THAT(header->encapsulated_public_key, Not(IsEmpty()));
  EXPECT_THAT(encoded, Not(IsEmpty()));
  BlobHeader blob_header;
  if (!blob_header.ParseFromString(header->serialized_blob_header)) {
    return absl::InvalidArgumentError("Failed to parse BlobHeader");
  }
  return blob_header;
}

#ifdef FCP_SUPPORT_CBOR
absl::StatusOr<std::unique_ptr<CheckpointParser>> DecryptAndParseCheckpoint(
    absl::string_view encrypted_payload, absl::string_view private_key,
    BlobHeader* blob_header_out = nullptr) {
  absl::string_view encoded = encrypted_payload;
  absl::StatusOr<fcp::confidential_compute::ClientPayloadHeader> header =
      fcp::confidential_compute::DecodeAndConsumeClientPayloadHeader(encoded);
  if (!header.ok()) {
    return header.status();
  }
  EXPECT_TRUE(header->is_gzip_compressed);
  if (blob_header_out != nullptr &&
      !blob_header_out->ParseFromString(header->serialized_blob_header)) {
    return absl::InvalidArgumentError("Failed to parse BlobHeader");
  }
  fcp::confidential_compute::MessageDecryptor decryptor({private_key});
  absl::StatusOr<std::string> decrypted = decryptor.Decrypt(
      encoded, header->serialized_blob_header, header->encrypted_symmetric_key,
      header->serialized_blob_header, header->encapsulated_public_key, kKeyId);
  if (!decrypted.ok()) {
    return decrypted.status();
  }
  absl::StatusOr<absl::Cord> checkpoint = fcp::UncompressWithGzip(*decrypted);
  if (!checkpoint.ok()) {
    return checkpoint.status();
  }
  FederatedComputeCheckpointParserFactory parser_factory;
  return parser_factory.Create(*checkpoint);
}
#endif  // FCP_SUPPORT_CBOR

class FailingClientStateStore : public ClientStateStore {
 public:
  explicit FailingClientStateStore(absl::Status error)
      : error_(std::move(error)) {}

  absl::StatusOr<ClientState> Read() override { return error_; }

  absl::StatusOr<ClientState> Update(absl::FunctionRef<void(ClientState&)>,
                                     diagnostics::DiagnosticLogger&) override {
    return error_;
  }

 private:
  absl::Status error_;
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

class ConfidentialComputePayloadEncoderTest : public ::testing::Test {
 protected:
  ConfidentialComputePayloadEncoder CreateEncoder(
      std::optional<AccessPolicyEndorsementOptions> options,
      std::shared_ptr<ClientStateStore> client_state_store = nullptr) {
    return ConfidentialComputePayloadEncoder(
        ConfidentialComputePayloadEncoder::Params{
            .endorsement_options = std::move(options),
            .client_state_store = client_state_store != nullptr
                                      ? std::move(client_state_store)
                                      : client_state_store_,
            .verification_record_logger = record_logger_,
            .diagnostic_logger = logger_,
        });
  }

  std::shared_ptr<InMemoryClientStateStore> client_state_store_ =
      std::make_shared<InMemoryClientStateStore>();
  std::shared_ptr<RecordingVerificationRecordLogger> record_logger_ =
      std::make_shared<RecordingVerificationRecordLogger>();
  std::shared_ptr<RecordingDiagnosticLogger> logger_ =
      std::make_shared<RecordingDiagnosticLogger>();
};

TEST_F(ConfidentialComputePayloadEncoderTest,
       VerifiedKeyGivesADecryptablePayloadAndARecord) {
  TestKey test_key = CreateTestKey();
  ConfidentialComputePayloadEncoder encoder = CreateEncoder(test_key.options);
  absl::StatusOr<EncodedPayload> payload =
      encoder.Encode(MakeWorkloadSet(test_key.unverified_key), Inputs());
  ASSERT_THAT(payload, IsOk());
  EXPECT_THAT(logger_->codes(), IsEmpty());

  absl::StatusOr<BlobHeader> blob_header =
      DecodeAndCheckClientPayloadHeader(payload->encrypted_payload());
  ASSERT_THAT(blob_header, IsOk());
  EXPECT_THAT(blob_header->blob_id(), Not(IsEmpty()));
  EXPECT_EQ(blob_header->key_id(), kKeyId);
  EXPECT_EQ(blob_header->access_policy_sha256(), kAccessPolicySha256);

#ifdef FCP_SUPPORT_CBOR
  absl::StatusOr<std::unique_ptr<CheckpointParser>> parser =
      DecryptAndParseCheckpoint(payload->encrypted_payload(),
                                test_key.private_key);
  ASSERT_THAT(parser, IsOk());

  absl::StatusOr<Tensor> entry_tensor = (*parser)->GetTensor("out");
  ASSERT_THAT(entry_tensor, IsOk());
  EXPECT_THAT(entry_tensor->dtype(), Eq(DT_STRING));
  EXPECT_THAT(entry_tensor->AsSpan<absl::string_view>(),
              ElementsAre("first", "second"));

  absl::StatusOr<Tensor> time_tensor = (*parser)->GetTensor("time");
  ASSERT_THAT(time_tensor, IsOk());
  EXPECT_THAT(
      time_tensor->AsSpan<absl::string_view>(),
      ElementsAre("1970-01-01T00:00:01+00:00", "1970-01-01T00:00:02+00:00"));

  EXPECT_THAT(
      (*parser)->GetTensor(fcp::confidential_compute::kPrivacyIdColumnName),
      Not(IsOk()));
#endif  // FCP_SUPPORT_CBOR

  ASSERT_THAT(record_logger_->records(), SizeIs(1));
  AttestationVerificationRecord record;
  ASSERT_TRUE(record.ParseFromString(record_logger_->records()[0]));
  EXPECT_EQ(record.encryption_key().SerializeAsString(),
            test_key.unverified_key.signed_encryption_key.SerializeAsString());
  EXPECT_EQ(record.pipeline_configuration().SerializeAsString(),
            test_key.unverified_key.signed_pipeline_configuration
                .SerializeAsString());
}

TEST_F(ConfidentialComputePayloadEncoderTest,
       StaticPrivacyIdDerivesAndIncludesPrivacyIdTensor) {
  const std::string seed(32, '\x42');
  NoOpDiagnosticLogger no_logger;
  ASSERT_THAT(client_state_store_->Update(
                  [&seed](ClientState& state) { state.privacy_id_seed = seed; },
                  no_logger),
              IsOk());

  TestKey test_key = CreateTestKey();
  ConfidentialComputePayloadEncoder encoder = CreateEncoder(test_key.options);

  absl::StatusOr<EncodedPayload> payload_a = encoder.Encode(
      MakeWorkloadSet(test_key.unverified_key, /*min_output_row_count=*/0,
                      PrivacyIdMode::kStatic, "workload_a"),
      Inputs());
  ASSERT_THAT(payload_a, IsOk());
  EXPECT_THAT(logger_->codes(), IsEmpty());
  ASSERT_THAT(DecodeAndCheckClientPayloadHeader(payload_a->encrypted_payload()),
              IsOk());

  absl::StatusOr<EncodedPayload> payload_b = encoder.Encode(
      MakeWorkloadSet(test_key.unverified_key, /*min_output_row_count=*/0,
                      PrivacyIdMode::kStatic, "workload_b"),
      Inputs());
  ASSERT_THAT(payload_b, IsOk());
  ASSERT_THAT(DecodeAndCheckClientPayloadHeader(payload_b->encrypted_payload()),
              IsOk());

#ifdef FCP_SUPPORT_CBOR
  absl::StatusOr<std::unique_ptr<CheckpointParser>> parser_a =
      DecryptAndParseCheckpoint(payload_a->encrypted_payload(),
                                test_key.private_key);
  ASSERT_THAT(parser_a, IsOk());
  absl::StatusOr<Tensor> privacy_id_a =
      (*parser_a)->GetTensor(fcp::confidential_compute::kPrivacyIdColumnName);
  ASSERT_THAT(privacy_id_a, IsOk());
  EXPECT_THAT(privacy_id_a->dtype(), Eq(DT_STRING));
  EXPECT_THAT(privacy_id_a->shape(), Eq(TensorShape({1})));
  const std::string expected_id_a =
      fcp::ComputeSHA256(fcp::ComputeSHA256(absl::StrCat(seed, "workload_a")))
          .substr(0, 16);
  EXPECT_THAT(privacy_id_a->AsSpan<absl::string_view>(),
              ElementsAre(expected_id_a));

  absl::StatusOr<std::unique_ptr<CheckpointParser>> parser_b =
      DecryptAndParseCheckpoint(payload_b->encrypted_payload(),
                                test_key.private_key);
  ASSERT_THAT(parser_b, IsOk());
  absl::StatusOr<Tensor> privacy_id_b =
      (*parser_b)->GetTensor(fcp::confidential_compute::kPrivacyIdColumnName);
  ASSERT_THAT(privacy_id_b, IsOk());
  EXPECT_NE(privacy_id_b->AsSpan<absl::string_view>()[0], expected_id_a);
#endif  // FCP_SUPPORT_CBOR
}

TEST_F(ConfidentialComputePayloadEncoderTest,
       StaticPrivacyIdCreatesAndPersistsSeedAcrossEncodes) {
  TestKey test_key = CreateTestKey();
  ConfidentialComputePayloadEncoder encoder = CreateEncoder(test_key.options);

  absl::StatusOr<EncodedPayload> first = encoder.Encode(
      MakeWorkloadSet(test_key.unverified_key, /*min_output_row_count=*/0,
                      PrivacyIdMode::kStatic, "workload_a"),
      Inputs());
  ASSERT_THAT(first, IsOk());
  absl::StatusOr<ClientState> state_after_first = client_state_store_->Read();
  ASSERT_THAT(state_after_first, IsOk());
  ASSERT_TRUE(state_after_first->privacy_id_seed.has_value());
  EXPECT_THAT(*state_after_first->privacy_id_seed, Not(IsEmpty()));

  absl::StatusOr<EncodedPayload> second = encoder.Encode(
      MakeWorkloadSet(test_key.unverified_key, /*min_output_row_count=*/0,
                      PrivacyIdMode::kStatic, "workload_a"),
      Inputs());
  ASSERT_THAT(second, IsOk());
  absl::StatusOr<ClientState> state_after_second = client_state_store_->Read();
  ASSERT_THAT(state_after_second, IsOk());
  EXPECT_EQ(state_after_second->privacy_id_seed,
            state_after_first->privacy_id_seed);
  EXPECT_THAT(logger_->codes(), IsEmpty());

#ifdef FCP_SUPPORT_CBOR
  absl::StatusOr<std::unique_ptr<CheckpointParser>> parser1 =
      DecryptAndParseCheckpoint(first->encrypted_payload(),
                                test_key.private_key);
  ASSERT_THAT(parser1, IsOk());
  absl::StatusOr<std::unique_ptr<CheckpointParser>> parser2 =
      DecryptAndParseCheckpoint(second->encrypted_payload(),
                                test_key.private_key);
  ASSERT_THAT(parser2, IsOk());
  absl::StatusOr<Tensor> id1 =
      (*parser1)->GetTensor(fcp::confidential_compute::kPrivacyIdColumnName);
  absl::StatusOr<Tensor> id2 =
      (*parser2)->GetTensor(fcp::confidential_compute::kPrivacyIdColumnName);
  ASSERT_THAT(id1, IsOk());
  ASSERT_THAT(id2, IsOk());
  EXPECT_EQ(id1->AsSpan<absl::string_view>()[0],
            id2->AsSpan<absl::string_view>()[0]);
#endif  // FCP_SUPPORT_CBOR
}

TEST_F(ConfidentialComputePayloadEncoderTest,
       StaticPrivacyIdPropagatesClientStateStoreFailure) {
  TestKey test_key = CreateTestKey();
  auto failing_store = std::make_shared<FailingClientStateStore>(
      absl::InternalError("store failed"));
  ConfidentialComputePayloadEncoder encoder =
      CreateEncoder(test_key.options, failing_store);
  EXPECT_THAT(
      encoder.Encode(MakeWorkloadSet(test_key.unverified_key,
                                     /*min_output_row_count=*/0,
                                     PrivacyIdMode::kStatic, "workload_a"),
                     Inputs()),
      StatusIs(absl::StatusCode::kInternal));
}

TEST_F(ConfidentialComputePayloadEncoderTest,
       SupportsQueryPrefixedColumnsAndEntryOnlyWorkloadSet) {
  TestKey test_key = CreateTestKey();
  ConfidentialComputePayloadEncoder encoder = CreateEncoder(test_key.options);

  WorkloadSet prefixed(
      "population", "workload_prefixed",
      {{"out", absl::StrCat("upload_query/",
                            fcp::confidential_compute::kPrivateLoggerEntryKey)},
       {"time", absl::StrCat("upload_query/",
                             fcp::confidential_compute::kEventTimeColumnName)}},
      /*min_output_row_count=*/0, test_key.unverified_key, UploadTokens{});
  absl::StatusOr<EncodedPayload> prefixed_payload =
      encoder.Encode(prefixed, Inputs());
  ASSERT_THAT(prefixed_payload, IsOk());
  ASSERT_THAT(
      DecodeAndCheckClientPayloadHeader(prefixed_payload->encrypted_payload()),
      IsOk());

  WorkloadSet entry_only(
      "population", "workload_entry_only",
      {{"out", std::string(fcp::confidential_compute::kPrivateLoggerEntryKey)}},
      /*min_output_row_count=*/0, test_key.unverified_key, UploadTokens{});
  absl::StatusOr<EncodedPayload> entry_only_payload =
      encoder.Encode(entry_only, Inputs());
  ASSERT_THAT(entry_only_payload, IsOk());
  ASSERT_THAT(DecodeAndCheckClientPayloadHeader(
                  entry_only_payload->encrypted_payload()),
              IsOk());

#ifdef FCP_SUPPORT_CBOR
  absl::StatusOr<std::unique_ptr<CheckpointParser>> prefixed_parser =
      DecryptAndParseCheckpoint(prefixed_payload->encrypted_payload(),
                                test_key.private_key);
  ASSERT_THAT(prefixed_parser, IsOk());
  absl::StatusOr<Tensor> prefixed_entries =
      (*prefixed_parser)->GetTensor("out");
  ASSERT_THAT(prefixed_entries, IsOk());
  EXPECT_THAT(prefixed_entries->AsSpan<absl::string_view>(),
              ElementsAre("first", "second"));
  absl::StatusOr<Tensor> prefixed_times = (*prefixed_parser)->GetTensor("time");
  ASSERT_THAT(prefixed_times, IsOk());
  EXPECT_THAT(
      prefixed_times->AsSpan<absl::string_view>(),
      ElementsAre("1970-01-01T00:00:01+00:00", "1970-01-01T00:00:02+00:00"));

  absl::StatusOr<std::unique_ptr<CheckpointParser>> entry_only_parser =
      DecryptAndParseCheckpoint(entry_only_payload->encrypted_payload(),
                                test_key.private_key);
  ASSERT_THAT(entry_only_parser, IsOk());
  absl::StatusOr<Tensor> only_entries = (*entry_only_parser)->GetTensor("out");
  ASSERT_THAT(only_entries, IsOk());
  EXPECT_THAT(only_entries->AsSpan<absl::string_view>(),
              ElementsAre("first", "second"));
  EXPECT_THAT((*entry_only_parser)->GetTensor("time"), Not(IsOk()));
#endif  // FCP_SUPPORT_CBOR
  EXPECT_THAT(logger_->codes(), IsEmpty());
}

TEST_F(ConfidentialComputePayloadEncoderTest,
       StaticPrivacyIdRejectsReservedOutputTensorName) {
  TestKey test_key = CreateTestKey();
  ConfidentialComputePayloadEncoder encoder = CreateEncoder(test_key.options);
  WorkloadSet workload_set(
      "population", "workload_set",
      {{"out", std::string(fcp::confidential_compute::kPrivateLoggerEntryKey)},
       {std::string(fcp::confidential_compute::kPrivacyIdColumnName),
        std::string(fcp::confidential_compute::kEventTimeColumnName)}},
      /*min_output_row_count=*/0, test_key.unverified_key, UploadTokens{},
      PrivacyIdMode::kStatic);
  EXPECT_THAT(encoder.Encode(workload_set, Inputs()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorUnsupportedWorkloadSet));
  EXPECT_THAT(record_logger_->records(), IsEmpty());
}

TEST_F(ConfidentialComputePayloadEncoderTest, WorksWithoutARecordLogger) {
  TestKey test_key = CreateTestKey();
  ConfidentialComputePayloadEncoder encoder(
      ConfidentialComputePayloadEncoder::Params{
          .endorsement_options = test_key.options,
          .client_state_store = client_state_store_,
          .diagnostic_logger = logger_,
      });
  EXPECT_THAT(
      encoder.Encode(MakeWorkloadSet(test_key.unverified_key), Inputs()),
      IsOk());
  EXPECT_THAT(logger_->codes(), IsEmpty());
}

TEST_F(ConfidentialComputePayloadEncoderTest,
       FailedVerificationIsAnAttestationErrorAndEncryptsNothing) {
  TestKey test_key = CreateTestKey();
  TestKey other_key = CreateTestKey();
  ConfidentialComputePayloadEncoder encoder = CreateEncoder(other_key.options);
  EXPECT_THAT(
      encoder.Encode(MakeWorkloadSet(test_key.unverified_key), Inputs()),
      Not(IsOk()));
  EXPECT_THAT(logger_->codes(), ElementsAre(DiagnosticCode::kErrorAttestation));
  EXPECT_THAT(record_logger_->records(), IsEmpty());
}

TEST_F(ConfidentialComputePayloadEncoderTest,
       MismatchedAccessPolicyIsAnAttestationError) {
  TestKey test_key = CreateTestKey();
  SignedEndorsements::PipelineConfiguration pipeline_configuration;
  pipeline_configuration.set_access_policy_sha256("another policy");
  test_key.options.clear_access_policy_verifying_keys();
  std::tie(test_key.unverified_key.signed_pipeline_configuration,
           *test_key.options.add_access_policy_verifying_keys()) =
      CreateSignedPayload(pipeline_configuration.SerializeAsString());
  ConfidentialComputePayloadEncoder encoder = CreateEncoder(test_key.options);
  EXPECT_THAT(
      encoder.Encode(MakeWorkloadSet(test_key.unverified_key), Inputs()),
      Not(IsOk()));
  EXPECT_THAT(logger_->codes(), ElementsAre(DiagnosticCode::kErrorAttestation));
  EXPECT_THAT(record_logger_->records(), IsEmpty());
}

TEST_F(ConfidentialComputePayloadEncoderTest,
       EmptyEndorsementOptionsAndEmptySignedPayloadsFailClosed) {
  TestKey test_key = CreateTestKey();
  ConfidentialComputePayloadEncoder empty_options_encoder =
      CreateEncoder(AccessPolicyEndorsementOptions{});
  EXPECT_THAT(empty_options_encoder.Encode(
                  MakeWorkloadSet(test_key.unverified_key), Inputs()),
              Not(IsOk()));
  EXPECT_THAT(logger_->codes(), ElementsAre(DiagnosticCode::kErrorAttestation));
  EXPECT_THAT(record_logger_->records(), IsEmpty());

  logger_ = std::make_shared<RecordingDiagnosticLogger>();
  ConfidentialComputePayloadEncoder valid_options_encoder =
      CreateEncoder(test_key.options);
  EXPECT_THAT(valid_options_encoder.Encode(
                  MakeWorkloadSet(UnverifiedEncryptionKey{}), Inputs()),
              Not(IsOk()));
  EXPECT_THAT(logger_->codes(), ElementsAre(DiagnosticCode::kErrorAttestation));
  EXPECT_THAT(record_logger_->records(), IsEmpty());
}

TEST_F(ConfidentialComputePayloadEncoderTest,
       EncryptionFailureWithInvalidVerifiedKeyLogsEncryptionError) {
  TestKey test_key;
  auto [public_key, private_key] =
      fcp::confidential_compute::GenerateHpkeKeyProtoPair(kKeyId);
  public_key.set_purpose(Key::DECRYPT);
  std::tie(test_key.unverified_key.signed_encryption_key,
           *test_key.options.add_kms_verifying_keys()) =
      CreateSignedPayload(public_key.SerializeAsString(),
                          EncryptionKeyHeaders());
  SignedEndorsements::PipelineConfiguration pipeline_configuration;
  pipeline_configuration.set_access_policy_sha256(
      std::string(kAccessPolicySha256));
  std::tie(test_key.unverified_key.signed_pipeline_configuration,
           *test_key.options.add_access_policy_verifying_keys()) =
      CreateSignedPayload(pipeline_configuration.SerializeAsString());

  ConfidentialComputePayloadEncoder encoder = CreateEncoder(test_key.options);
  EXPECT_THAT(
      encoder.Encode(MakeWorkloadSet(test_key.unverified_key), Inputs()),
      Not(IsOk()));
  EXPECT_THAT(logger_->codes(), ElementsAre(DiagnosticCode::kErrorEncryption));
}

TEST_F(ConfidentialComputePayloadEncoderTest,
       MissingDependencyFailsWithFailedPrecondition) {
  TestKey test_key = CreateTestKey();
  ConfidentialComputePayloadEncoder missing_options =
      CreateEncoder(std::nullopt);
  EXPECT_THAT(missing_options.Encode(MakeWorkloadSet(test_key.unverified_key),
                                     Inputs()),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorEncoderMissingDependency));

  logger_ = std::make_shared<RecordingDiagnosticLogger>();
  ConfidentialComputePayloadEncoder missing_store(
      ConfidentialComputePayloadEncoder::Params{
          .endorsement_options = test_key.options,
          .diagnostic_logger = logger_,
      });
  EXPECT_THAT(
      missing_store.Encode(MakeWorkloadSet(test_key.unverified_key), Inputs()),
      StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorEncoderMissingDependency));
  EXPECT_THAT(record_logger_->records(), IsEmpty());
}

TEST_F(ConfidentialComputePayloadEncoderTest,
       UnknownOrMissingColumnsFailBeforeVerifying) {
  TestKey test_key = CreateTestKey();
  struct Case {
    absl::btree_map<std::string, std::string> output_vector_names;
    DiagnosticCode code;
  };
  for (const Case& test_case : std::vector<Case>{
           {{{"out",
              std::string(fcp::confidential_compute::kPrivateLoggerEntryKey)},
             {"other", "unknown_column"}},
            DiagnosticCode::kErrorPlanUnknownColumn},
           {{}, DiagnosticCode::kErrorPlanMissingEntryColumn},
           {{{"time",
              std::string(fcp::confidential_compute::kEventTimeColumnName)}},
            DiagnosticCode::kErrorPlanMissingEntryColumn}}) {
    logger_ = std::make_shared<RecordingDiagnosticLogger>();
    ConfidentialComputePayloadEncoder encoder = CreateEncoder(test_key.options);
    WorkloadSet workload_set(
        "population", "workload_set", test_case.output_vector_names,
        /*min_output_row_count=*/0, test_key.unverified_key, UploadTokens{});
    EXPECT_THAT(encoder.Encode(workload_set, Inputs()),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(logger_->codes(), ElementsAre(test_case.code));
  }
  EXPECT_THAT(record_logger_->records(), IsEmpty());
}

TEST_F(ConfidentialComputePayloadEncoderTest,
       TooFewEntriesFailsBeforeVerifying) {
  TestKey test_key = CreateTestKey();
  ConfidentialComputePayloadEncoder encoder = CreateEncoder(test_key.options);
  EXPECT_THAT(encoder.Encode(MakeWorkloadSet(test_key.unverified_key,
                                             /*min_output_row_count=*/3),
                             Inputs()),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kInfoInsufficientEntries));
  EXPECT_THAT(record_logger_->records(), IsEmpty());
}

TEST_F(ConfidentialComputePayloadEncoderTest,
       EmptyInputsFailsBeforeVerifyingEvenWithZeroMinRowCount) {
  TestKey test_key = CreateTestKey();
  ConfidentialComputePayloadEncoder encoder = CreateEncoder(test_key.options);
  EXPECT_THAT(encoder.Encode(MakeWorkloadSet(test_key.unverified_key,
                                             /*min_output_row_count=*/0,
                                             PrivacyIdMode::kStatic),
                             /*inputs=*/{}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kInfoInsufficientEntries));
  EXPECT_THAT(record_logger_->records(), IsEmpty());
  absl::StatusOr<ClientState> state = client_state_store_->Read();
  ASSERT_THAT(state, IsOk());
  EXPECT_FALSE(state->privacy_id_seed.has_value());
}

TEST_F(ConfidentialComputePayloadEncoderTest,
       EmptyOutputTensorNameFailsBeforeVerifying) {
  TestKey test_key = CreateTestKey();
  ConfidentialComputePayloadEncoder encoder = CreateEncoder(test_key.options);
  WorkloadSet workload_set(
      "population", "workload_set",
      {{"", std::string(fcp::confidential_compute::kPrivateLoggerEntryKey)}},
      /*min_output_row_count=*/0, test_key.unverified_key, UploadTokens{});
  EXPECT_THAT(encoder.Encode(workload_set, Inputs()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorUnsupportedWorkloadSet));
  EXPECT_THAT(record_logger_->records(), IsEmpty());
}

TEST_F(ConfidentialComputePayloadEncoderTest,
       StaticPrivacyIdRejectsEmptyWorkloadSetNameBeforeVerifying) {
  TestKey test_key = CreateTestKey();
  ConfidentialComputePayloadEncoder encoder = CreateEncoder(test_key.options);
  EXPECT_THAT(
      encoder.Encode(MakeWorkloadSet(test_key.unverified_key,
                                     /*min_output_row_count=*/0,
                                     PrivacyIdMode::kStatic, /*name=*/""),
                     Inputs()),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger_->codes(),
              ElementsAre(DiagnosticCode::kErrorUnsupportedWorkloadSet));
  EXPECT_THAT(record_logger_->records(), IsEmpty());
}

}  // namespace
}  // namespace fcp::client::confidentialcompute
