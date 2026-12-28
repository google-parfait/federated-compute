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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "fcp/aggregation/checkpoint/checkpoint_builder.h"
#include "fcp/aggregation/checkpoint/federated_compute_checkpoint_builder.h"
#include "fcp/aggregation/core/tensor.h"
#include "fcp/base/compression.h"
#include "fcp/base/digest.h"
#include "fcp/base/random_token.h"
#include "fcp/client/attestation/attestation_transparency_verifier.h"
#include "fcp/client/attestation/attestation_verifier.h"
#include "fcp/client/confidentialcompute/common/verification_record_logger.h"
#include "fcp/client/confidentialcompute/encode/encoded_payload.h"
#include "fcp/client/confidentialcompute/encode/payload_encoder.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"
#include "fcp/client/confidentialcompute/storage/privacy_id_seed.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/confidentialcompute/client_payload.h"
#include "fcp/confidentialcompute/constants.h"
#include "fcp/confidentialcompute/crypto.h"
#include "fcp/protos/confidentialcompute/access_policy_endorsement_options.pb.h"
#include "fcp/protos/confidentialcompute/blob_header.pb.h"
#include "fcp/protos/confidentialcompute/key.pb.h"
#include "fcp/protos/confidentialcompute/verification_record.pb.h"

namespace fcp::client::confidentialcompute {
namespace {

using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::DiagnosticLogger;
using ::fcp::client::diagnostics::NoOpDiagnosticLogger;

constexpr size_t kPrivacyIdBytes = 16;

struct AttestedKey {
  fcp::confidentialcompute::Key public_key;
  std::string key_id;
  std::string access_policy_sha256;
};

absl::StatusOr<AttestedKey> VerifyAttestation(
    const fcp::confidentialcompute::AccessPolicyEndorsementOptions&
        endorsement_options,
    const UnverifiedEncryptionKey& key,
    std::shared_ptr<VerificationRecordLogger> record_logger,
    DiagnosticLogger& logger) {
  attestation::AttestationTransparencyVerifier verifier(
      endorsement_options,
      [record_logger = std::move(record_logger)](
          const ::fcp::confidentialcompute::AttestationVerificationRecord&
              record) {
        if (record_logger != nullptr) {
          record_logger->Log(record.SerializeAsString());
        }
      });
  absl::StatusOr<attestation::AttestationVerifier::VerificationResult>
      verified = verifier.Verify(key.signed_pipeline_configuration,
                                 key.signed_encryption_key);
  if (!verified.ok()) {
    logger.LogCode(DiagnosticCode::kErrorAttestation);
    return verified.status();
  }
  attestation::AttestationVerifier::VerificationResult& verification_result =
      *verified;

  auto* public_key = std::get_if<fcp::confidentialcompute::Key>(
      &verification_result.public_key);
  if (public_key == nullptr) {
    logger.LogCode(DiagnosticCode::kErrorAttestation);
    return absl::InternalError(
        "Attestation verifier did not return a Key proto");
  }
  return AttestedKey{
      .public_key = std::move(*public_key),
      .key_id = std::move(verification_result.key_id),
      .access_policy_sha256 =
          std::move(verification_result.access_policy_sha256),
  };
}

bool IsColumn(absl::string_view vector_name, absl::string_view column_name) {
  return vector_name == column_name ||
         absl::EndsWith(vector_name, absl::StrCat("/", column_name));
}

absl::Status CheckColumns(const WorkloadSet& workload_set,
                          DiagnosticLogger& logger) {
  if (workload_set.privacy_id_mode() == PrivacyIdMode::kStatic &&
      workload_set.name().empty()) {
    logger.LogCode(DiagnosticCode::kErrorUnsupportedWorkloadSet);
    return absl::InvalidArgumentError(
        "Static privacy ID requires a non-empty workload set name");
  }
  bool has_entry_column = false;
  for (const auto& [output_name, vector_name] :
       workload_set.output_vector_names()) {
    if (output_name.empty()) {
      logger.LogCode(DiagnosticCode::kErrorUnsupportedWorkloadSet);
      return absl::InvalidArgumentError(
          "Output vector tensor name must not be empty");
    }
    if (workload_set.privacy_id_mode() == PrivacyIdMode::kStatic &&
        output_name == fcp::confidential_compute::kPrivacyIdColumnName) {
      logger.LogCode(DiagnosticCode::kErrorUnsupportedWorkloadSet);
      return absl::InvalidArgumentError(
          "Output tensor name conflicts with reserved privacy ID tensor name");
    }
    if (IsColumn(vector_name,
                 fcp::confidential_compute::kPrivateLoggerEntryKey)) {
      has_entry_column = true;
    } else if (!IsColumn(vector_name,
                         fcp::confidential_compute::kEventTimeColumnName)) {
      logger.LogCode(DiagnosticCode::kErrorPlanUnknownColumn);
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported output vector name: ", vector_name));
    }
  }
  if (!has_entry_column) {
    logger.LogCode(DiagnosticCode::kErrorPlanMissingEntryColumn);
    return absl::InvalidArgumentError(
        "The workload set has no output vectors or no entry column");
  }
  return absl::OkStatus();
}

// Matches fl_runner.cc (source_id = SHA-256(seed || task_name)) and
// privacy_id_utils.cc (privacy_id = SHA-256(source_id)[0..16)).
std::string DeriveStaticPrivacyId(absl::string_view seed,
                                  absl::string_view workload_set_name) {
  const std::string source_id =
      fcp::ComputeSHA256(absl::StrCat(seed, workload_set_name));
  return fcp::ComputeSHA256(source_id).substr(0, kPrivacyIdBytes);
}

absl::StatusOr<std::string> BuildCheckpoint(
    const WorkloadSet& workload_set, absl::Span<const TimestampedInput> inputs,
    const std::optional<std::string>& privacy_id) {
  fcp::aggregation::FederatedComputeCheckpointBuilderFactory factory;
  std::unique_ptr<fcp::aggregation::CheckpointBuilder> checkpoint_builder =
      factory.Create();
  for (const auto& [output_name, vector_name] :
       workload_set.output_vector_names()) {
    if (IsColumn(vector_name,
                 fcp::confidential_compute::kPrivateLoggerEntryKey)) {
      std::vector<std::string> values;
      values.reserve(inputs.size());
      for (const TimestampedInput& entry : inputs) {
        values.push_back(entry.value);
      }
      ABSL_RETURN_IF_ERROR(checkpoint_builder->Add(
          output_name, fcp::aggregation::Tensor(std::move(values))));
    } else if (IsColumn(vector_name,
                        fcp::confidential_compute::kEventTimeColumnName)) {
      std::vector<std::string> values;
      values.reserve(inputs.size());
      for (const TimestampedInput& entry : inputs) {
        values.push_back(absl::FormatTime(absl::RFC3339_full, entry.timestamp,
                                          absl::UTCTimeZone()));
      }
      ABSL_RETURN_IF_ERROR(checkpoint_builder->Add(
          output_name, fcp::aggregation::Tensor(std::move(values))));
    }
  }
  if (privacy_id.has_value()) {
    ABSL_RETURN_IF_ERROR(checkpoint_builder->Add(
        fcp::confidential_compute::kPrivacyIdColumnName,
        fcp::aggregation::Tensor(std::vector<std::string>{*privacy_id})));
  }
  ABSL_ASSIGN_OR_RETURN(absl::Cord checkpoint, checkpoint_builder->Build());
  return std::string(checkpoint);
}

absl::StatusOr<std::string> EncryptCheckpoint(absl::string_view checkpoint,
                                              const AttestedKey& attested_key,
                                              DiagnosticLogger& logger) {
  absl::StatusOr<std::string> compressed_checkpoint =
      fcp::CompressWithGzip(checkpoint);
  if (!compressed_checkpoint.ok()) {
    logger.LogCode(DiagnosticCode::kErrorCompression);
    return compressed_checkpoint.status();
  }

  fcp::confidentialcompute::BlobHeader blob_header;
  blob_header.set_blob_id(fcp::RandomToken::Generate().ToString());
  blob_header.set_access_policy_sha256(attested_key.access_policy_sha256);
  blob_header.set_key_id(attested_key.key_id);
  std::string serialized_blob_header = blob_header.SerializeAsString();

  fcp::confidential_compute::MessageEncryptor encryptor;
  absl::StatusOr<fcp::confidential_compute::EncryptMessageResult> encrypted =
      encryptor.Encrypt(*compressed_checkpoint, attested_key.public_key,
                        serialized_blob_header);
  if (!encrypted.ok()) {
    logger.LogCode(DiagnosticCode::kErrorEncryption);
    return encrypted.status();
  }
  fcp::confidential_compute::EncryptMessageResult& encrypt_result = *encrypted;

  return fcp::confidential_compute::EncodeClientPayload(
      fcp::confidential_compute::ClientPayloadHeader{
          .encrypted_symmetric_key =
              std::move(encrypt_result.encrypted_symmetric_key),
          .encapsulated_public_key = std::move(encrypt_result.encapped_key),
          .serialized_blob_header = std::move(serialized_blob_header),
          .is_gzip_compressed = true,
      },
      encrypt_result.ciphertext);
}

}  // namespace

ConfidentialComputePayloadEncoder::ConfidentialComputePayloadEncoder(
    Params params)
    : params_(std::move(params)) {
  if (params_.diagnostic_logger == nullptr) {
    params_.diagnostic_logger = std::make_shared<NoOpDiagnosticLogger>();
  }
}

absl::StatusOr<EncodedPayload> ConfidentialComputePayloadEncoder::Encode(
    const WorkloadSet& workload_set,
    absl::Span<const TimestampedInput> inputs) {
  DiagnosticLogger& logger = *params_.diagnostic_logger;
  if (!params_.endorsement_options.has_value() ||
      params_.client_state_store == nullptr) {
    logger.LogCode(DiagnosticCode::kErrorEncoderMissingDependency);
    return absl::FailedPreconditionError(
        "ConfidentialComputePayloadEncoder requires endorsement_options and "
        "client_state_store");
  }
  ABSL_RETURN_IF_ERROR(CheckColumns(workload_set, logger));
  if (inputs.empty() || static_cast<int64_t>(inputs.size()) <
                            workload_set.min_output_row_count()) {
    logger.LogCode(DiagnosticCode::kInfoInsufficientEntries);
    return absl::FailedPreconditionError(
        "Insufficient inputs to satisfy min_output_row_count");
  }
  // Verify the access policy endorsement and encryption key attestation (the
  // single place attestation runs in the pipeline); the client must not encode
  // or encrypt user data if verification fails.
  ABSL_ASSIGN_OR_RETURN(
      AttestedKey attested_key,
      VerifyAttestation(*params_.endorsement_options,
                        workload_set.unverified_encryption_key(),
                        params_.verification_record_logger, logger));

  std::optional<std::string> privacy_id;
  if (workload_set.privacy_id_mode() == PrivacyIdMode::kStatic) {
    ABSL_ASSIGN_OR_RETURN(std::string seed,
                          internal::GetOrCreatePrivacyIdSeed(
                              *params_.client_state_store, logger));
    privacy_id = DeriveStaticPrivacyId(seed, workload_set.name());
  }

  absl::StatusOr<std::string> checkpoint =
      BuildCheckpoint(workload_set, inputs, privacy_id);
  if (!checkpoint.ok()) {
    logger.LogCode(DiagnosticCode::kErrorCheckpointSerialization);
    return checkpoint.status();
  }
  ABSL_ASSIGN_OR_RETURN(std::string payload,
                        EncryptCheckpoint(*checkpoint, attested_key, logger));
  return EncodedPayload(workload_set, std::move(payload));
}

}  // namespace fcp::client::confidentialcompute
