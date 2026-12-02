// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
package com.google.fcp.client.confidentialcompute.internal.encode;

import static com.google.common.util.concurrent.Futures.immediateFailedFuture;
import static com.google.common.util.concurrent.Futures.immediateFuture;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static java.nio.charset.StandardCharsets.UTF_8;

import androidx.annotation.Nullable;
import androidx.annotation.VisibleForTesting;
import com.google.common.base.Ticker;
import com.google.common.flogger.GoogleLogger;
import com.google.common.util.concurrent.FluentFuture;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.fcp.client.TimeSource;
import com.google.fcp.client.confidentialcompute.ConfidentialComputeCrypto;
import com.google.fcp.client.confidentialcompute.ConfidentialComputeCrypto.VerificationResult;
import com.google.fcp.client.confidentialcompute.ConfidentialPayloadEncoder;
import com.google.fcp.client.confidentialcompute.EncodedPayload;
import com.google.fcp.client.confidentialcompute.PayloadEncodingException;
import com.google.fcp.client.confidentialcompute.TimestampedInput;
import com.google.fcp.client.confidentialcompute.WorkloadSet;
import com.google.fcp.client.stabilitymonitor.DiagnosticEvent;
import com.google.fcp.client.stabilitymonitor.DiagnosticEvent.Kind;
import com.google.fcp.client.stabilitymonitor.StabilityMonitor;
import com.google.intelligence.fcp.client.ProdDiagCode;
import com.google.intelligence.fcp.confidentialcompute.AccessPolicyEndorsementOptions;
import com.google.protobuf.ByteString;
import com.google.protos.fcp.confidentialcompute.BlobHeader;
import java.io.IOException;
import java.security.GeneralSecurityException;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.security.SecureRandom;
import java.time.Duration;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.Executor;
import java.util.concurrent.RejectedExecutionException;
import java.util.function.Consumer;

/**
 * {@link ConfidentialPayloadEncoder} implementation that verifies the workload set's encryption
 * config, serializes inputs into an FCv1 checkpoint, builds the {@link BlobHeader} associated data,
 * and seals the payload into a CAv1 envelope. The work runs on the executor given at construction.
 *
 * <p>Verification matches {@code HttpFederatedProtocol::UploadResult}, which calls {@code
 * ValidateConfidentialEncryptionConfig} before encrypting, and encryption matches {@code
 * HttpFederatedProtocol::EncryptPayloadForConfidentialAggregation}, both in {@code
 * fcp/client/http/http_federated_protocol.cc}.
 */
public final class ConfidentialPayloadEncoderImpl implements ConfidentialPayloadEncoder {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  /**
   * 128-bit random blob ID, matching {@code fcp::RandomToken} in {@code fcp/base/random_token.h}.
   */
  private static final int BLOB_ID_BYTES = 16;

  /** Length of the derived privacy ID, matching {@code kPrivacyIdLength} in privacy_id_utils.cc. */
  @VisibleForTesting static final int PRIVACY_ID_BYTES = 16;

  private static final SecureRandom SECURE_RANDOM = new SecureRandom();

  private final ConfidentialComputeCrypto crypto;
  private final ConfidentialComputeEncryptor encryptor;
  private final Consumer<ByteString> verificationRecordLogger;
  private final SourceIdSeedStore seedStore;
  private final StabilityMonitor stabilityMonitor;
  private final Ticker ticker;
  private final TimeSource timeSource;
  private final Executor executor;

  /**
   * Creates an encoder that verifies and encrypts with {@code crypto}, passes each serialized
   * {@code AttestationVerificationRecord} to {@code verificationRecordLogger}, derives static
   * privacy IDs using {@code seedStore}, and runs on {@code executor}.
   */
  public ConfidentialPayloadEncoderImpl(
      ConfidentialComputeCrypto crypto,
      Consumer<ByteString> verificationRecordLogger,
      SourceIdSeedStore seedStore,
      StabilityMonitor stabilityMonitor,
      Ticker ticker,
      TimeSource timeSource,
      Executor executor) {
    this.crypto = crypto;
    this.encryptor = new ConfidentialComputeEncryptor(crypto);
    this.verificationRecordLogger = verificationRecordLogger;
    this.seedStore = Objects.requireNonNull(seedStore);
    this.stabilityMonitor = Objects.requireNonNull(stabilityMonitor);
    this.ticker = Objects.requireNonNull(ticker);
    this.timeSource = Objects.requireNonNull(timeSource);
    this.executor = Objects.requireNonNull(executor);
  }

  @Override
  public ListenableFuture<EncodedPayload> encode(
      WorkloadSet workloadSet,
      AccessPolicyEndorsementOptions endorsementOptions,
      List<? extends TimestampedInput> inputs) {
    Objects.requireNonNull(workloadSet);
    Objects.requireNonNull(endorsementOptions);
    Objects.requireNonNull(inputs);
    // Futures.submitAsync throws if the executor is shut down; report that like any other failure.
    try {
      return Futures.submitAsync(
          () -> startEncode(workloadSet, endorsementOptions, inputs), executor);
    } catch (RejectedExecutionException e) {
      return immediateFailedFuture(e);
    }
  }

  /**
   * Runs on the executor, so the encode events time the encode itself and not the wait for the
   * executor.
   */
  private ListenableFuture<EncodedPayload> startEncode(
      WorkloadSet workloadSet,
      AccessPolicyEndorsementOptions endorsementOptions,
      List<? extends TimestampedInput> inputs) {
    logDiagnosticEvent(DiagnosticEvent.builder(Kind.ENCODE_STARTED), workloadSet);
    long startNanos = ticker.read();
    VerificationResult verification;
    try {
      if (inputs.isEmpty()) {
        throw new PayloadEncodingException("No inputs to encode");
      }
      verification = verifyEncryptionConfig(workloadSet, endorsementOptions);
      logVerificationRecord(verification.serializedVerificationRecord());
    } catch (PayloadEncodingException | RuntimeException e) {
      logDiagnosticEvent(
          DiagnosticEvent.builder(Kind.ENCODE_ERROR).setDuration(since(startNanos)).setError(e),
          workloadSet);
      return immediateFailedFuture(e);
    }

    return FluentFuture.from(resolvePrivacyId(workloadSet))
        .transformAsync(
            privacyId ->
                immediateFuture(
                    sealPayload(workloadSet, verification, inputs, privacyId.orElse(null))),
            executor)
        .transform(
            payload -> {
              logDiagnosticEvent(
                  DiagnosticEvent.builder(Kind.ENCODE_COMPLETED).setDuration(since(startNanos)),
                  workloadSet);
              return payload;
            },
            directExecutor())
        .catchingAsync(
            Exception.class,
            e -> {
              logDiagnosticEvent(
                  DiagnosticEvent.builder(Kind.ENCODE_ERROR)
                      .setDuration(since(startNanos))
                      .setError(e),
                  workloadSet);
              return immediateFailedFuture(e);
            },
            directExecutor());
  }

  private Duration since(long startNanos) {
    return Duration.ofNanos(ticker.read() - startNanos);
  }

  private void logDiagnosticEvent(DiagnosticEvent.Builder event, WorkloadSet workloadSet) {
    stabilityMonitor.logDiagnosticEvent(
        event
            .setTimestamp(timeSource.now())
            .setLogSourceName(workloadSet.logSourceName())
            .setFetchId(workloadSet.fetchId())
            .setWorkloadSetName(workloadSet.name())
            .build());
  }

  private VerificationResult verifyEncryptionConfig(
      WorkloadSet workloadSet, AccessPolicyEndorsementOptions endorsementOptions)
      throws PayloadEncodingException {
    try {
      return crypto.verify(
          endorsementOptions, workloadSet.signedEndorsements(), workloadSet.encryptionConfig());
    } catch (GeneralSecurityException | IllegalArgumentException e) {
      throw new PayloadEncodingException("Attestation verification failed", e);
    }
  }

  private ListenableFuture<Optional<ByteString>> resolvePrivacyId(WorkloadSet workloadSet) {
    return switch (workloadSet.privacyIdSpec().kind()) {
      case NONE -> immediateFuture(Optional.empty());
      case STATIC ->
          FluentFuture.from(seedStore.getOrCreateSeed())
              .transform(
                  seed -> {
                    logIfCorruptSeedReplaced(workloadSet);
                    return Optional.of(derivePrivacyId(seed, workloadSet.name()));
                  },
                  directExecutor())
              .catchingAsync(
                  Exception.class,
                  e -> {
                    logIfCorruptSeedReplaced(workloadSet);
                    return immediateFailedFuture(
                        new PayloadEncodingException("Failed to load privacy ID seed", e));
                  },
                  directExecutor());
    };
  }

  private void logIfCorruptSeedReplaced(WorkloadSet workloadSet) {
    if (seedStore.consumeCorruptFileReplaced()) {
      stabilityMonitor.logDiagCode(
          ProdDiagCode.PRIVACY_ID_SEED_CORRUPTED_VALUE, workloadSet.fetchId());
    }
  }

  private EncodedPayload sealPayload(
      WorkloadSet workloadSet,
      VerificationResult verification,
      List<? extends TimestampedInput> inputs,
      @Nullable ByteString privacyId)
      throws PayloadEncodingException {
    // Build the BlobHeader bound as AEAD/HPKE associated data and carried alongside the upload
    // (see HttpFederatedProtocol::UploadResult in fcp/client/http/http_federated_protocol.cc).
    byte[] blobId = new byte[BLOB_ID_BYTES];
    SECURE_RANDOM.nextBytes(blobId);
    BlobHeader blobHeader =
        BlobHeader.newBuilder()
            .setBlobId(ByteString.copyFrom(blobId))
            .setKeyId(verification.keyId())
            .setAccessPolicySha256(verification.accessPolicySha256())
            .build();

    ByteString serializedBlobHeader = blobHeader.toByteString();

    ByteString checkpointBytes;
    try {
      checkpointBytes =
          FederatedComputeCheckpointBuilder.buildCheckpoint(
              inputs, workloadSet.legacyFcpCompat().outputVectorNames(), privacyId);
    } catch (IOException e) {
      throw new PayloadEncodingException("Failed to serialize FCCheckpoint", e);
    }

    ByteString encryptedEnvelope;
    try {
      encryptedEnvelope =
          encryptor.encrypt(checkpointBytes, verification.publicKey(), serializedBlobHeader);
    } catch (GeneralSecurityException | IOException e) {
      throw new PayloadEncodingException("Failed to seal payload into CAv1 envelope", e);
    }

    return EncodedPayload.create(encryptedEnvelope);
  }

  /**
   * Derives a static (non-rotating) 16-byte privacy ID from {@code seed} and {@code
   * workloadSetName} using two rounds of SHA-256 (the first producing {@code source_id}, the second
   * producing the {@code privacy_id}), matching {@code fl_runner.cc} ({@code source_id =
   * SHA-256(seed || task_name)}) and {@code GetPrivacyId} in {@code
   * fcp/client/engine/privacy_id_utils.cc} ({@code SHA-256(source_id)[0..16)}). Never log the seed
   * or the returned ID.
   */
  @VisibleForTesting
  static ByteString derivePrivacyId(ByteString seed, String workloadSetName) {
    try {
      MessageDigest sha256 = MessageDigest.getInstance("SHA-256");
      sha256.update(seed.toByteArray());
      sha256.update(workloadSetName.getBytes(UTF_8));
      byte[] sourceId = sha256.digest();
      byte[] privacyIdHash = sha256.digest(sourceId);
      return ByteString.copyFrom(privacyIdHash, 0, PRIVACY_ID_BYTES);
    } catch (NoSuchAlgorithmException e) {
      throw new AssertionError("SHA-256 is required by the Java specification", e);
    }
  }

  private void logVerificationRecord(ByteString serializedRecord) {
    if (serializedRecord.isEmpty()) {
      return;
    }
    try {
      verificationRecordLogger.accept(serializedRecord);
    } catch (RuntimeException e) {
      logger.atWarning().withCause(e).log("Failed to log attestation verification record");
    }
  }
}
