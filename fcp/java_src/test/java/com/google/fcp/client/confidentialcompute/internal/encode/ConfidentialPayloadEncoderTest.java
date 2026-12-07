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

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static java.util.concurrent.TimeUnit.SECONDS;
import static org.junit.Assert.assertThrows;

import android.database.Cursor;
import android.database.CursorWrapper;
import android.database.MatrixCursor;
import androidx.test.ext.junit.runners.AndroidJUnit4;
import com.google.common.base.Ticker;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.io.BaseEncoding;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.fcp.client.TimeSource;
import com.google.fcp.client.confidentialcompute.ConfidentialComputeCrypto.VerificationResult;
import com.google.fcp.client.confidentialcompute.EncodedPayload;
import com.google.fcp.client.confidentialcompute.LegacyFcpCompat;
import com.google.fcp.client.confidentialcompute.LegacyFcpCompat.OutputVectorDataType;
import com.google.fcp.client.confidentialcompute.LegacyFcpCompat.OutputVectorSpec;
import com.google.fcp.client.confidentialcompute.PayloadEncodingException;
import com.google.fcp.client.confidentialcompute.PrivacyIdSpec;
import com.google.fcp.client.confidentialcompute.TimestampedInput;
import com.google.fcp.client.confidentialcompute.UploadTokens;
import com.google.fcp.client.confidentialcompute.WorkloadSet;
import com.google.fcp.client.confidentialcompute.WorkloadSetSelectorSpec;
import com.google.fcp.client.stabilitymonitor.DiagnosticEvent;
import com.google.fcp.client.stabilitymonitor.DiagnosticEvent.Kind;
import com.google.fcp.client.stabilitymonitor.RecordingStabilityMonitor;
import com.google.intelligence.fcp.client.ProdDiagCode;
import com.google.intelligence.fcp.confidentialcompute.AccessPolicyEndorsementOptions;
import com.google.intelligence.fcp.confidentialcompute.Key;
import com.google.protobuf.ByteString;
import com.google.protobuf.ExtensionRegistryLite;
import com.google.protos.fcp.confidentialcompute.BlobHeader;
import java.io.File;
import java.nio.file.Files;
import java.security.GeneralSecurityException;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executor;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;

/** Unit tests for {@link ConfidentialPayloadEncoderImpl}. */
@RunWith(AndroidJUnit4.class)
public final class ConfidentialPayloadEncoderTest {
  private static final Key PUBLIC_KEY =
      Key.newBuilder()
          .setAlgorithm(Key.Algorithm.HPKE_X25519_SHA256_AES128_GCM)
          .setKeyMaterial(ByteString.copyFromUtf8("public-key"))
          .build();
  private static final ByteString KEY_ID = ByteString.copyFromUtf8("key-id");
  private static final ByteString ACCESS_POLICY_SHA256 = ByteString.copyFromUtf8("policy-sha256");
  private static final ByteString VERIFICATION_RECORD = ByteString.copyFromUtf8("record");
  private static final ByteString SIGNED_ENDORSEMENTS = ByteString.copyFromUtf8("endorsements");
  private static final ByteString ENCRYPTION_CONFIG = ByteString.copyFromUtf8("encryption-config");
  private static final AccessPolicyEndorsementOptions ENDORSEMENT_OPTIONS =
      AccessPolicyEndorsementOptions.newBuilder()
          .addKmsVerifyingKeys(Key.newBuilder().setKeyId(ByteString.copyFromUtf8("kms-key")))
          .build();
  private static final ImmutableMap<String, OutputVectorSpec> OUTPUT_VECTOR_NAMES =
      ImmutableMap.of(
          "upload_query/entry",
          OutputVectorSpec.of("upload_query/entry", OutputVectorDataType.STRING),
          "upload_query/confidential_compute_event_time",
          OutputVectorSpec.of(
              "upload_query/confidential_compute_event_time", OutputVectorDataType.STRING));

  private static final Instant NOW = Instant.parse("2026-11-12T12:00:00Z");
  private final TimeSource timeSource = () -> NOW;
  private final FakeConfidentialComputeCrypto crypto = new FakeConfidentialComputeCrypto();
  private final List<ByteString> loggedRecords = new ArrayList<>();
  private final RecordingStabilityMonitor monitor = new RecordingStabilityMonitor();
  private final AtomicLong tickerNanos = new AtomicLong(1_000_000_000L);
  private final Ticker ticker =
      new Ticker() {
        @Override
        public long read() {
          return tickerNanos.getAndAdd(500_000_000L);
        }
      };
  @Rule public final TemporaryFolder temporaryFolder = new TemporaryFolder();

  private File seedFile;
  private SourceIdSeedStore seedStore;
  private ConfidentialPayloadEncoderImpl encoder;

  @Before
  public void setUp() {
    seedFile = new File(temporaryFolder.getRoot(), SourceIdSeedStore.FILE_NAME);
    seedStore = newSeedStore(seedFile);
    encoder =
        new ConfidentialPayloadEncoderImpl(
            crypto, loggedRecords::add, seedStore, monitor, ticker, timeSource, directExecutor());
    crypto.verificationResult =
        VerificationResult.create(PUBLIC_KEY, KEY_ID, ACCESS_POLICY_SHA256, VERIFICATION_RECORD);
  }

  @Test
  public void encode_encryptsCheckpointToVerifiedKey() throws Exception {
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(
            TimestampedInput.of(ByteString.copyFromUtf8("entry-data-1"), "2026-09-14T08:00:00Z"),
            TimestampedInput.of(ByteString.copyFromUtf8("entry-data-2"), "2026-09-14T14:30:00Z"));

    EncodedPayload payload = encoder.encode(workloadSet(), ENDORSEMENT_OPTIONS, entries).get();

    assertThat(crypto.verifiedOptions).isEqualTo(ENDORSEMENT_OPTIONS);
    assertThat(crypto.verifiedSignedEndorsements).isEqualTo(SIGNED_ENDORSEMENTS);
    assertThat(crypto.verifiedEncryptionConfig).isEqualTo(ENCRYPTION_CONFIG);
    assertThat(loggedRecords).containsExactly(VERIFICATION_RECORD);
    BlobHeader blobHeader =
        BlobHeader.parseFrom(crypto.associatedData, ExtensionRegistryLite.getEmptyRegistry());
    assertThat(blobHeader.getKeyId()).isEqualTo(KEY_ID);
    assertThat(blobHeader.getAccessPolicySha256()).isEqualTo(ACCESS_POLICY_SHA256);
    assertThat(blobHeader.getBlobId().size()).isEqualTo(16);
    assertThat(crypto.recipientPublicKey).isEqualTo(PUBLIC_KEY);
    assertThat(payload.encryptedEnvelope().isEmpty()).isFalse();
    assertThat(FakeConfidentialComputeCrypto.gunzip(crypto.plaintext))
        .isEqualTo(FederatedComputeCheckpointBuilder.buildCheckpoint(entries, OUTPUT_VECTOR_NAMES));
  }

  @Test
  public void encode_logsEncodeStartedThenCompleted() throws Exception {
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(TimestampedInput.of(ByteString.copyFromUtf8("data"), "2026-09-14T08:00Z"));
    WorkloadSet workloadSet = workloadSet();

    var unused = encoder.encode(workloadSet, ENDORSEMENT_OPTIONS, entries).get();

    assertThat(monitor.kinds())
        .containsExactly(Kind.ENCODE_STARTED, Kind.ENCODE_COMPLETED)
        .inOrder();
    for (DiagnosticEvent event : monitor.events()) {
      assertThat(event.logSourceName()).isEqualTo(workloadSet.logSourceName());
      assertThat(event.fetchId()).isEqualTo(workloadSet.fetchId());
      assertThat(event.workloadSetName()).isEqualTo(workloadSet.name());
    }
    assertThat(monitor.event(Kind.ENCODE_COMPLETED).duration()).isEqualTo(Duration.ofMillis(500));
    assertThat(monitor.event(Kind.ENCODE_COMPLETED).timestamp()).isEqualTo(NOW);
  }

  @Test
  public void encode_verificationFails_logsEncodeError() {
    crypto.throwOnVerify = true;
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(TimestampedInput.of(ByteString.copyFromUtf8("data"), "2026-09-14T08:00Z"));

    ListenableFuture<EncodedPayload> future =
        encoder.encode(workloadSet(), ENDORSEMENT_OPTIONS, entries);

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(monitor.kinds()).containsExactly(Kind.ENCODE_STARTED, Kind.ENCODE_ERROR).inOrder();
    assertThat(monitor.event(Kind.ENCODE_ERROR).error()).isSameInstanceAs(thrown.getCause());
  }

  @Test
  public void encode_noPlanOutputVectors_usesBareColumnNames() throws Exception {
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(TimestampedInput.of(ByteString.copyFromUtf8("data"), "2026-09-14T08:00Z"));

    var unused =
        encoder.encode(workloadSet(LegacyFcpCompat.of("")), ENDORSEMENT_OPTIONS, entries).get();

    assertThat(FakeConfidentialComputeCrypto.gunzip(crypto.plaintext))
        .isEqualTo(FederatedComputeCheckpointBuilder.buildCheckpoint(entries, ImmutableMap.of()));
  }

  @Test
  public void encode_planOutputVectorIsNotAColumn_failsWithPayloadEncodingException() {
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(TimestampedInput.of(ByteString.copyFromUtf8("data"), "2026-09-14T08:00Z"));
    WorkloadSet workloadSet =
        workloadSet(
            LegacyFcpCompat.of("", ImmutableMap.of("q/unknown", OutputVectorSpec.of("q/unknown"))));

    ListenableFuture<EncodedPayload> future =
        encoder.encode(workloadSet, ENDORSEMENT_OPTIONS, entries);

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(PayloadEncodingException.class);
  }

  @Test
  public void encode_verificationFails_failsWithPayloadEncodingExceptionWithoutEncrypting() {
    crypto.throwOnVerify = true;
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(TimestampedInput.of(ByteString.copyFromUtf8("data"), "2026-09-14T08:00Z"));

    ListenableFuture<EncodedPayload> future =
        encoder.encode(workloadSet(), ENDORSEMENT_OPTIONS, entries);

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(PayloadEncodingException.class);
    assertThat(thrown).hasCauseThat().hasCauseThat().isInstanceOf(GeneralSecurityException.class);
    assertThat(crypto.plaintext).isNull();
    assertThat(loggedRecords).isEmpty();
  }

  @Test
  public void encode_emptyVerificationRecord_isNotLogged() throws Exception {
    crypto.verificationResult =
        VerificationResult.create(PUBLIC_KEY, KEY_ID, ACCESS_POLICY_SHA256, ByteString.EMPTY);
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(TimestampedInput.of(ByteString.copyFromUtf8("data"), "2026-09-14T08:00Z"));

    var unused = encoder.encode(workloadSet(), ENDORSEMENT_OPTIONS, entries).get();

    assertThat(loggedRecords).isEmpty();
  }

  @Test
  public void encode_verificationRecordLoggerThrows_stillEncodes() throws Exception {
    ConfidentialPayloadEncoderImpl encoder =
        new ConfidentialPayloadEncoderImpl(
            crypto,
            record -> {
              throw new IllegalStateException("logger failure");
            },
            seedStore,
            monitor,
            ticker,
            timeSource,
            directExecutor());
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(TimestampedInput.of(ByteString.copyFromUtf8("data"), "2026-09-14T08:00Z"));

    var unused = encoder.encode(workloadSet(), ENDORSEMENT_OPTIONS, entries).get();

    assertThat(crypto.plaintext).isNotNull();
  }

  @Test
  public void encode_emptyInputs_failsWithPayloadEncodingException() {
    ListenableFuture<EncodedPayload> future =
        encoder.encode(workloadSet(), ENDORSEMENT_OPTIONS, ImmutableList.of());

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(PayloadEncodingException.class);
    assertThat(thrown).hasCauseThat().hasMessageThat().contains("No inputs to encode");
  }

  @Test
  public void encode_cryptoThrowsGeneralSecurityException_failsWithPayloadEncodingException() {
    crypto.throwOnEncrypt = true;
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(
            TimestampedInput.of(ByteString.copyFromUtf8("entry-data"), "2026-09-14T08:00:00Z"));

    ListenableFuture<EncodedPayload> future =
        encoder.encode(workloadSet(), ENDORSEMENT_OPTIONS, entries);

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(PayloadEncodingException.class);
    assertThat(thrown).hasCauseThat().hasCauseThat().isInstanceOf(GeneralSecurityException.class);
  }

  @Test
  public void encode_executorShutDown_returnsFailedFuture() {
    ExecutorService shutDownExecutor = Executors.newSingleThreadExecutor();
    shutDownExecutor.shutdown();
    ConfidentialPayloadEncoderImpl encoder =
        new ConfidentialPayloadEncoderImpl(
            crypto, loggedRecords::add, seedStore, monitor, ticker, timeSource, shutDownExecutor);
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(TimestampedInput.of(ByteString.copyFromUtf8("data"), "2026-09-14T08:00Z"));

    ListenableFuture<EncodedPayload> future =
        encoder.encode(workloadSet(), ENDORSEMENT_OPTIONS, entries);

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(RejectedExecutionException.class);
    assertThat(crypto.plaintext).isNull();
  }

  @Test
  public void encode_privacyIdNotRequired_doesNotReadSeedStore() throws Exception {
    File notADirectory = temporaryFolder.newFile("not_a_dir");
    SourceIdSeedStore unreadableStore =
        newSeedStore(new File(notADirectory, SourceIdSeedStore.FILE_NAME));
    ConfidentialPayloadEncoderImpl encoderWithBadStore =
        new ConfidentialPayloadEncoderImpl(
            crypto,
            loggedRecords::add,
            unreadableStore,
            monitor,
            ticker,
            timeSource,
            directExecutor());
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(
            TimestampedInput.of(ByteString.copyFromUtf8("data"), "2026-09-14T08:00:00Z"));

    var unused = encoderWithBadStore.encode(workloadSet(), ENDORSEMENT_OPTIONS, entries).get();

    assertThat(FakeConfidentialComputeCrypto.gunzip(crypto.plaintext))
        .isEqualTo(FederatedComputeCheckpointBuilder.buildCheckpoint(entries, OUTPUT_VECTOR_NAMES));
  }

  @Test
  public void encode_staticPrivacyId_embedsStaticPrivacyIdDerivedFromSeed() throws Exception {
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(
            TimestampedInput.of(ByteString.copyFromUtf8("entry-data-1"), "2026-09-14T08:00:00Z"),
            TimestampedInput.of(ByteString.copyFromUtf8("entry-data-2"), "2026-09-15T14:30:00Z"));
    WorkloadSet ws =
        workloadSet(
            "my_log_source/uploads",
            LegacyFcpCompat.of("app:/collection", OUTPUT_VECTOR_NAMES),
            PrivacyIdSpec.STATIC);

    var unused = encoder.encode(ws, ENDORSEMENT_OPTIONS, entries).get();

    ByteString persistedSeed = seedStore.getOrCreateSeed().get();
    ByteString expectedPrivacyId =
        ConfidentialPayloadEncoderImpl.derivePrivacyId(persistedSeed, "my_log_source/uploads");
    assertThat(expectedPrivacyId.size()).isEqualTo(16);
    assertThat(FakeConfidentialComputeCrypto.gunzip(crypto.plaintext))
        .isEqualTo(
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                entries, OUTPUT_VECTOR_NAMES, expectedPrivacyId));
  }

  @Test
  public void encode_staticPrivacyId_usesPersistedSeedAndIsStableAcrossCalls() throws Exception {
    File sharedFile = new File(temporaryFolder.getRoot(), "persisted_seed.pb");
    ByteString seed = ByteString.copyFromUtf8("test_seed_16byte");
    Files.write(
        sharedFile.toPath(), SourceIdSeedState.newBuilder().setSalt(seed).build().toByteArray());
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(
            TimestampedInput.of(ByteString.copyFromUtf8("data"), "2026-09-14T08:00:00Z"));
    WorkloadSet ws =
        workloadSet(
            "my_log_source/uploads",
            LegacyFcpCompat.of("app:/collection", OUTPUT_VECTOR_NAMES),
            PrivacyIdSpec.STATIC);

    ConfidentialPayloadEncoderImpl persistedEncoder =
        new ConfidentialPayloadEncoderImpl(
            crypto,
            loggedRecords::add,
            newSeedStore(sharedFile),
            monitor,
            ticker,
            timeSource,
            directExecutor());
    var unused1 = persistedEncoder.encode(ws, ENDORSEMENT_OPTIONS, entries).get();
    ByteString firstCheckpoint = FakeConfidentialComputeCrypto.gunzip(crypto.plaintext);

    var unused2 = persistedEncoder.encode(ws, ENDORSEMENT_OPTIONS, entries).get();
    ByteString secondCheckpoint = FakeConfidentialComputeCrypto.gunzip(crypto.plaintext);

    assertThat(secondCheckpoint).isEqualTo(firstCheckpoint);
    assertThat(firstCheckpoint)
        .isEqualTo(
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                entries,
                OUTPUT_VECTOR_NAMES,
                ConfidentialPayloadEncoderImpl.derivePrivacyId(seed, "my_log_source/uploads")));
  }

  @Test
  public void encode_staticPrivacyId_differsByWorkloadSetNameAndBySeed() throws Exception {
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(
            TimestampedInput.of(ByteString.copyFromUtf8("data"), "2026-09-14T08:00:00Z"));
    WorkloadSet wsA =
        workloadSet(
            "log_source_a/uploads",
            LegacyFcpCompat.of("app:/collection", OUTPUT_VECTOR_NAMES),
            PrivacyIdSpec.STATIC);
    WorkloadSet wsB =
        workloadSet(
            "log_source_b/uploads",
            LegacyFcpCompat.of("app:/collection", OUTPUT_VECTOR_NAMES),
            PrivacyIdSpec.STATIC);

    var unusedA = encoder.encode(wsA, ENDORSEMENT_OPTIONS, entries).get();
    ByteString checkpointA = FakeConfidentialComputeCrypto.gunzip(crypto.plaintext);
    var unusedB = encoder.encode(wsB, ENDORSEMENT_OPTIONS, entries).get();
    ByteString checkpointB = FakeConfidentialComputeCrypto.gunzip(crypto.plaintext);
    assertThat(checkpointA).isNotEqualTo(checkpointB);

    SourceIdSeedStore otherStore =
        newSeedStore(new File(temporaryFolder.getRoot(), "other_seed.pb"));
    ConfidentialPayloadEncoderImpl otherEncoder =
        new ConfidentialPayloadEncoderImpl(
            crypto, loggedRecords::add, otherStore, monitor, ticker, timeSource, directExecutor());
    var unusedOther = otherEncoder.encode(wsA, ENDORSEMENT_OPTIONS, entries).get();
    ByteString checkpointOtherDevice = FakeConfidentialComputeCrypto.gunzip(crypto.plaintext);
    assertThat(checkpointOtherDevice).isNotEqualTo(checkpointA);
  }

  @Test
  public void encode_staticPrivacyId_seedStoreFailure_failsWithPayloadEncodingException()
      throws Exception {
    File notADirectory = temporaryFolder.newFile("not_a_dir");
    SourceIdSeedStore unwritableStore =
        newSeedStore(new File(notADirectory, SourceIdSeedStore.FILE_NAME));
    ConfidentialPayloadEncoderImpl failingEncoder =
        new ConfidentialPayloadEncoderImpl(
            crypto,
            loggedRecords::add,
            unwritableStore,
            monitor,
            ticker,
            timeSource,
            directExecutor());
    WorkloadSet ws =
        workloadSet(
            "my_log_source/uploads",
            LegacyFcpCompat.of("app:/collection", OUTPUT_VECTOR_NAMES),
            PrivacyIdSpec.STATIC);
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(
            TimestampedInput.of(ByteString.copyFromUtf8("data"), "2026-09-14T08:00:00Z"));

    ListenableFuture<EncodedPayload> future =
        failingEncoder.encode(ws, ENDORSEMENT_OPTIONS, entries);

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(PayloadEncodingException.class);
    assertThat(thrown).hasCauseThat().hasMessageThat().contains("privacy ID seed");
    assertThat(crypto.plaintext).isNull();
    assertThat(monitor.kinds()).containsExactly(Kind.ENCODE_STARTED, Kind.ENCODE_ERROR).inOrder();
    assertThat(monitor.diagCodes()).isEmpty();
  }

  @Test
  public void encode_staticPrivacyId_corruptSeedFile_logsDiagCodeAndUsesNewSeed() throws Exception {
    Files.write(seedFile.toPath(), new byte[] {(byte) 0xff, (byte) 0xff, (byte) 0xff});
    WorkloadSet ws =
        workloadSet(
            "my_log_source/uploads",
            LegacyFcpCompat.of("app:/collection", OUTPUT_VECTOR_NAMES),
            PrivacyIdSpec.STATIC);
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(
            TimestampedInput.of(ByteString.copyFromUtf8("data"), "2026-09-14T08:00:00Z"));

    var unused1 = encoder.encode(ws, ENDORSEMENT_OPTIONS, entries).get();
    var unused2 = encoder.encode(ws, ENDORSEMENT_OPTIONS, entries).get();

    assertThat(seedStore.getOrCreateSeed().get().size()).isEqualTo(SourceIdSeedStore.SEED_BYTES);
    assertThat(monitor.diagCodes()).containsExactly(ProdDiagCode.PRIVACY_ID_SEED_CORRUPTED);
    assertThat(monitor.diagFetchIds()).containsExactly(ws.fetchId());
  }

  @Test
  public void encode_staticPrivacyId_corruptSeedFileUnwritable_logsDiagCodeAndFails()
      throws Exception {
    File readOnlyDir = temporaryFolder.newFolder("read_only_seed_dir");
    File corruptFile = new File(readOnlyDir, SourceIdSeedStore.FILE_NAME);
    Files.write(corruptFile.toPath(), new byte[] {(byte) 0xff, (byte) 0xff, (byte) 0xff});
    SourceIdSeedStore store = newSeedStore(corruptFile);
    ConfidentialPayloadEncoderImpl encoderWithReadOnlyStore =
        new ConfidentialPayloadEncoderImpl(
            crypto, loggedRecords::add, store, monitor, ticker, timeSource, directExecutor());
    WorkloadSet ws =
        workloadSet(
            "my_log_source/uploads",
            LegacyFcpCompat.of("app:/collection", OUTPUT_VECTOR_NAMES),
            PrivacyIdSpec.STATIC);
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(
            TimestampedInput.of(ByteString.copyFromUtf8("data"), "2026-09-14T08:00:00Z"));

    assertThat(readOnlyDir.setWritable(false)).isTrue();
    try {
      ListenableFuture<EncodedPayload> future =
          encoderWithReadOnlyStore.encode(ws, ENDORSEMENT_OPTIONS, entries);

      ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
      assertThat(thrown).hasCauseThat().isInstanceOf(PayloadEncodingException.class);
      assertThat(monitor.diagCodes()).containsExactly(ProdDiagCode.PRIVACY_ID_SEED_CORRUPTED);
      assertThat(monitor.diagFetchIds()).containsExactly(ws.fetchId());
      assertThat(store.consumeCorruptFileReplaced()).isFalse();
    } finally {
      readOnlyDir.setWritable(true);
    }
  }

  @Test
  public void encode_verificationFailsWithPrivacyId_doesNotCreateSeedFile() {
    crypto.throwOnVerify = true;
    WorkloadSet ws =
        workloadSet(
            "my_log_source/uploads",
            LegacyFcpCompat.of("app:/collection", OUTPUT_VECTOR_NAMES),
            PrivacyIdSpec.STATIC);
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(
            TimestampedInput.of(ByteString.copyFromUtf8("data"), "2026-09-14T08:00:00Z"));

    ListenableFuture<EncodedPayload> future = encoder.encode(ws, ENDORSEMENT_OPTIONS, entries);

    assertThrows(ExecutionException.class, future::get);
    assertThat(seedFile.exists()).isFalse();
  }

  @Test
  public void encodeRows_verifiesAndEncryptsCheckpointOfRowsToVerifiedKey() throws Exception {
    MatrixCursor rows = new MatrixCursor(new String[] {"entry", "confidential_compute_event_time"});
    rows.addRow(new Object[] {"entry-data-1", "2026-09-14T08:00:00.123+00:00"});
    rows.addRow(new Object[] {"entry-data-2", "2026-09-14T14:30:00Z"});
    ByteString expectedCheckpoint =
        FederatedComputeCheckpointBuilder.buildCheckpoint(rows, OUTPUT_VECTOR_NAMES, null);

    var unused = encoder.encode(workloadSet(), ENDORSEMENT_OPTIONS, rows).get();

    assertThat(crypto.verifiedOptions).isEqualTo(ENDORSEMENT_OPTIONS);
    assertThat(loggedRecords).containsExactly(VERIFICATION_RECORD);
    assertThat(crypto.recipientPublicKey).isEqualTo(PUBLIC_KEY);
    assertThat(FakeConfidentialComputeCrypto.gunzip(crypto.plaintext))
        .isEqualTo(expectedCheckpoint);
    assertThat(monitor.kinds())
        .containsExactly(Kind.ENCODE_STARTED, Kind.ENCODE_COMPLETED)
        .inOrder();
    assertThat(rows.isClosed()).isTrue();
  }

  @Test
  public void encodeRows_staticPrivacyId_embedsPrivacyIdDerivedFromSeed() throws Exception {
    MatrixCursor rows = new MatrixCursor(new String[] {"entry", "confidential_compute_event_time"});
    rows.addRow(new Object[] {"entry-data", "2026-09-14T08:00:00Z"});
    MatrixCursor expectedRows =
        new MatrixCursor(new String[] {"entry", "confidential_compute_event_time"});
    expectedRows.addRow(new Object[] {"entry-data", "2026-09-14T08:00:00Z"});
    WorkloadSet ws =
        workloadSet(
            "my_log_source/uploads",
            LegacyFcpCompat.of("app:/collection", OUTPUT_VECTOR_NAMES),
            PrivacyIdSpec.STATIC);

    var unused = encoder.encode(ws, ENDORSEMENT_OPTIONS, rows).get();

    ByteString expectedPrivacyId =
        ConfidentialPayloadEncoderImpl.derivePrivacyId(
            seedStore.getOrCreateSeed().get(), "my_log_source/uploads");
    assertThat(FakeConfidentialComputeCrypto.gunzip(crypto.plaintext))
        .isEqualTo(
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                expectedRows, OUTPUT_VECTOR_NAMES, expectedPrivacyId));
    assertThat(rows.isClosed()).isTrue();
  }

  @Test
  public void encodeRows_withoutPrivacyId_skipsSeedStoreAndAllowsMissingEventTime()
      throws Exception {
    MatrixCursor rows = new MatrixCursor(new String[] {"entry", "confidential_compute_privacy_id"});
    rows.addRow(new Object[] {"entry-data", "caller-id"});
    ByteString expectedCheckpoint =
        FederatedComputeCheckpointBuilder.buildCheckpoint(rows, ImmutableMap.of(), null);

    var unused =
        encoder.encode(workloadSet(LegacyFcpCompat.of("")), ENDORSEMENT_OPTIONS, rows).get();

    assertThat(FakeConfidentialComputeCrypto.gunzip(crypto.plaintext))
        .isEqualTo(expectedCheckpoint);
    assertThat(seedFile.exists()).isFalse();
    assertThat(rows.isClosed()).isTrue();
  }

  @Test
  public void encodeRows_noRows_failsBeforeVerificationAndSeedLoadAndClosesCursor() {
    MatrixCursor rows = new MatrixCursor(new String[] {"entry", "confidential_compute_event_time"});
    WorkloadSet ws =
        workloadSet(
            "my_log_source/uploads",
            LegacyFcpCompat.of("app:/collection", OUTPUT_VECTOR_NAMES),
            PrivacyIdSpec.STATIC);

    ListenableFuture<EncodedPayload> future = encoder.encode(ws, ENDORSEMENT_OPTIONS, rows);

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(PayloadEncodingException.class);
    assertThat(crypto.verifiedOptions).isNull();
    assertThat(seedFile.exists()).isFalse();
    assertThat(monitor.kinds()).containsExactly(Kind.ENCODE_STARTED, Kind.ENCODE_ERROR).inOrder();
    assertThat(rows.isClosed()).isTrue();
  }

  @Test
  public void encodeRows_verificationFails_closesCursor() {
    crypto.throwOnVerify = true;
    MatrixCursor rows = new MatrixCursor(new String[] {"entry", "confidential_compute_event_time"});
    rows.addRow(new Object[] {"entry-data", "2026-09-14T08:00:00Z"});

    ListenableFuture<EncodedPayload> future =
        encoder.encode(workloadSet(), ENDORSEMENT_OPTIONS, rows);

    assertThrows(ExecutionException.class, future::get);
    assertThat(rows.isClosed()).isTrue();
  }

  @Test
  public void encodeRows_executorShutDown_failsWithRejectedExecutionAndClosesCursor() {
    ExecutorService shutDownExecutor = Executors.newSingleThreadExecutor();
    shutDownExecutor.shutdown();
    ConfidentialPayloadEncoderImpl shutDownEncoder =
        new ConfidentialPayloadEncoderImpl(
            crypto, loggedRecords::add, seedStore, monitor, ticker, timeSource, shutDownExecutor);
    MatrixCursor rows = new MatrixCursor(new String[] {"entry"});
    rows.addRow(new Object[] {"entry-data"});

    ListenableFuture<EncodedPayload> future =
        shutDownEncoder.encode(workloadSet(LegacyFcpCompat.of("")), ENDORSEMENT_OPTIONS, rows);

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(RejectedExecutionException.class);
    assertThat(rows.isClosed()).isTrue();
  }

  @Test
  public void encodeRows_cancelledWhileReading_closesCursorAfterReadWithoutRacing()
      throws Exception {
    ExecutorService executor = Executors.newFixedThreadPool(2);
    try {
      AtomicBoolean cancelled = new AtomicBoolean();
      CountDownLatch closeTaskRunning = new CountDownLatch(1);
      Executor trackingExecutor =
          command ->
              executor.execute(() -> {
                if (cancelled.get()) {
                  closeTaskRunning.countDown();
                }
                command.run();
              });
      ConfidentialPayloadEncoderImpl asyncEncoder =
          new ConfidentialPayloadEncoderImpl(
              crypto, loggedRecords::add, seedStore, monitor, ticker, timeSource, trackingExecutor);
      MatrixCursor delegate = new MatrixCursor(new String[] {"entry"});
      delegate.addRow(new Object[] {"row-1"});
      delegate.addRow(new Object[] {"row-2"});
      CountDownLatch readingRow = new CountDownLatch(1);
      CountDownLatch allowFinish = new CountDownLatch(1);
      AtomicBoolean inRead = new AtomicBoolean();
      AtomicBoolean racedClose = new AtomicBoolean();
      AtomicInteger closeCount = new AtomicInteger();
      CursorWrapper rows =
          new CursorWrapper(delegate) {
            @Override
            public boolean moveToNext() {
              inRead.set(true);
              try {
                readingRow.countDown();
                try {
                  boolean unused = allowFinish.await(5, SECONDS);
                } catch (InterruptedException e) {
                  Thread.currentThread().interrupt();
                }
                return super.moveToNext();
              } finally {
                inRead.set(false);
              }
            }

            @Override
            public void close() {
              if (inRead.get()) {
                racedClose.set(true);
              }
              closeCount.incrementAndGet();
              super.close();
            }
          };

      ListenableFuture<EncodedPayload> future =
          asyncEncoder.encode(workloadSet(LegacyFcpCompat.of("")), ENDORSEMENT_OPTIONS, rows);

      assertThat(readingRow.await(5, SECONDS)).isTrue();
      cancelled.set(true);
      assertThat(future.cancel(/* mayInterruptIfRunning= */ true)).isTrue();
      // Confirm the cancel listener's close task starts on the second thread while the first is
      // still inside moveToNext(), and blocks instead of racing with the read.
      assertThat(closeTaskRunning.await(5, SECONDS)).isTrue();
      assertThat(rows.isClosed()).isFalse();
      allowFinish.countDown();
      executor.shutdown();
      assertThat(executor.awaitTermination(5, SECONDS)).isTrue();
      assertThat(rows.isClosed()).isTrue();
      assertThat(racedClose.get()).isFalse();
      assertThat(closeCount.get()).isEqualTo(1);
    } finally {
      executor.shutdownNow();
    }
  }

  @Test
  public void encodeRowsByQuery_multipleQueriesIncludingEmpty_encodesCheckpointAndClosesAll()
      throws Exception {
    MatrixCursor openPlaces = new MatrixCursor(new String[] {"fprint", "label"});
    openPlaces.addRow(new Object[] {101L, "cafe"});
    openPlaces.addRow(new Object[] {202L, "park"});
    MatrixCursor closedPlaces = new MatrixCursor(new String[] {"fprint"});
    MatrixCursor expectedOpen = new MatrixCursor(new String[] {"fprint", "label"});
    expectedOpen.addRow(new Object[] {101L, "cafe"});
    expectedOpen.addRow(new Object[] {202L, "park"});
    MatrixCursor expectedClosed = new MatrixCursor(new String[] {"fprint"});
    ImmutableMap<String, OutputVectorSpec> specs =
        ImmutableMap.of(
            "open_places/fprint",
            OutputVectorSpec.of("open_places/fprint", OutputVectorDataType.INT64),
            "open_places/label",
            OutputVectorSpec.of("open_places/label", OutputVectorDataType.STRING),
            "closed_places/fprint",
            OutputVectorSpec.of("closed_places/fprint", OutputVectorDataType.INT64));
    WorkloadSet ws =
        workloadSet(
            "geo/place_visit_stats",
            LegacyFcpCompat.of("app:/collection", specs),
            PrivacyIdSpec.NONE);
    Map<String, Cursor> mutableMap = new LinkedHashMap<>();
    mutableMap.put("open_places", openPlaces);
    mutableMap.put("closed_places", closedPlaces);

    ListenableFuture<EncodedPayload> future = encoder.encode(ws, ENDORSEMENT_OPTIONS, mutableMap);
    // Mutating the caller's map after encode() must not affect encoding or cursor closing.
    mutableMap.clear();
    var unused = future.get();

    assertThat(FakeConfidentialComputeCrypto.gunzip(crypto.plaintext))
        .isEqualTo(
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                ImmutableMap.of("open_places", expectedOpen, "closed_places", expectedClosed),
                specs,
                null));
    assertThat(openPlaces.isClosed()).isTrue();
    assertThat(closedPlaces.isClosed()).isTrue();
  }

  @Test
  public void encodeRowsByQuery_staticPrivacyId_embedsPrivacyIdAndClosesAll() throws Exception {
    MatrixCursor q1 = new MatrixCursor(new String[] {"entry", "confidential_compute_event_time"});
    q1.addRow(new Object[] {"entry-data", "2026-09-14T08:00:00Z"});
    MatrixCursor expectedQ1 =
        new MatrixCursor(new String[] {"entry", "confidential_compute_event_time"});
    expectedQ1.addRow(new Object[] {"entry-data", "2026-09-14T08:00:00Z"});
    WorkloadSet ws =
        workloadSet(
            "my_log_source/uploads",
            LegacyFcpCompat.of("app:/collection", OUTPUT_VECTOR_NAMES),
            PrivacyIdSpec.STATIC);

    var unused = encoder.encode(ws, ENDORSEMENT_OPTIONS, ImmutableMap.of("upload_query", q1)).get();

    ByteString expectedPrivacyId =
        ConfidentialPayloadEncoderImpl.derivePrivacyId(
            seedStore.getOrCreateSeed().get(), "my_log_source/uploads");
    assertThat(FakeConfidentialComputeCrypto.gunzip(crypto.plaintext))
        .isEqualTo(
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                ImmutableMap.of("upload_query", expectedQ1),
                OUTPUT_VECTOR_NAMES,
                expectedPrivacyId));
    assertThat(q1.isClosed()).isTrue();
  }

  @Test
  public void encodeRowsByQuery_allEmptyOrEmptyMap_failsBeforeVerificationAndClosesAll() {
    MatrixCursor q1 = new MatrixCursor(new String[] {"entry"});
    MatrixCursor q2 = new MatrixCursor(new String[] {"entry"});
    WorkloadSet ws =
        workloadSet(
            "my_log_source/uploads", LegacyFcpCompat.of("app:/collection"), PrivacyIdSpec.STATIC);

    ListenableFuture<EncodedPayload> allEmpty =
        encoder.encode(ws, ENDORSEMENT_OPTIONS, ImmutableMap.of("q1", q1, "q2", q2));
    ExecutionException thrown = assertThrows(ExecutionException.class, allEmpty::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(PayloadEncodingException.class);
    assertThat(crypto.verifiedOptions).isNull();
    assertThat(seedFile.exists()).isFalse();
    assertThat(q1.isClosed()).isTrue();
    assertThat(q2.isClosed()).isTrue();

    ListenableFuture<EncodedPayload> emptyMap =
        encoder.encode(ws, ENDORSEMENT_OPTIONS, ImmutableMap.of());
    ExecutionException emptyMapThrown = assertThrows(ExecutionException.class, emptyMap::get);
    assertThat(emptyMapThrown).hasCauseThat().isInstanceOf(PayloadEncodingException.class);
  }

  @Test
  public void encodeRowsByQuery_verificationFailsAndCloseThrows_stillClosesRemainingCursors() {
    crypto.throwOnVerify = true;
    MatrixCursor firstDelegate = new MatrixCursor(new String[] {"a"});
    firstDelegate.addRow(new Object[] {1L});
    CursorWrapper throwingCursor =
        new CursorWrapper(firstDelegate) {
          @Override
          public void close() {
            super.close();
            throw new IllegalStateException("close failed");
          }
        };
    MatrixCursor second = new MatrixCursor(new String[] {"b"});
    second.addRow(new Object[] {2L});

    ListenableFuture<EncodedPayload> future =
        encoder.encode(
            workloadSet(LegacyFcpCompat.of("")),
            ENDORSEMENT_OPTIONS,
            ImmutableMap.of("q1", throwingCursor, "q2", second));

    assertThrows(ExecutionException.class, future::get);
    assertThat(firstDelegate.isClosed()).isTrue();
    assertThat(second.isClosed()).isTrue();
  }

  @Test
  public void encodeRowsByQuery_executorShutDown_failsWithRejectedExecutionAndClosesAll() {
    ExecutorService shutDownExecutor = Executors.newSingleThreadExecutor();
    shutDownExecutor.shutdown();
    ConfidentialPayloadEncoderImpl shutDownEncoder =
        new ConfidentialPayloadEncoderImpl(
            crypto, loggedRecords::add, seedStore, monitor, ticker, timeSource, shutDownExecutor);
    MatrixCursor q1 = new MatrixCursor(new String[] {"a"});
    q1.addRow(new Object[] {1L});
    MatrixCursor q2 = new MatrixCursor(new String[] {"b"});
    q2.addRow(new Object[] {2L});

    ListenableFuture<EncodedPayload> future =
        shutDownEncoder.encode(
            workloadSet(LegacyFcpCompat.of("")),
            ENDORSEMENT_OPTIONS,
            ImmutableMap.of("q1", q1, "q2", q2));

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(RejectedExecutionException.class);
    assertThat(q1.isClosed()).isTrue();
    assertThat(q2.isClosed()).isTrue();
  }

  @Test
  public void encodeRowsByQuery_cancelledWhileReading_closesAllCursorsWithoutRacing()
      throws Exception {
    ExecutorService executor = Executors.newFixedThreadPool(2);
    try {
      AtomicBoolean cancelled = new AtomicBoolean();
      CountDownLatch closeTaskRunning = new CountDownLatch(1);
      Executor trackingExecutor =
          command ->
              executor.execute(() -> {
                if (cancelled.get()) {
                  closeTaskRunning.countDown();
                }
                command.run();
              });
      ConfidentialPayloadEncoderImpl asyncEncoder =
          new ConfidentialPayloadEncoderImpl(
              crypto, loggedRecords::add, seedStore, monitor, ticker, timeSource, trackingExecutor);
      MatrixCursor delegate1 = new MatrixCursor(new String[] {"a"});
      delegate1.addRow(new Object[] {"row-1"});
      delegate1.addRow(new Object[] {"row-2"});
      MatrixCursor q2 = new MatrixCursor(new String[] {"b"});
      q2.addRow(new Object[] {"row-3"});
      CountDownLatch readingRow = new CountDownLatch(1);
      CountDownLatch allowFinish = new CountDownLatch(1);
      AtomicBoolean inRead = new AtomicBoolean();
      AtomicBoolean racedClose = new AtomicBoolean();
      AtomicInteger closeCount = new AtomicInteger();
      CursorWrapper q1 =
          new CursorWrapper(delegate1) {
            @Override
            public boolean moveToNext() {
              inRead.set(true);
              try {
                readingRow.countDown();
                try {
                  boolean unused = allowFinish.await(5, SECONDS);
                } catch (InterruptedException e) {
                  Thread.currentThread().interrupt();
                }
                return super.moveToNext();
              } finally {
                inRead.set(false);
              }
            }

            @Override
            public void close() {
              if (inRead.get()) {
                racedClose.set(true);
              }
              closeCount.incrementAndGet();
              super.close();
            }
          };

      ListenableFuture<EncodedPayload> future =
          asyncEncoder.encode(
              workloadSet(LegacyFcpCompat.of("")),
              ENDORSEMENT_OPTIONS,
              ImmutableMap.of("q1", q1, "q2", q2));

      assertThat(readingRow.await(5, SECONDS)).isTrue();
      cancelled.set(true);
      assertThat(future.cancel(/* mayInterruptIfRunning= */ true)).isTrue();
      assertThat(closeTaskRunning.await(5, SECONDS)).isTrue();
      assertThat(q1.isClosed()).isFalse();
      assertThat(q2.isClosed()).isFalse();
      allowFinish.countDown();
      executor.shutdown();
      assertThat(executor.awaitTermination(5, SECONDS)).isTrue();
      assertThat(q1.isClosed()).isTrue();
      assertThat(q2.isClosed()).isTrue();
      assertThat(racedClose.get()).isFalse();
      assertThat(closeCount.get()).isEqualTo(1);
    } finally {
      executor.shutdownNow();
    }
  }

  @Test
  public void encodeRows_nullArguments_throwsNullPointerException() {
    MatrixCursor rows = new MatrixCursor(new String[] {"entry"});
    rows.addRow(new Object[] {"entry-data"});
    WorkloadSet ws = workloadSet(LegacyFcpCompat.of(""));

    assertThrows(NullPointerException.class, () -> encoder.encode(null, ENDORSEMENT_OPTIONS, rows));
    assertThrows(NullPointerException.class, () -> encoder.encode(ws, null, rows));
    assertThrows(
        NullPointerException.class, () -> encoder.encode(ws, ENDORSEMENT_OPTIONS, (Cursor) null));

    ImmutableMap<String, Cursor> rowsByQuery = ImmutableMap.of("q1", rows);
    assertThrows(
        NullPointerException.class, () -> encoder.encode(null, ENDORSEMENT_OPTIONS, rowsByQuery));
    assertThrows(NullPointerException.class, () -> encoder.encode(ws, null, rowsByQuery));
    assertThrows(
        NullPointerException.class,
        () -> encoder.encode(ws, ENDORSEMENT_OPTIONS, (Map<String, Cursor>) null));
  }

  @Test
  public void derivePrivacyId_matchesReferenceSha256Derivation() {
    // Expected values match SHA-256(SHA-256(seed || utf8(taskName)))[0..16), mirroring
    // fcp/client/fl_runner.cc and fcp/client/engine/privacy_id_utils.cc.
    ByteString seed = ByteString.copyFromUtf8("test_seed_16byte");

    ByteString pid1 = ConfidentialPayloadEncoderImpl.derivePrivacyId(seed, "my_log_source/uploads");
    ByteString pid2 =
        ConfidentialPayloadEncoderImpl.derivePrivacyId(seed, "other_log_source/uploads");

    assertThat(BaseEncoding.base16().lowerCase().encode(pid1.toByteArray()))
        .isEqualTo("b9cda78a0485a7c88a9614c532c320d8");
    assertThat(BaseEncoding.base16().lowerCase().encode(pid2.toByteArray()))
        .isEqualTo("00e48adbbf0b8c708f9cb0827e472086");
  }

  private static SourceIdSeedStore newSeedStore(File file) {
    return new SourceIdSeedStore(() -> file);
  }

  private static WorkloadSet workloadSet() {
    return workloadSet(LegacyFcpCompat.of("app:/collection", OUTPUT_VECTOR_NAMES));
  }

  private static WorkloadSet workloadSet(LegacyFcpCompat legacyFcpCompat) {
    return workloadSet("workloadSet/test", legacyFcpCompat, PrivacyIdSpec.NONE);
  }

  private static WorkloadSet workloadSet(
      String name, LegacyFcpCompat legacyFcpCompat, PrivacyIdSpec privacyIdSpec) {
    return WorkloadSet.builder()
        .setName(name)
        .setSelectorSpec(WorkloadSetSelectorSpec.of(ByteString.copyFromUtf8("criteria")))
        .setLegacyFcpCompat(legacyFcpCompat)
        .setSignedEndorsements(SIGNED_ENDORSEMENTS)
        .setEncryptionConfig(ENCRYPTION_CONFIG)
        .setUploadTokens(
            UploadTokens.builder()
                .setAggregationId("agg-123")
                .setClientToken("client-789")
                .setUploadUri("https://scotty.google.com/upload")
                .setResourceName("sessions/agg-123/blobs/test")
                .setSubmitUriPrefix("https://aggregator.google.com")
                .setSubmitExtraHeaders(ImmutableMap.of())
                .build())
        .setLogSourceName("log_source")
        .setFetchId(1)
        .setPrivacyIdSpec(privacyIdSpec)
        .build();
  }
}
