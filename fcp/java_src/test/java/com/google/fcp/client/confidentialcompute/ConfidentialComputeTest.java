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
package com.google.fcp.client.confidentialcompute;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.util.concurrent.Futures.immediateCancelledFuture;
import static com.google.common.util.concurrent.Futures.immediateFailedFuture;
import static com.google.common.util.concurrent.Futures.immediateFuture;
import static com.google.common.util.concurrent.Futures.immediateVoidFuture;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static java.util.concurrent.TimeUnit.MILLISECONDS;
import static java.util.concurrent.TimeUnit.SECONDS;
import static org.junit.Assert.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyBoolean;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import android.content.Context;
import android.content.ContextWrapper;
import android.database.Cursor;
import android.database.MatrixCursor;
import android.net.http.HttpEngine;
import android.net.http.UploadDataProvider;
import android.net.http.UrlRequest;
import androidx.test.core.app.ApplicationProvider;
import androidx.test.ext.junit.runners.AndroidJUnit4;
import com.google.common.base.Ticker;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.util.concurrent.AsyncCallable;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.SettableFuture;
import com.google.common.util.concurrent.ThreadFactoryBuilder;
import com.google.fcp.client.FakeTimeSource;
import com.google.fcp.client.confidentialcompute.ConfidentialComputeCrypto.EncryptionResult;
import com.google.fcp.client.confidentialcompute.ConfidentialComputeCrypto.VerificationResult;
import com.google.fcp.client.confidentialcompute.http.HttpRequest;
import com.google.fcp.client.confidentialcompute.http.HttpResponse;
import com.google.fcp.client.confidentialcompute.http.HttpTransport;
import com.google.fcp.client.confidentialcompute.http.InvalidRequestException;
import com.google.fcp.client.confidentialcompute.http.UrlConnectionHttpTransport;
import com.google.fcp.client.confidentialcompute.http.UrlConnectionHttpTransportDeps;
import com.google.fcp.client.confidentialcompute.internal.http.FakeHttpUrlConnectionEngine;
import com.google.fcp.client.confidentialcompute.internal.http.FakeHttpUrlConnectionEngine.FakeHttpUrlConnection;
import com.google.fcp.client.confidentialcompute.internal.http.TestingHttpTransport;
import com.google.fcp.client.confidentialcompute.internal.http.TestingHttpTransport.PendingRequest;
import com.google.fcp.client.flags.FcpClientFlags;
import com.google.fcp.client.stabilitymonitor.DiagnosticEvent;
import com.google.fcp.client.stabilitymonitor.DiagnosticEvent.Kind;
import com.google.fcp.client.stabilitymonitor.RecordingStabilityMonitor;
import com.google.intelligence.fcp.confidentialcompute.AccessPolicyEndorsementOptions;
import com.google.intelligence.fcp.confidentialcompute.Key;
import com.google.internal.federated.plan.PopulationEligibilitySpec;
import com.google.internal.federated.plan.PopulationEligibilitySpec.TaskInfo;
import com.google.internal.federated.plan.PopulationEligibilitySpec.TaskInfo.TaskAssignmentMode;
import com.google.internal.federatedcompute.v1.EligibilityEvalTask;
import com.google.internal.federatedcompute.v1.EligibilityEvalTaskResponse;
import com.google.internal.federatedcompute.v1.ForwardingInfo;
import com.google.internal.federatedcompute.v1.PerformMultipleTaskAssignmentsResponse;
import com.google.internal.federatedcompute.v1.RejectionInfo;
import com.google.internal.federatedcompute.v1.Resource;
import com.google.internal.federatedcompute.v1.TaskAssignment;
import com.google.longrunning.Operation;
import com.google.protobuf.ByteString;
import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.IOException;
import java.lang.ref.ReferenceQueue;
import java.lang.ref.WeakReference;
import java.net.CookieHandler;
import java.net.URI;
import java.nio.file.Files;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executor;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.ScheduledThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.zip.GZIPInputStream;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;

/** Unit tests for {@link ConfidentialCompute}. */
@RunWith(AndroidJUnit4.class)
public final class ConfidentialComputeTest {

  @Rule public final TemporaryFolder temporaryFolder = new TemporaryFolder();

  private static final FcpClientFlags FLAGS =
      new FcpClientFlags() {
        @Override
        public String serverUrl() {
          return "https://flags.example.com";
        }

        @Override
        public Duration httpConnectTimeout() {
          return Duration.ofMillis(1234);
        }

        @Override
        public Duration httpReadTimeout() {
          return Duration.ofMillis(5678);
        }
      };

  @Test
  public void setApiKey_emptyString_throwsIllegalArgumentException() {
    ConfidentialCompute.Builder builder = ConfidentialCompute.builder();
    assertThrows(IllegalArgumentException.class, () -> builder.setApiKey(""));
  }

  @Test
  public void build_withEmptyFlagServerUrl_throwsIllegalArgumentException() {
    ConfidentialCompute.Builder builder =
        ConfidentialCompute.builder()
            .setFlags(
                new FcpClientFlags() {
                  @Override
                  public String serverUrl() {
                    return "";
                  }
                })
            .setApiKey("test-key")
            .setContext(ApplicationProvider.getApplicationContext())
            .disableSwor();
    assertThrows(IllegalArgumentException.class, builder::build);
  }

  @Test
  public void build_withFlags_defaultStagesUseFlagServerUrlAndTimeouts() {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.setDefaultResponse(500, new byte[0]);
    ConfidentialCompute cc =
        new ConfidentialCompute.Builder(
                new ConfidentialCompute.UrlConnectionHttpTransportProvider(engine))
            .setFlags(FLAGS)
            .setApiKey("test-key")
            .setContext(ApplicationProvider.getApplicationContext())
            .disableSwor()
            .setExecutor(directExecutor())
            .build();

    ListenableFuture<ImmutableList<WorkloadSet>> fetch =
        cc.workloadSetFetcher().fetch("log_source");
    assertThrows(ExecutionException.class, fetch::get);
    ListenableFuture<Void> upload =
        cc.payloadUploader().upload(createWorkloadSet(), EncodedPayload.create(ByteString.EMPTY));
    assertThrows(ExecutionException.class, upload::get);

    FakeHttpUrlConnection checkin = engine.onlyRequestContaining("flags.example.com").connection();
    assertThat(checkin.getConnectTimeout()).isEqualTo(1234);
    assertThat(checkin.getReadTimeout()).isEqualTo(5678);
    FakeHttpUrlConnection blobUpload =
        engine.onlyRequestContaining("upload.example.com").connection();
    assertThat(blobUpload.getConnectTimeout()).isEqualTo(1234);
    assertThat(blobUpload.getReadTimeout()).isEqualTo(5678);
  }

  @Test
  public void build_withCustomExecutorAndDefaultTransport_runsRequestsOnCustomExecutor()
      throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.setDefaultResponse(200, rejectedCheckIn());
    ExecutorService hostExecutor =
        Executors.newSingleThreadExecutor(
            new ThreadFactoryBuilder().setNameFormat("test-host-executor-%d").build());
    try {
      ConfidentialCompute cc =
          new ConfidentialCompute.Builder(
                  new ConfidentialCompute.UrlConnectionHttpTransportProvider(engine))
              .setFlags(FLAGS)
              .setApiKey("test-key")
              .setContext(ApplicationProvider.getApplicationContext())
              .disableSwor()
              .setExecutor(hostExecutor)
              .build();

      assertThat(cc.workloadSetFetcher().fetch("log_source").get(10, SECONDS)).isEmpty();
      assertThat(engine.onlyRequestContaining("flags.example.com").threadName())
          .startsWith("test-host-executor-");
    } finally {
      hostExecutor.shutdownNow();
    }
  }

  @Test
  public void build_withoutExecutorAndDefaultTransport_runsRequestsOnDefaultPool()
      throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.setDefaultResponse(200, rejectedCheckIn());
    ConfidentialCompute cc =
        new ConfidentialCompute.Builder(
                new ConfidentialCompute.UrlConnectionHttpTransportProvider(engine))
            .setFlags(FLAGS)
            .setApiKey("test-key")
            .setContext(ApplicationProvider.getApplicationContext())
            .disableSwor()
            .build();

    assertThat(cc.workloadSetFetcher().fetch("log_source").get(10, SECONDS)).isEmpty();
    String threadName = engine.onlyRequestContaining("flags.example.com").threadName();
    assertThat(threadName).startsWith("fcp-confidentialcompute-");
    assertThat(threadName).isNotEqualTo(Thread.currentThread().getName());
  }

  @Test
  public void build_withScheduledExecutor_defaultFetcherUsesItForOperationPolls() throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo(":request", 200, eetResponseWithOneTask().toByteArray());
    engine.respondTo(
        ":performmultiple",
        200,
        PerformMultipleTaskAssignmentsResponse.newBuilder()
            .addTaskAssignments(
                TaskAssignment.newBuilder()
                    .setTaskName("task")
                    .setAggregationId("agg_1")
                    .setAuthorizationToken("auth_1")
                    .setAggregationDataForwardingInfo(
                        ForwardingInfo.newBuilder().setTargetUriPrefix("/")))
            .build()
            .toByteArray());
    engine.respondTo(
        ":startdataupload",
        200,
        Operation.newBuilder().setDone(false).setName("operations/op").build().toByteArray());
    engine.respondTo("operations/op", 500, new byte[0]);
    AtomicInteger scheduledCount = new AtomicInteger();
    ScheduledThreadPoolExecutor scheduler =
        new ScheduledThreadPoolExecutor(1) {
          @Override
          public ScheduledFuture<?> schedule(Runnable command, long delay, TimeUnit unit) {
            scheduledCount.incrementAndGet();
            return super.schedule(command, 0, TimeUnit.MILLISECONDS);
          }
        };
    try {
      ConfidentialCompute cc =
          ConfidentialCompute.builder()
              .setFlags(FLAGS)
              .setApiKey("test-key")
              .setContext(ApplicationProvider.getApplicationContext())
              .disableSwor()
              .setHttpTransport(
                  new UrlConnectionHttpTransport(
                      UrlConnectionHttpTransportDeps.builder().setEngine(engine).build()))
              .setExecutor(directExecutor())
              .setScheduledExecutor(scheduler)
              .build();

      assertThat(cc.workloadSetFetcher().fetch("log_source").get(10, SECONDS)).isEmpty();
      assertThat(scheduledCount.get()).isEqualTo(1);
      assertThat(engine.requestsContaining("operations/op")).hasSize(1);
    } finally {
      scheduler.shutdownNow();
    }
  }

  @Test
  public void build_withoutApiKey_throwsIllegalStateException() {
    ConfidentialCompute.Builder builder =
        ConfidentialCompute.builder().setContext(ApplicationProvider.getApplicationContext());
    IllegalStateException e = assertThrows(IllegalStateException.class, builder::build);
    assertThat(e).hasMessageThat().contains("apiKey");
  }

  @Test
  public void build_allStagesReplaced_needsNoServerUrlOrApiKey() {
    WorkloadSetFetcher fetcher = logSourceName -> immediateFuture(ImmutableList.of());
    ConfidentialPayloadEncoder encoder = unsupportedEncoder();
    ConfidentialPayloadUploader uploader =
        (workloadSet, payload) -> immediateFailedFuture(new UnsupportedOperationException());

    ConfidentialCompute cc =
        ConfidentialCompute.builder()
            .setWorkloadSetFetcher(fetcher)
            .setPayloadEncoder(encoder)
            .setPayloadUploader(uploader)
            .build();

    assertThat(cc.workloadSetFetcher()).isSameInstanceAs(fetcher);
    assertThat(cc.payloadEncoder()).isSameInstanceAs(encoder);
    assertThat(cc.payloadUploader()).isSameInstanceAs(uploader);
  }

  @Test
  public void build_encoderReplaced_keepsDefaultFetcherAndUploader() {
    ConfidentialPayloadEncoder encoder = unsupportedEncoder();

    ConfidentialCompute cc =
        ConfidentialCompute.builder()
            .disableSwor()
            .setApiKey("test-key")
            .setContext(ApplicationProvider.getApplicationContext())
            .setPayloadEncoder(encoder)
            .build();

    assertThat(cc.payloadEncoder()).isSameInstanceAs(encoder);
    assertThat(cc.workloadSetFetcher()).isNotNull();
    assertThat(cc.payloadUploader()).isNotNull();
  }

  @Test
  public void build_withoutContextWithDefaultFetcher_throwsIllegalStateException() {
    ConfidentialCompute.Builder builder =
        ConfidentialCompute.builder()
            .setApiKey("test-key")
            .disableSwor()
            .setPayloadEncoder(unsupportedEncoder());
    IllegalStateException e = assertThrows(IllegalStateException.class, builder::build);
    assertThat(e).hasMessageThat().contains("context");
  }

  @Test
  public void build_withContext_buildsDefaultStages() {
    ConfidentialCompute cc =
        ConfidentialCompute.builder()
            .setApiKey("test-key")
            .setContext(ApplicationProvider.getApplicationContext())
            .build();

    assertThat(cc.workloadSetFetcher()).isNotNull();
    assertThat(cc.payloadUploader()).isNotNull();
  }

  @Test
  public void build_withoutContextWithSwor_throwsIllegalStateException() {
    ConfidentialCompute.Builder builder = ConfidentialCompute.builder().setApiKey("test-key");
    IllegalStateException e = assertThrows(IllegalStateException.class, builder::build);
    assertThat(e).hasMessageThat().contains("context");
  }

  @Test
  public void build_withoutContextWithSworDisabledAndDefaultEncoder_throwsIllegalStateException() {
    ConfidentialCompute.Builder builder =
        ConfidentialCompute.builder()
            .setApiKey("test-key")
            .disableSwor()
            .setWorkloadSetFetcher(logSourceName -> immediateFuture(ImmutableList.of()));
    IllegalStateException e = assertThrows(IllegalStateException.class, builder::build);
    assertThat(e).hasMessageThat().contains("payload encoder");
  }

  @Test
  public void build_withContext_defaultFetcherCachesResources() throws Exception {
    FakeTimeSource timeSource = new FakeTimeSource();
    FakeHttpUrlConnectionEngine engine = engineServingCacheablePopulationSpec("cached_spec_id");
    ConfidentialCompute cc =
        ConfidentialCompute.builder()
            .setApiKey("test-key")
            .setContext(ApplicationProvider.getApplicationContext())
            .setTimeSource(timeSource)
            .disableSwor()
            .setHttpTransport(
                new UrlConnectionHttpTransport(
                    UrlConnectionHttpTransportDeps.builder().setEngine(engine).build()))
            .setExecutor(directExecutor())
            .build();

    var unused1 = cc.workloadSetFetcher().fetch("log_source").get();
    var unused2 = cc.workloadSetFetcher().fetch("log_source").get();
    assertThat(engine.requestsContaining("/popspec")).hasSize(1);

    timeSource.advance(Duration.ofDays(14).plusSeconds(1));
    var unused3 = cc.workloadSetFetcher().fetch("log_source").get();
    assertThat(engine.requestsContaining("/popspec")).hasSize(2);
  }

  @Test
  public void build_withNonPositiveMaxResourceCacheSizeFlag_disablesResourceCache()
      throws Exception {
    for (long limit : new long[] {0L, -1L}) {
      FakeHttpUrlConnectionEngine engine =
          engineServingCacheablePopulationSpec("disabled_spec_id_" + limit);
      ConfidentialCompute cc =
          ConfidentialCompute.builder()
              .setFlags(
                  new FcpClientFlags() {
                    @Override
                    public long maxResourceCacheSizeBytes() {
                      return limit;
                    }
                  })
              .setApiKey("test-key")
              .setContext(ApplicationProvider.getApplicationContext())
              .disableSwor()
              .setHttpTransport(
                  new UrlConnectionHttpTransport(
                      UrlConnectionHttpTransportDeps.builder().setEngine(engine).build()))
              .setExecutor(directExecutor())
              .build();

      var unused1 = cc.workloadSetFetcher().fetch("log_source").get();
      var unused2 = cc.workloadSetFetcher().fetch("log_source").get();

      assertThat(engine.requestsContaining("/popspec")).hasSize(2);
    }
  }

  @Test
  public void build_withSmallMaxResourceCacheSizeFlag_passesLimitToCache() throws Exception {
    FakeHttpUrlConnectionEngine engine = engineServingCacheablePopulationSpec("limited_spec_id");
    ConfidentialCompute cc =
        ConfidentialCompute.builder()
            .setFlags(
                new FcpClientFlags() {
                  @Override
                  public long maxResourceCacheSizeBytes() {
                    return 4;
                  }
                })
            .setApiKey("test-key")
            .setContext(ApplicationProvider.getApplicationContext())
            .disableSwor()
            .setHttpTransport(
                new UrlConnectionHttpTransport(
                    UrlConnectionHttpTransportDeps.builder().setEngine(engine).build()))
            .setExecutor(directExecutor())
            .build();

    var unused1 = cc.workloadSetFetcher().fetch("log_source").get();
    var unused2 = cc.workloadSetFetcher().fetch("log_source").get();

    assertThat(engine.requestsContaining("/popspec")).hasSize(2);
  }

  @Test
  public void build_withContextAndTransportThatCachesResources_skipsRoomResourceCache()
      throws Exception {
    FakeHttpUrlConnectionEngine engine =
        engineServingCacheablePopulationSpec("transport_cached_spec_id");
    List<HttpRequest> resourceRequests = new ArrayList<>();
    UrlConnectionHttpTransport delegate =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .setCachesResources(/* cachesResources= */ true)
                .build());
    HttpTransport transport =
        new HttpTransport() {
          @Override
          public ListenableFuture<HttpResponse> execute(HttpRequest request) {
            if (request.uri().getPath().equals("/popspec")) {
              resourceRequests.add(request);
            }
            return delegate.execute(request);
          }

          @Override
          public boolean cachesResources() {
            return delegate.cachesResources();
          }
        };
    ConfidentialCompute cc =
        ConfidentialCompute.builder()
            .setApiKey("test-key")
            .setContext(ApplicationProvider.getApplicationContext())
            .disableSwor()
            .setHttpTransport(transport)
            .setExecutor(directExecutor())
            .build();

    var unused1 = cc.workloadSetFetcher().fetch("log_source").get();
    var unused2 = cc.workloadSetFetcher().fetch("log_source").get();

    assertThat(resourceRequests).hasSize(2);
    assertThat(resourceRequests.get(0).cacheable()).isTrue();
    assertThat(resourceRequests.get(1).cacheable()).isTrue();
  }

  /**
   * Returns an engine that serves a population eligibility spec at {@code /popspec} with {@code
   * cacheId} as its {@code client_cache_id}. The spec is not empty and has no multiple-assignment
   * tasks.
   */
  private static FakeHttpUrlConnectionEngine engineServingCacheablePopulationSpec(String cacheId) {
    Resource spec =
        Resource.newBuilder()
            .setUri("https://example.com/popspec")
            .setClientCacheId(cacheId)
            .setMaxAge(
                Resource.getDefaultInstance().getMaxAge().toBuilder()
                    .setSeconds(Duration.ofDays(14).toSeconds()))
            .build();
    byte[] specBytes =
        PopulationEligibilitySpec.newBuilder()
            .addTaskInfo(
                TaskInfo.newBuilder()
                    .setTaskName("single_task")
                    .setTaskAssignmentMode(TaskAssignmentMode.TASK_ASSIGNMENT_MODE_SINGLE))
            .build()
            .toByteArray();
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.setDefaultResponse(200, new byte[0]);
    engine.respondTo("/popspec", 200, specBytes);
    engine.respondTo(
        ":request",
        200,
        EligibilityEvalTaskResponse.newBuilder()
            .setSessionId("session")
            .setTaskAssignmentForwardingInfo(ForwardingInfo.newBuilder().setTargetUriPrefix("/"))
            .setEligibilityEvalTask(
                EligibilityEvalTask.newBuilder().setPopulationEligibilitySpec(spec))
            .build()
            .toByteArray());
    return engine;
  }

  @Test
  public void build_withStabilityMonitor_defaultFetcherAndUploaderLogToIt() {
    RecordingStabilityMonitor monitor = new RecordingStabilityMonitor();
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.setDefaultResponse(500, new byte[0]);
    ConfidentialCompute cc =
        ConfidentialCompute.builder()
            .setApiKey("test-key")
            .setContext(ApplicationProvider.getApplicationContext())
            .disableSwor()
            .setHttpTransport(
                new UrlConnectionHttpTransport(
                    UrlConnectionHttpTransportDeps.builder().setEngine(engine).build()))
            .setExecutor(directExecutor())
            .setStabilityMonitor(monitor)
            .build();

    ListenableFuture<ImmutableList<WorkloadSet>> fetch =
        cc.workloadSetFetcher().fetch("log_source");
    assertThrows(ExecutionException.class, fetch::get);
    ListenableFuture<Void> upload =
        cc.payloadUploader().upload(createWorkloadSet(), EncodedPayload.create(ByteString.EMPTY));
    assertThrows(ExecutionException.class, upload::get);

    assertThat(monitor.kinds())
        .containsExactly(
            Kind.CHECKIN_STARTED, Kind.CHECKIN_ERROR, Kind.UPLOAD_STARTED, Kind.UPLOAD_ERROR)
        .inOrder();
  }

  @Test
  public void build_withClocksAndMonitor_returnsThemAndDefaultStagesUseThem() {
    AtomicLong nanos = new AtomicLong();
    Ticker ticker =
        new Ticker() {
          @Override
          public long read() {
            return nanos.getAndAdd(Duration.ofMillis(7).toNanos());
          }
        };
    Instant now = Instant.parse("2026-11-12T12:00:00Z");
    FakeTimeSource timeSource = new FakeTimeSource(now);
    RecordingStabilityMonitor monitor = new RecordingStabilityMonitor();
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.setDefaultResponse(500, new byte[0]);
    ConfidentialCompute cc =
        ConfidentialCompute.builder()
            .setApiKey("test-key")
            .setContext(ApplicationProvider.getApplicationContext())
            .disableSwor()
            .setHttpTransport(
                new UrlConnectionHttpTransport(
                    UrlConnectionHttpTransportDeps.builder().setEngine(engine).build()))
            .setExecutor(directExecutor())
            .setTicker(ticker)
            .setTimeSource(timeSource)
            .setStabilityMonitor(monitor)
            .build();

    assertThrows(ExecutionException.class, () -> cc.workloadSetFetcher().fetch("log_source").get());
    assertThrows(
        ExecutionException.class,
        () ->
            cc.payloadUploader()
                .upload(createWorkloadSet(), EncodedPayload.create(ByteString.EMPTY))
                .get());

    assertThat(cc.ticker()).isSameInstanceAs(ticker);
    assertThat(cc.timeSource()).isSameInstanceAs(timeSource);
    assertThat(cc.stabilityMonitor()).isSameInstanceAs(monitor);
    for (DiagnosticEvent event : monitor.events()) {
      assertThat(event.timestamp()).isEqualTo(now);
    }
    assertThat(monitor.event(Kind.CHECKIN_ERROR).duration()).isEqualTo(Duration.ofMillis(7));
    assertThat(monitor.event(Kind.UPLOAD_ERROR).duration()).isEqualTo(Duration.ofMillis(7));
  }

  @Test
  public void build_withDeviceAttestationProvider_defaultFetcherUsesIt() {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.setDefaultResponse(500, new byte[0]);
    engine.respondTo(":request", 200, eetResponseWithOneTask().toByteArray());
    List<String> contentBindings = new ArrayList<>();
    ConfidentialCompute cc =
        ConfidentialCompute.builder()
            .setApiKey("test-key")
            .setContext(ApplicationProvider.getApplicationContext())
            .disableSwor()
            .setHttpTransport(
                new UrlConnectionHttpTransport(
                    UrlConnectionHttpTransportDeps.builder().setEngine(engine).build()))
            .setExecutor(directExecutor())
            .setDeviceAttestationProvider((logSourceName, contentBinding, fetchId) -> {
              contentBindings.add(contentBinding);
              return immediateFuture("measurement");
            })
            .build();

    ListenableFuture<ImmutableList<WorkloadSet>> fetch =
        cc.workloadSetFetcher().fetch("log_source");
    assertThrows(ExecutionException.class, fetch::get);

    assertThat(contentBindings).containsExactly("session_id");
  }

  /** An encoder whose encodes all fail; for tests that only check which encoder is built. */
  private static ConfidentialPayloadEncoder unsupportedEncoder() {
    return new ConfidentialPayloadEncoder() {
      @Override
      public ListenableFuture<EncodedPayload> encode(
          WorkloadSet workloadSet,
          AccessPolicyEndorsementOptions endorsementOptions,
          List<? extends TimestampedInput> inputs) {
        return immediateFailedFuture(new UnsupportedOperationException());
      }

      @Override
      public ListenableFuture<EncodedPayload> encode(
          WorkloadSet workloadSet, AccessPolicyEndorsementOptions endorsementOptions, Cursor rows) {
        return immediateFailedFuture(new UnsupportedOperationException());
      }

      @Override
      public ListenableFuture<EncodedPayload> encode(
          WorkloadSet workloadSet,
          AccessPolicyEndorsementOptions endorsementOptions,
          Map<String, ? extends Cursor> rowsByQuery) {
        return immediateFailedFuture(new UnsupportedOperationException());
      }
    };
  }

  /** A check-in response whose eligibility spec has one multiple-assignment task. */
  private static EligibilityEvalTaskResponse eetResponseWithOneTask() {
    PopulationEligibilitySpec spec =
        PopulationEligibilitySpec.newBuilder()
            .addTaskInfo(
                TaskInfo.newBuilder()
                    .setTaskName("task")
                    .setTaskAssignmentMode(TaskAssignmentMode.TASK_ASSIGNMENT_MODE_MULTIPLE))
            .build();
    return EligibilityEvalTaskResponse.newBuilder()
        .setSessionId("session_id")
        .setTaskAssignmentForwardingInfo(ForwardingInfo.newBuilder().setTargetUriPrefix("/"))
        .setEligibilityEvalTask(
            EligibilityEvalTask.newBuilder()
                .setPopulationEligibilitySpec(
                    Resource.newBuilder()
                        .setInlineResource(
                            Resource.InlineResource.newBuilder().setData(spec.toByteString()))))
        .build();
  }

  @Test
  public void build_defaultStages_runOneCallAtATime() throws Exception {
    TestingHttpTransport transport = new TestingHttpTransport();
    ConfidentialCompute cc = buildWithTransport(transport);

    ListenableFuture<ImmutableList<WorkloadSet>> fetch =
        cc.workloadSetFetcher().fetch("log_source");
    ListenableFuture<Void> upload =
        cc.payloadUploader().upload(createWorkloadSet(), EncodedPayload.create(ByteString.EMPTY));
    PendingRequest checkIn = transport.awaitRequest();

    // The fetch holds no thread while its check-in is in flight, but the upload still waits for it.
    assertThat(checkIn.request().uri().toString()).contains(":request");
    assertThat(transport.hasUnreturnedRequest()).isFalse();
    assertThat(upload.isDone()).isFalse();

    checkIn.respondOk(rejectedCheckIn());
    assertThat(fetch.get()).isEmpty();
    PendingRequest blobUpload = transport.awaitRequest();
    assertThat(blobUpload.request().uri().toString()).contains("/upload/v1/media/");
    blobUpload.respondOk(new byte[0]);
    transport.awaitRequest().respondOk(new byte[0]);
    upload.get();
  }

  @Test
  public void build_defaultStageCallCancelled_cancelsItsRequest() throws Exception {
    TestingHttpTransport transport = new TestingHttpTransport();
    ConfidentialCompute cc = buildWithTransport(transport);

    ListenableFuture<ImmutableList<WorkloadSet>> fetch =
        cc.workloadSetFetcher().fetch("log_source");
    PendingRequest checkIn = transport.awaitRequest();
    assertThat(fetch.cancel(false)).isTrue();

    assertThat(checkIn.response().isCancelled()).isTrue();
  }

  @Test
  public void build_defaultStageCallCancelledWhileWaiting_neverStarts() throws Exception {
    TestingHttpTransport transport = new TestingHttpTransport();
    ConfidentialCompute cc = buildWithTransport(transport);

    ListenableFuture<ImmutableList<WorkloadSet>> fetch =
        cc.workloadSetFetcher().fetch("log_source");
    ListenableFuture<Void> upload =
        cc.payloadUploader().upload(createWorkloadSet(), EncodedPayload.create(ByteString.EMPTY));
    ListenableFuture<ImmutableList<WorkloadSet>> secondFetch =
        cc.workloadSetFetcher().fetch("log_source");
    assertThat(upload.cancel(false)).isTrue();
    transport.awaitRequest().respondOk(rejectedCheckIn());

    assertThat(fetch.get()).isEmpty();
    // The call after the cancelled one starts; the cancelled one sent nothing.
    PendingRequest secondCheckIn = transport.awaitRequest();
    assertThat(secondCheckIn.request().uri().toString()).contains(":request");
    secondCheckIn.respondOk(rejectedCheckIn());
    assertThat(secondFetch.get()).isEmpty();
    assertThat(transport.hasUnreturnedRequest()).isFalse();
  }

  private static ConfidentialCompute buildWithTransport(TestingHttpTransport transport) {
    return ConfidentialCompute.builder()
        .setApiKey("test-key")
        .setContext(ApplicationProvider.getApplicationContext())
        .disableSwor()
        .setHttpTransport(transport)
        .setExecutor(directExecutor())
        .build();
  }

  private static byte[] rejectedCheckIn() {
    return EligibilityEvalTaskResponse.newBuilder()
        .setRejectionInfo(RejectionInfo.getDefaultInstance())
        .build()
        .toByteArray();
  }

  private static WorkloadSet createWorkloadSet() {
    return WorkloadSet.builder()
        .setName("workload_set")
        .setSignedEndorsements(ByteString.EMPTY)
        .setEncryptionConfig(ByteString.copyFromUtf8("encryption-config"))
        .setUploadTokens(
            UploadTokens.builder()
                .setAggregationId("agg")
                .setClientToken("token")
                .setUploadUri("https://upload.example.com")
                .setResourceName("resource")
                .setSubmitUriPrefix("https://submit.example.com")
                .build())
        .setLogSourceName("log_source")
        .setFetchId(1)
        .build();
  }

  @Test
  public void defaultEncoder_staticPrivacyId_sharesPersistedSeedAcrossInstances() throws Exception {
    VerificationResult verificationResult =
        VerificationResult.create(
            Key.newBuilder()
                .setAlgorithm(Key.Algorithm.HPKE_X25519_SHA256_AES128_GCM)
                .setKeyMaterial(ByteString.copyFromUtf8("public-key"))
                .build(),
            ByteString.copyFromUtf8("key-id"),
            ByteString.copyFromUtf8("policy-sha256"),
            ByteString.EMPTY);
    AtomicReference<byte[]> plaintext1 = new AtomicReference<>();
    AtomicReference<byte[]> plaintext2 = new AtomicReference<>();
    ConfidentialComputeCrypto crypto1 = recordingCrypto(verificationResult, plaintext1);
    ConfidentialComputeCrypto crypto2 = recordingCrypto(verificationResult, plaintext2);

    WorkloadSet workloadSet =
        WorkloadSet.builder()
            .setName("log_source/uploads")
            .setSignedEndorsements(ByteString.EMPTY)
            .setEncryptionConfig(ByteString.copyFromUtf8("encryption-config"))
            .setUploadTokens(
                UploadTokens.builder()
                    .setAggregationId("agg")
                    .setClientToken("token")
                    .setUploadUri("https://upload.example.com")
                    .setResourceName("resource")
                    .setSubmitUriPrefix("https://submit.example.com")
                    .build())
            .setLogSourceName("log_source")
            .setFetchId(1)
            .setPrivacyIdSpec(PrivacyIdSpec.STATIC)
            .build();
    ImmutableList<TimestampedInput> inputs =
        ImmutableList.of(
            TimestampedInput.of(ByteString.copyFromUtf8("entry-1"), "2026-11-20T12:00:00Z"));

    ConfidentialCompute first =
        ConfidentialCompute.builder()
            .setApiKey("test-key")
            .setContext(ApplicationProvider.getApplicationContext())
            .disableSwor()
            .setCrypto(crypto1)
            .setExecutor(directExecutor())
            .build();
    ConfidentialCompute second =
        ConfidentialCompute.builder()
            .setApiKey("test-key")
            .setContext(ApplicationProvider.getApplicationContext())
            .disableSwor()
            .setCrypto(crypto2)
            .setExecutor(directExecutor())
            .build();

    var unused1 =
        first
            .payloadEncoder()
            .encode(workloadSet, AccessPolicyEndorsementOptions.getDefaultInstance(), inputs)
            .get();
    var unused2 =
        second
            .payloadEncoder()
            .encode(workloadSet, AccessPolicyEndorsementOptions.getDefaultInstance(), inputs)
            .get();

    ByteString checkpoint1 =
        ByteString.readFrom(new GZIPInputStream(new ByteArrayInputStream(plaintext1.get())));
    ByteString checkpoint2 =
        ByteString.readFrom(new GZIPInputStream(new ByteArrayInputStream(plaintext2.get())));
    assertThat(checkpoint1).isEqualTo(checkpoint2);
    assertThat(checkpoint1.toStringUtf8()).contains("confidential_compute_privacy_id");
  }

  private static ConfidentialComputeCrypto recordingCrypto(
      VerificationResult verificationResult, AtomicReference<byte[]> capturedPlaintext) {
    return new ConfidentialComputeCrypto() {
      @Override
      public VerificationResult verify(
          AccessPolicyEndorsementOptions options,
          ByteString signedEndorsements,
          ByteString encryptionConfig) {
        return verificationResult;
      }

      @Override
      public EncryptionResult encrypt(
          byte[] plaintext, Key recipientPublicKey, byte[] associatedData) {
        capturedPlaintext.set(plaintext);
        return EncryptionResult.create(
            plaintext, ByteString.copyFromUtf8("encapped"), ByteString.copyFromUtf8("wrapped"));
      }
    };
  }

  @Test
  public void callSequencer_cancelledWaitingCalls_drainIterativelyAndReleaseCallable()
      throws Exception {
    ConfidentialCompute.CallSequencer sequencer = new ConfidentialCompute.CallSequencer();
    SettableFuture<Void> inFlight = SettableFuture.create();
    ListenableFuture<Void> first = sequencer.submit(() -> inFlight);

    ReferenceQueue<AsyncCallable<Void>> refQueue = new ReferenceQueue<>();
    WeakReference<AsyncCallable<Void>> cancelledCallableRef =
        submitAndCancelWaitingCall(sequencer, refQueue);
    for (int i = 0; i < 20 && cancelledCallableRef.get() != null; i++) {
      System.gc();
      var unused = refQueue.remove(100);
    }
    assertThat(cancelledCallableRef.get()).isNull();

    for (int i = 0; i < 10_000; i++) {
      ListenableFuture<Void> queued = sequencer.submit(Futures::immediateVoidFuture);
      assertThat(queued.cancel(false)).isTrue();
    }
    ListenableFuture<String> tail = sequencer.submit(() -> immediateFuture("done"));

    inFlight.set(null);
    first.get();
    assertThat(tail.get()).isEqualTo("done");
  }

  @Test
  public void callSequencer_activeCallCancelled_startsWaitingCall() throws Exception {
    ConfidentialCompute.CallSequencer sequencer = new ConfidentialCompute.CallSequencer();
    SettableFuture<String> firstInner = SettableFuture.create();
    ListenableFuture<String> first = sequencer.submit(() -> firstInner);
    ListenableFuture<String> second = sequencer.submit(() -> immediateFuture("second"));

    assertThat(second.isDone()).isFalse();
    assertThat(first.cancel(false)).isTrue();

    assertThat(firstInner.isCancelled()).isTrue();
    assertThat(second.get()).isEqualTo("second");
  }

  @Test
  public void callSequencer_recoversAfterExceptionsErrorsAndDirectListenerErrors()
      throws Exception {
    ConfidentialCompute.CallSequencer sequencer = new ConfidentialCompute.CallSequencer();

    // Sync failure followed by queued call.
    ListenableFuture<Void> failedSync =
        sequencer.submit(() -> immediateFailedFuture(new IllegalStateException("fail")));
    assertThrows(ExecutionException.class, failedSync::get);

    // Async completion with a directExecutor() listener throwing Error still drains call 2.
    SettableFuture<String> asyncFirst = SettableFuture.create();
    ListenableFuture<String> first = sequencer.submit(() -> asyncFirst);
    first.addListener(
        () -> {
          throw new AssertionError("listener boom");
        },
        directExecutor());
    ListenableFuture<String> second = sequencer.submit(() -> immediateFuture("recovered"));

    assertThrows(AssertionError.class, () -> asyncFirst.set("ok"));
    assertThat(second.get()).isEqualTo("recovered");

    // Direct listener Error during queued sync completion still drains subsequent queued call.
    SettableFuture<Void> gate = SettableFuture.create();
    ListenableFuture<Void> gateFuture = sequencer.submit(() -> gate);
    ListenableFuture<String> badQueued = sequencer.submit(() -> immediateFuture("bad"));
    badQueued.addListener(
        () -> {
          throw new AssertionError("queued listener boom");
        },
        directExecutor());
    ListenableFuture<String> afterBad = sequencer.submit(() -> immediateFuture("after-bad"));

    assertThrows(AssertionError.class, () -> gate.set(null));
    gateFuture.get();
    assertThat(afterBad.get()).isEqualTo("after-bad");
  }

  @Test
  public void callSequencer_reentrantSubmitFromDirectListener_runsAfterCurrentCompletes()
      throws Exception {
    ConfidentialCompute.CallSequencer sequencer = new ConfidentialCompute.CallSequencer();
    SettableFuture<String> firstInner = SettableFuture.create();
    ListenableFuture<String> first = sequencer.submit(() -> firstInner);
    AtomicReference<ListenableFuture<String>> reentrant = new AtomicReference<>();
    AtomicBoolean firstDoneWhenReentrantRan = new AtomicBoolean();
    first.addListener(
        () ->
            reentrant.set(
                sequencer.submit(() -> {
                  firstDoneWhenReentrantRan.set(first.isDone());
                  return immediateFuture("second");
                })),
        directExecutor());

    firstInner.set("first");

    assertThat(reentrant.get().get()).isEqualTo("second");
    assertThat(firstDoneWhenReentrantRan.get()).isTrue();

    // When another call is already waiting, a reentrant submit runs after that queued call.
    SettableFuture<String> gateInner = SettableFuture.create();
    SettableFuture<String> queuedInner = SettableFuture.create();
    List<String> order = new ArrayList<>();
    ListenableFuture<String> gate = sequencer.submit(() -> gateInner);
    ListenableFuture<String> queued =
        sequencer.submit(
            () -> {
              order.add("queued");
              return queuedInner;
            });
    AtomicBoolean queuedDoneWhenReentrantRan = new AtomicBoolean();
    AtomicReference<ListenableFuture<String>> reentrantAfterQueued = new AtomicReference<>();
    gate.addListener(
        () ->
            reentrantAfterQueued.set(
                sequencer.submit(
                    () -> {
                      queuedDoneWhenReentrantRan.set(queued.isDone());
                      order.add("reentrant");
                      return immediateFuture("third");
                    })),
        directExecutor());

    gateInner.set("gate");
    assertThat(reentrantAfterQueued.get().isDone()).isFalse();
    queuedInner.set("queued");

    assertThat(reentrantAfterQueued.get().get()).isEqualTo("third");
    assertThat(queuedDoneWhenReentrantRan.get()).isTrue();
    assertThat(order).containsExactly("queued", "reentrant").inOrder();
  }

  @Test
  public void callSequencer_callReturnsCancelledFuture_cancelsResultAndRunsNextCall()
      throws Exception {
    ConfidentialCompute.CallSequencer sequencer = new ConfidentialCompute.CallSequencer();

    ListenableFuture<Void> cancelled = sequencer.submit(() -> immediateCancelledFuture());
    ListenableFuture<String> next = sequencer.submit(() -> immediateFuture("next"));

    assertThat(cancelled.isCancelled()).isTrue();
    assertThat(next.get()).isEqualTo("next");
  }

  @Test
  public void build_defaultEncode_waitsForInFlightFetch() throws Exception {
    TestingHttpTransport transport = new TestingHttpTransport();
    ConfidentialCompute cc = buildWithTransport(transport);

    ListenableFuture<ImmutableList<WorkloadSet>> fetch =
        cc.workloadSetFetcher().fetch("log_source");
    PendingRequest checkIn = transport.awaitRequest();
    ListenableFuture<EncodedPayload> encode =
        cc.payloadEncoder()
            .encode(
                createWorkloadSet(),
                AccessPolicyEndorsementOptions.getDefaultInstance(),
                ImmutableList.of());

    assertThat(encode.isDone()).isFalse();
    checkIn.respondOk(rejectedCheckIn());
    assertThat(fetch.get()).isEmpty();
    // Once fetch finishes, encode runs and fails on the placeholder workload set / empty inputs.
    assertThrows(ExecutionException.class, encode::get);
  }

  @Test
  public void build_defaultEncodeCursors_cancelledWhileWaitingForFetch_closesCursors()
      throws Exception {
    TestingHttpTransport transport = new TestingHttpTransport();
    ConfidentialCompute cc = buildWithTransport(transport);

    ListenableFuture<ImmutableList<WorkloadSet>> fetch =
        cc.workloadSetFetcher().fetch("log_source");
    PendingRequest checkIn = transport.awaitRequest();

    MatrixCursor singleRows = new MatrixCursor(new String[] {"a"});
    singleRows.addRow(new Object[] {1L});
    MatrixCursor mapRows1 = new MatrixCursor(new String[] {"a"});
    mapRows1.addRow(new Object[] {1L});
    MatrixCursor mapRows2 = new MatrixCursor(new String[] {"b"});
    mapRows2.addRow(new Object[] {2L});
    MatrixCursor afterCancelRows = new MatrixCursor(new String[] {"a"});

    ListenableFuture<EncodedPayload> cancelledSingle =
        cc.payloadEncoder()
            .encode(
                createWorkloadSet(),
                AccessPolicyEndorsementOptions.getDefaultInstance(),
                singleRows);
    ListenableFuture<EncodedPayload> cancelledMap =
        cc.payloadEncoder()
            .encode(
                createWorkloadSet(),
                AccessPolicyEndorsementOptions.getDefaultInstance(),
                ImmutableMap.of("q1", mapRows1, "q2", mapRows2));
    ListenableFuture<EncodedPayload> queuedAfterCancel =
        cc.payloadEncoder()
            .encode(
                createWorkloadSet(),
                AccessPolicyEndorsementOptions.getDefaultInstance(),
                afterCancelRows);

    assertThat(cancelledSingle.cancel(false)).isTrue();
    assertThat(cancelledMap.cancel(false)).isTrue();
    assertThat(singleRows.isClosed()).isTrue();
    assertThat(mapRows1.isClosed()).isTrue();
    assertThat(mapRows2.isClosed()).isTrue();
    assertThat(afterCancelRows.isClosed()).isFalse();

    checkIn.respondOk(rejectedCheckIn());
    assertThat(fetch.get()).isEmpty();
    assertThrows(ExecutionException.class, queuedAfterCancel::get);
    assertThat(afterCancelRows.isClosed()).isTrue();
  }

  @Test
  public void build_defaultEncodeCursors_nullArgsWhileWaiting_throwWithoutClosingCursors()
      throws Exception {
    TestingHttpTransport transport = new TestingHttpTransport();
    ConfidentialCompute cc = buildWithTransport(transport);

    ListenableFuture<ImmutableList<WorkloadSet>> fetch =
        cc.workloadSetFetcher().fetch("log_source");
    PendingRequest checkIn = transport.awaitRequest();

    WorkloadSet ws = createWorkloadSet();
    AccessPolicyEndorsementOptions opts = AccessPolicyEndorsementOptions.getDefaultInstance();
    MatrixCursor rows = new MatrixCursor(new String[] {"a"});
    ImmutableMap<String, Cursor> rowsByQuery = ImmutableMap.of("q1", rows);

    ConfidentialPayloadEncoder encoder = cc.payloadEncoder();
    assertThrows(NullPointerException.class, () -> encoder.encode(null, opts, rows));
    assertThrows(NullPointerException.class, () -> encoder.encode(ws, null, rows));
    assertThrows(NullPointerException.class, () -> encoder.encode(ws, opts, (Cursor) null));
    assertThrows(NullPointerException.class, () -> encoder.encode(null, opts, rowsByQuery));
    assertThrows(NullPointerException.class, () -> encoder.encode(ws, null, rowsByQuery));
    assertThrows(
        NullPointerException.class, () -> encoder.encode(ws, opts, (Map<String, Cursor>) null));
    assertThat(rows.isClosed()).isFalse();

    rows.close();
    checkIn.respondOk(rejectedCheckIn());
    assertThat(fetch.get()).isEmpty();
  }

  private static WeakReference<AsyncCallable<Void>> submitAndCancelWaitingCall(
      ConfidentialCompute.CallSequencer sequencer, ReferenceQueue<AsyncCallable<Void>> refQueue) {
    byte[] capturedPayload = new byte[1024];
    AsyncCallable<Void> call =
        () -> {
          assertThat(capturedPayload).hasLength(1024);
          return immediateVoidFuture();
        };
    WeakReference<AsyncCallable<Void>> ref = new WeakReference<>(call, refQueue);
    ListenableFuture<Void> queued = sequencer.submit(call);
    assertThat(queued.cancel(false)).isTrue();
    return ref;
  }

  @Test
  public void build_fetcherReplacedWithDefaultUploader_stillRequiresApiKey() {
    ConfidentialCompute.Builder builder =
        ConfidentialCompute.builder()
            .setWorkloadSetFetcher(logSourceName -> immediateFuture(ImmutableList.of()))
            .setContext(ApplicationProvider.getApplicationContext());
    IllegalStateException e = assertThrows(IllegalStateException.class, builder::build);
    assertThat(e).hasMessageThat().contains("apiKey");
  }

  @Test
  public void build_withContext_defaultTransportFallsBackToUrlConnectionInRobolectric() {
    CookieHandler previous = CookieHandler.getDefault();
    CookieHandler.setDefault(
        new CookieHandler() {
          @Override
          public ImmutableMap<String, List<String>> get(
              URI uri, Map<String, List<String>> requestHeaders) {
            return ImmutableMap.of();
          }

          @Override
          public void put(URI uri, Map<String, List<String>> responseHeaders) {}
        });
    try {
      ConfidentialCompute cc =
          ConfidentialCompute.builder()
              .setApiKey("test-key")
              .setContext(ApplicationProvider.getApplicationContext())
              .disableSwor()
              .setExecutor(directExecutor())
              .build();

      ExecutionException fetchThrown =
          assertThrows(
              ExecutionException.class, () -> cc.workloadSetFetcher().fetch("log_source").get());
      assertThat(fetchThrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);

      ExecutionException uploadThrown =
          assertThrows(
              ExecutionException.class,
              () ->
                  cc.payloadUploader()
                      .upload(createWorkloadSet(), EncodedPayload.create(ByteString.EMPTY))
                      .get());
      assertThat(uploadThrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
    } finally {
      CookieHandler.setDefault(previous);
    }
  }

  @Test
  public void httpEngineCallbackExecutor_nullOrDirect_usesDefaultPool() {
    Executor custom = command -> {};
    assertThat(ConfidentialCompute.httpEngineCallbackExecutor(custom)).isSameInstanceAs(custom);
    Executor fromNull = ConfidentialCompute.httpEngineCallbackExecutor(null);
    Executor fromDirect = ConfidentialCompute.httpEngineCallbackExecutor(directExecutor());
    assertThat(fromNull).isNotSameInstanceAs(directExecutor());
    assertThat(fromDirect).isSameInstanceAs(fromNull);
  }

  @Test
  public void build_withFlags_readsAndForwardsHttpRequestTimeoutToDefaultApi34HttpTransport()
      throws Exception {
    AtomicInteger requestTimeoutReads = new AtomicInteger();
    AtomicLong scheduledDelayMillis = new AtomicLong(-1);
    HttpEngine mockEngine = mock(HttpEngine.class);
    UrlRequest.Builder requestBuilder = mock(UrlRequest.Builder.class);
    UrlRequest mockRequest = mock(UrlRequest.class);
    when(mockEngine.newUrlRequestBuilder(anyString(), any(Executor.class), any()))
        .thenReturn(requestBuilder);
    when(requestBuilder.setHttpMethod(anyString())).thenReturn(requestBuilder);
    when(requestBuilder.addHeader(anyString(), anyString())).thenReturn(requestBuilder);
    when(requestBuilder.setCacheDisabled(anyBoolean())).thenReturn(requestBuilder);
    when(requestBuilder.setUploadDataProvider(any(UploadDataProvider.class), any(Executor.class)))
        .thenReturn(requestBuilder);
    when(requestBuilder.build()).thenReturn(mockRequest);

    ScheduledThreadPoolExecutor capturingScheduler =
        new ScheduledThreadPoolExecutor(1) {
          @Override
          public ScheduledFuture<?> schedule(Runnable command, long delay, TimeUnit unit) {
            scheduledDelayMillis.set(unit.toMillis(delay));
            return super.schedule(command, 0, MILLISECONDS);
          }
        };
    try {
      ConfidentialCompute cc =
          new ConfidentialCompute.Builder(
                  new ConfidentialCompute.Api34HttpTransportProvider(ignoredContext -> mockEngine))
              .setFlags(
                  new FcpClientFlags() {
                    @Override
                    public Duration httpRequestTimeout() {
                      requestTimeoutReads.incrementAndGet();
                      return Duration.ofSeconds(45);
                    }
                  })
              .setScheduledExecutor(capturingScheduler)
              .setApiKey("test-key")
              .setContext(ApplicationProvider.getApplicationContext())
              .disableSwor()
              .build();

      assertThat(requestTimeoutReads.get()).isEqualTo(1);

      ListenableFuture<ImmutableList<WorkloadSet>> fetchFuture =
          cc.workloadSetFetcher().fetch("log_source");
      assertThrows(ExecutionException.class, () -> fetchFuture.get(10, SECONDS));

      assertThat(requestTimeoutReads.get()).isEqualTo(1);
      assertThat(scheduledDelayMillis.get()).isEqualTo(45_000L);
    } finally {
      capturingScheduler.shutdownNow();
    }
  }

  @Test
  public void build_withInvalidHttpRequestTimeout_throws() {
    ConfidentialCompute.Builder nullTimeout =
        ConfidentialCompute.builder()
            .setFlags(
                new FcpClientFlags() {
                  @Override
                  public Duration httpRequestTimeout() {
                    return null;
                  }
                })
            .setApiKey("test-key")
            .setContext(ApplicationProvider.getApplicationContext())
            .disableSwor();
    var npe = assertThrows(NullPointerException.class, nullTimeout::build);
    assertThat(npe).hasMessageThat().contains("httpRequestTimeout");

    ConfidentialCompute.Builder zeroTimeout =
        ConfidentialCompute.builder()
            .setFlags(
                new FcpClientFlags() {
                  @Override
                  public Duration httpRequestTimeout() {
                    return Duration.ZERO;
                  }
                })
            .setApiKey("test-key")
            .setContext(ApplicationProvider.getApplicationContext())
            .disableSwor();
    assertThrows(IllegalArgumentException.class, zeroTimeout::build);

    ConfidentialCompute.Builder negativeTimeout =
        ConfidentialCompute.builder()
            .setFlags(
                new FcpClientFlags() {
                  @Override
                  public Duration httpRequestTimeout() {
                    return Duration.ofMillis(-1);
                  }
                })
            .setApiKey("test-key")
            .setContext(ApplicationProvider.getApplicationContext())
            .disableSwor();
    assertThrows(IllegalArgumentException.class, negativeTimeout::build);
  }

  @Test
  public void clearResourceCache_withoutContext_succeeds() throws Exception {
    ConfidentialCompute cc =
        ConfidentialCompute.builder()
            .setWorkloadSetFetcher(logSourceName -> immediateFuture(ImmutableList.of()))
            .setPayloadEncoder(unsupportedEncoder())
            .setPayloadUploader((workloadSet, payload) -> immediateVoidFuture())
            .build();

    cc.clearResourceCache().get(5, SECONDS);
  }

  @Test
  public void clearResourceCache_removesCacheFilesEvenWhenDisabled_preservesSworAndSeed()
      throws Exception {
    File root = temporaryFolder.newFolder("clear_disabled");
    File cacheDir = new File(root, "cache");
    File filesDir = new File(root, "files");
    File noBackupDir = new File(root, "nobackup");
    File datastoreDir = new File(filesDir, "datastore");
    assertThat(cacheDir.mkdirs()).isTrue();
    assertThat(datastoreDir.mkdirs()).isTrue();
    assertThat(noBackupDir.mkdirs()).isTrue();

    File cacheDb = new File(cacheDir, "fcp_resource_cache.db");
    File cacheWal = new File(cacheDir, "fcp_resource_cache.db-wal");
    File cacheShm = new File(cacheDir, "fcp_resource_cache.db-shm");
    File cacheJournal = new File(cacheDir, "fcp_resource_cache.db-journal");
    File sworFile = new File(datastoreDir, "fcp_swor_store.pb");
    File seedFile = new File(noBackupDir, "fcp_source_id_seed.pb");
    byte[] sworBytes = new byte[] {7, 8, 9};
    byte[] seedBytes = new byte[] {10, 11, 12};
    Files.write(cacheDb.toPath(), new byte[] {1, 2, 3});
    Files.write(cacheWal.toPath(), new byte[] {4, 5, 6});
    Files.write(cacheShm.toPath(), new byte[] {13, 14});
    Files.write(cacheJournal.toPath(), new byte[] {15, 16});
    Files.write(sworFile.toPath(), sworBytes);
    Files.write(seedFile.toPath(), seedBytes);

    Context customContext = isolatedStorageContext(cacheDir, filesDir, noBackupDir);
    ConfidentialCompute cc =
        ConfidentialCompute.builder()
            .setApiKey("test-key")
            .setContext(customContext)
            .disableSwor()
            .setFlags(
                new FcpClientFlags() {
                  @Override
                  public long maxResourceCacheSizeBytes() {
                    return 0;
                  }
                })
            .setExecutor(directExecutor())
            .build();

    cc.clearResourceCache().get(5, SECONDS);

    assertThat(cacheDb.exists()).isFalse();
    assertThat(cacheWal.exists()).isFalse();
    assertThat(cacheShm.exists()).isFalse();
    assertThat(cacheJournal.exists()).isFalse();
    assertThat(Files.readAllBytes(sworFile.toPath())).isEqualTo(sworBytes);
    assertThat(Files.readAllBytes(seedFile.toPath())).isEqualTo(seedBytes);
  }

  @Test
  public void clearResourceCache_missingFiles_noOpsWithoutCreatingFiles() throws Exception {
    File root = temporaryFolder.newFolder("clear_empty");
    File cacheDir = new File(root, "cache");
    File filesDir = new File(root, "files");
    File noBackupDir = new File(root, "nobackup");
    assertThat(cacheDir.mkdirs()).isTrue();
    assertThat(filesDir.mkdirs()).isTrue();
    assertThat(noBackupDir.mkdirs()).isTrue();

    Context customContext = isolatedStorageContext(cacheDir, filesDir, noBackupDir);
    ConfidentialCompute cc =
        ConfidentialCompute.builder()
            .setApiKey("test-key")
            .setContext(customContext)
            .setExecutor(directExecutor())
            .build();

    cc.clearResourceCache().get(5, SECONDS);
    cc.clearResourceCache().get(5, SECONDS);

    assertThat(new File(cacheDir, "fcp_resource_cache.db").exists()).isFalse();
    assertThat(new File(new File(filesDir, "datastore"), "fcp_swor_store.pb").exists()).isFalse();
    assertThat(new File(noBackupDir, "fcp_source_id_seed.pb").exists()).isFalse();
  }

  @Test
  public void clearResourceCache_waitsForInFlightFetch_andCancelDoesNotAbort() throws Exception {
    File root = temporaryFolder.newFolder("clear_inflight");
    File cacheDir = new File(root, "cache");
    File filesDir = new File(root, "files");
    File noBackupDir = new File(root, "nobackup");
    File datastoreDir = new File(filesDir, "datastore");
    assertThat(cacheDir.mkdirs()).isTrue();
    assertThat(datastoreDir.mkdirs()).isTrue();
    assertThat(noBackupDir.mkdirs()).isTrue();
    File cacheDb = new File(cacheDir, "fcp_resource_cache.db");
    File seedFile = new File(noBackupDir, "fcp_source_id_seed.pb");
    byte[] seedBytes = new byte[] {5, 6, 7, 8};
    Files.write(cacheDb.toPath(), new byte[] {1, 2, 3, 4});
    Files.write(seedFile.toPath(), seedBytes);

    TestingHttpTransport transport = new TestingHttpTransport();
    Context customContext = isolatedStorageContext(cacheDir, filesDir, noBackupDir);
    ConfidentialCompute cc =
        ConfidentialCompute.builder()
            .setApiKey("test-key")
            .setContext(customContext)
            .setHttpTransport(transport)
            .disableSwor()
            .setExecutor(directExecutor())
            .build();

    ListenableFuture<ImmutableList<WorkloadSet>> fetch = cc.workloadSetFetcher().fetch("source");
    PendingRequest checkIn = transport.awaitRequest();

    ListenableFuture<Void> clearFuture = cc.clearResourceCache();
    assertThat(clearFuture.isDone()).isFalse();
    assertThat(cacheDb.exists()).isTrue();

    // Cancelling the caller handle does not stop the queued clear or unblock later calls early.
    assertThat(clearFuture.cancel(true)).isTrue();
    assertThat(cacheDb.exists()).isTrue();
    ListenableFuture<ImmutableList<WorkloadSet>> secondFetch =
        cc.workloadSetFetcher().fetch("source");

    checkIn.respondOk(rejectedCheckIn());
    assertThat(fetch.get(5, SECONDS)).isEmpty();

    // Waiting for the second fetch request confirms the cancelled clear completed before it ran.
    PendingRequest secondCheckIn = transport.awaitRequest();
    assertThat(cacheDb.exists()).isFalse();
    assertThat(Files.readAllBytes(seedFile.toPath())).isEqualTo(seedBytes);
    secondCheckIn.respondOk(rejectedCheckIn());
    assertThat(secondFetch.get(5, SECONDS)).isEmpty();
  }

  @Test
  public void clearResourceCache_runsOnBuilderExecutorThread() throws Exception {
    File root = temporaryFolder.newFolder("clear_thread");
    File cacheDir = new File(root, "cache");
    File filesDir = new File(root, "files");
    File noBackupDir = new File(root, "nobackup");
    assertThat(cacheDir.mkdirs()).isTrue();
    assertThat(filesDir.mkdirs()).isTrue();
    assertThat(noBackupDir.mkdirs()).isTrue();

    AtomicReference<String> observedThread = new AtomicReference<>();
    Context customContext =
        new ContextWrapper(ApplicationProvider.getApplicationContext()) {
          @Override
          public Context getApplicationContext() {
            return this;
          }

          @Override
          public File getCacheDir() {
            observedThread.set(Thread.currentThread().getName());
            return cacheDir;
          }

          @Override
          public File getFilesDir() {
            return filesDir;
          }

          @Override
          public File getNoBackupFilesDir() {
            return noBackupDir;
          }
        };
    ExecutorService customExecutor =
        Executors.newSingleThreadExecutor(
            new ThreadFactoryBuilder().setNameFormat("test-cc-clear-%d").build());
    try {
      ConfidentialCompute cc =
          ConfidentialCompute.builder()
              .setApiKey("test-key")
              .setContext(customContext)
              .setExecutor(customExecutor)
              .build();

      cc.clearResourceCache().get(5, SECONDS);

      assertThat(observedThread.get()).startsWith("test-cc-clear-");
    } finally {
      customExecutor.shutdownNow();
    }
  }

  @Test
  public void clearResourceCache_shutDownExecutor_failsFutureWithRejectedExecutionException() {
    ExecutorService shutDownExecutor = Executors.newSingleThreadExecutor();
    shutDownExecutor.shutdown();
    ConfidentialCompute cc =
        ConfidentialCompute.builder()
            .setApiKey("test-key")
            .setContext(ApplicationProvider.getApplicationContext())
            .setExecutor(shutDownExecutor)
            .build();

    ListenableFuture<Void> future = cc.clearResourceCache();
    ExecutionException e = assertThrows(ExecutionException.class, () -> future.get(5, SECONDS));
    assertThat(e).hasCauseThat().isInstanceOf(RejectedExecutionException.class);
  }

  @Test
  public void clearResourceCache_unremovableFile_failsWithIoException() throws Exception {
    File root = temporaryFolder.newFolder("clear_failure");
    File cacheDir = new File(root, "cache");
    File filesDir = new File(root, "files");
    File noBackupDir = new File(root, "nobackup");
    assertThat(cacheDir.mkdirs()).isTrue();
    assertThat(filesDir.mkdirs()).isTrue();
    assertThat(noBackupDir.mkdirs()).isTrue();

    // Non-empty directory cannot be deleted by File.delete(), simulating an I/O failure reliably
    // even under root.
    File blockedCacheDb = new File(cacheDir, "fcp_resource_cache.db");
    assertThat(blockedCacheDb.mkdir()).isTrue();
    Files.write(new File(blockedCacheDb, "blocker").toPath(), new byte[] {1});

    Context customContext = isolatedStorageContext(cacheDir, filesDir, noBackupDir);
    ConfidentialCompute cc =
        ConfidentialCompute.builder()
            .setApiKey("test-key")
            .setContext(customContext)
            .disableSwor()
            .setExecutor(directExecutor())
            .build();

    ExecutionException thrown =
        assertThrows(ExecutionException.class, () -> cc.clearResourceCache().get(5, SECONDS));

    assertThat(thrown).hasCauseThat().isInstanceOf(IOException.class);
  }

  private static Context isolatedStorageContext(File cacheDir, File filesDir, File noBackupDir) {
    return new ContextWrapper(ApplicationProvider.getApplicationContext()) {
      @Override
      public Context getApplicationContext() {
        return this;
      }

      @Override
      public File getCacheDir() {
        return cacheDir;
      }

      @Override
      public File getFilesDir() {
        return filesDir;
      }

      @Override
      public File getNoBackupFilesDir() {
        return noBackupDir;
      }
    };
  }
}
