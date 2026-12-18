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

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkNotNull;
import static com.google.common.base.Preconditions.checkState;
import static com.google.common.util.concurrent.Futures.immediateCancelledFuture;
import static com.google.common.util.concurrent.Futures.immediateVoidFuture;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static com.google.common.util.concurrent.MoreExecutors.newSequentialExecutor;

import android.content.Context;
import android.database.Cursor;
import android.net.http.HttpEngine;
import android.os.Build;
import android.util.Log;
import androidx.annotation.GuardedBy;
import androidx.annotation.Nullable;
import androidx.annotation.RequiresApi;
import androidx.annotation.VisibleForTesting;
import com.google.common.base.Supplier;
import com.google.common.base.Suppliers;
import com.google.common.base.Ticker;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.util.concurrent.AsyncCallable;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.SettableFuture;
import com.google.common.util.concurrent.ThreadFactoryBuilder;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import com.google.fcp.client.TimeSource;
import com.google.fcp.client.confidentialcompute.http.HttpTransport;
import com.google.fcp.client.confidentialcompute.http.HttpUrlConnectionEngine;
import com.google.fcp.client.confidentialcompute.http.UrlConnectionHttpTransport;
import com.google.fcp.client.confidentialcompute.http.UrlConnectionHttpTransportDeps;
import com.google.fcp.client.confidentialcompute.http.httpengine.HttpEngineHttpTransport;
import com.google.fcp.client.confidentialcompute.http.httpengine.HttpEngineHttpTransportDeps;
import com.google.fcp.client.confidentialcompute.internal.cache.RoomResourceCache;
import com.google.fcp.client.confidentialcompute.internal.crypto.TinkConfidentialComputeCrypto;
import com.google.fcp.client.confidentialcompute.internal.encode.AttestationRecordLogger;
import com.google.fcp.client.confidentialcompute.internal.encode.ConfidentialPayloadEncoderImpl;
import com.google.fcp.client.confidentialcompute.internal.encode.SourceIdSeedStore;
import com.google.fcp.client.confidentialcompute.internal.fetch.FcpWorkloadSetFetcher;
import com.google.fcp.client.confidentialcompute.internal.fetch.FcpWorkloadSetFetcherDeps;
import com.google.fcp.client.confidentialcompute.internal.http.ElapsedRealtimeTicker;
import com.google.fcp.client.confidentialcompute.internal.swor.SworTracker;
import com.google.fcp.client.confidentialcompute.internal.upload.FcpConfidentialPayloadUploader;
import com.google.fcp.client.confidentialcompute.internal.upload.FcpConfidentialPayloadUploaderDeps;
import com.google.fcp.client.flags.FcpClientFlags;
import com.google.fcp.client.stabilitymonitor.DiagnosticEvent;
import com.google.fcp.client.stabilitymonitor.StabilityMonitor;
import com.google.intelligence.fcp.confidentialcompute.AccessPolicyEndorsementOptions;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Executor;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Entry point to the unbundled confidential compute client API, providing the three pipeline
 * stages: {@link WorkloadSetFetcher}, {@link ConfidentialPayloadEncoder}, and {@link
 * ConfidentialPayloadUploader}.
 *
 * <p>{@link Builder#build} creates the default implementation of every stage that is not replaced.
 * To replace a stage, pass your own implementation to {@link Builder#setWorkloadSetFetcher}, {@link
 * Builder#setPayloadEncoder} or {@link Builder#setPayloadUploader}. A replacement encoder verifies
 * {@link WorkloadSet#encryptionConfig()} and {@link WorkloadSet#signedEndorsements()} against the
 * endorsement options passed to {@code encode}; a replacement uploader uses {@link
 * WorkloadSet#uploadTokens()}.
 *
 * <p>The caller's data store must only pass fresh data to {@code encode}: records never contributed
 * to that workload set. Either return each record at most once per workload set, or mark records as
 * contributed when they are read and roll that back when the upload fails with {@link
 * UploadAbortedException} (or when nothing is uploaded), as {@code PrivateLogger} does. Any other
 * upload failure may have stored the payload and must count as contributed.
 */
public final class ConfidentialCompute {

  private static final String TAG = "ConfidentialCompute";

  /**
   * Default thread pool for stages and default HTTP transports when {@link Builder#setExecutor} is
   * not set. The default {@link HttpEngineHttpTransport} also uses this pool if the builder's
   * executor is {@code MoreExecutors.directExecutor()}.
   *
   * <p>The threads are daemons, so an idle pool never keeps a JVM from exiting. A cached pool drops
   * idle threads after a minute, so it never needs a shutdown.
   */
  private static final Supplier<ExecutorService> DEFAULT_POOL =
      Suppliers.memoize(() ->
          Executors.newCachedThreadPool(
              new ThreadFactoryBuilder()
                  .setNameFormat("fcp-confidentialcompute-%d")
                  .setDaemon(true)
                  .build()));

  private final WorkloadSetFetcher workloadSetFetcher;
  private final ConfidentialPayloadEncoder payloadEncoder;
  private final ConfidentialPayloadUploader payloadUploader;
  private final Ticker ticker;
  private final TimeSource timeSource;
  private final StabilityMonitor stabilityMonitor;
  @Nullable private final Context context;
  private final Supplier<Executor> stageExecutor;
  private final CallSequencer calls;

  private ConfidentialCompute(
      WorkloadSetFetcher workloadSetFetcher,
      ConfidentialPayloadEncoder payloadEncoder,
      ConfidentialPayloadUploader payloadUploader,
      Ticker ticker,
      TimeSource timeSource,
      StabilityMonitor stabilityMonitor,
      @Nullable Context context,
      Supplier<Executor> stageExecutor,
      CallSequencer calls) {
    this.workloadSetFetcher = workloadSetFetcher;
    this.payloadEncoder = payloadEncoder;
    this.payloadUploader = payloadUploader;
    this.ticker = ticker;
    this.timeSource = timeSource;
    this.stabilityMonitor = stabilityMonitor;
    this.context = context;
    this.stageExecutor = stageExecutor;
    this.calls = calls;
  }

  /** Stage 1: obtains workload sets. */
  public WorkloadSetFetcher workloadSetFetcher() {
    return workloadSetFetcher;
  }

  /** Stage 2: verifies a workload set's encryption config and encodes and encrypts inputs. */
  public ConfidentialPayloadEncoder payloadEncoder() {
    return payloadEncoder;
  }

  /** Stage 3: uploads an encoded payload. */
  public ConfidentialPayloadUploader payloadUploader() {
    return payloadUploader;
  }

  /**
   * The clock the default stages time their diagnostic events with. A caller that logs its own
   * events, such as the private logger connector, uses it too.
   */
  public Ticker ticker() {
    return ticker;
  }

  /** The wall-clock time source used to timestamp diagnostic events. */
  public TimeSource timeSource() {
    return timeSource;
  }

  /**
   * The monitor the default stages log their diagnostic events to. A caller that logs its own
   * events should use it too.
   */
  public StabilityMonitor stabilityMonitor() {
    return stabilityMonitor;
  }

  /**
   * Deletes the downloaded resource cache ({@code fcp_resource_cache.db} and its SQLite sidecar
   * files in the application's cache directory) for the configured {@link Context}.
   *
   * <p>The cache is shared per process for the application context, so clearing it affects any
   * other {@link ConfidentialCompute} instance using that context. Runs even when resource caching
   * is disabled on this instance so a cache left by earlier runs is still removed, and no-ops
   * cheaply without opening SQLite or scanning the cache directory if no cache files exist.
   *
   * <p>Sampling-without-replacement (SWOR) history and the privacy ID seed are intentionally not
   * cleared so differential privacy contribution bounds remain intact. Caller-managed input records
   * and any caches owned by replaced stages or a caller-supplied {@link HttpTransport} are not
   * cleared.
   *
   * <p>Waits for any in-flight default stage call on this instance before deleting on the builder's
   * executor. Cancelling the returned future does not cancel the deletion or unblock subsequent
   * stage calls early. Returns an already-completed future if no {@link Context} was set.
   */
  public ListenableFuture<Void> clearResourceCache() {
    if (context == null) {
      return immediateVoidFuture();
    }
    Context appContext = context;
    return Futures.nonCancellationPropagating(
        calls.submit(() ->
            Futures.submit(
                () -> {
                  RoomResourceCache.clearForContext(appContext);
                  return null;
                },
                stageExecutor.get())));
  }

  /** Creates a new {@link Builder} to construct a {@link ConfidentialCompute} instance. */
  public static Builder builder() {
    return new Builder();
  }

  /** Builder for {@link ConfidentialCompute}. */
  public static final class Builder {

    private HttpTransportProvider httpTransportProvider;
    private String apiKey;
    private ConfidentialComputeCrypto crypto;
    private Executor executor;
    @Nullable private ScheduledExecutorService scheduledExecutor;
    @Nullable private WorkloadSetFetcher workloadSetFetcher;
    @Nullable private ConfidentialPayloadEncoder payloadEncoder;
    @Nullable private ConfidentialPayloadUploader payloadUploader;
    @Nullable private Context context;
    private boolean sworDisabled;
    private StabilityMonitor stabilityMonitor = StabilityMonitor.DEFAULT_STABILITY_MONITOR;
    private Ticker ticker = ElapsedRealtimeTicker.INSTANCE;
    private TimeSource timeSource = TimeSource.REAL_TIME_SOURCE;
    private DeviceAttestationProvider deviceAttestationProvider = DeviceAttestationProvider.NONE;
    private FcpClientFlags flags = FcpClientFlags.DEFAULT;

    private Builder() {
      this(defaultHttpTransportProvider());
    }

    @VisibleForTesting
    Builder(HttpTransportProvider httpTransportProvider) {
      this.httpTransportProvider = checkNotNull(httpTransportProvider);
    }

    /**
     * Sets the API key for backend authentication. Required unless the fetcher and uploader are
     * both replaced.
     */
    @CanIgnoreReturnValue
    public Builder setApiKey(String apiKey) {
      checkNotNull(apiKey, "apiKey must not be null");
      checkArgument(!apiKey.isEmpty(), "apiKey must not be empty");
      this.apiKey = apiKey;
      return this;
    }

    /**
     * Sets the HTTP transport for network calls.
     *
     * <p>Defaults to {@link HttpEngineHttpTransport} on API 34+, and to {@link
     * UrlConnectionHttpTransport} on older API levels or if {@link HttpEngine} is unavailable. Both
     * use the builder's executor, or the default thread pool if none is set; {@link
     * HttpEngineHttpTransport} also uses the default thread pool when given {@code
     * MoreExecutors.directExecutor()}.
     *
     * <p>If {@link HttpTransport#cachesResources()} returns true, the built-in SQLite resource
     * cache is skipped so resources are not stored twice.
     */
    @CanIgnoreReturnValue
    public Builder setHttpTransport(HttpTransport httpTransport) {
      checkNotNull(httpTransport, "httpTransport must not be null");
      this.httpTransportProvider =
          (ignoredContext, ignoredExecutor, ignoredScheduledExecutor, ignoredFlags) ->
              httpTransport;
      return this;
    }

    /**
     * Sets the crypto implementation. Defaults to the pure-Java implementation built on Tink, which
     * matches C++ {@code AttestationTransparencyVerifier} ({@code
     * fcp/client/attestation/attestation_transparency_verifier.cc}) and {@code MessageEncryptor}
     * ({@code fcp/confidentialcompute/crypto.cc}). See the README for its provider requirement on
     * Android API levels below 30.
     */
    @CanIgnoreReturnValue
    public Builder setCrypto(ConfidentialComputeCrypto crypto) {
      this.crypto = checkNotNull(crypto, "crypto must not be null");
      return this;
    }

    /**
     * Sets the executor for the default stages and default HTTP transport. If set to {@code
     * MoreExecutors.directExecutor()}, the default {@link HttpEngineHttpTransport} uses the default
     * thread pool instead.
     *
     * <p>The default stages run one call at a time on any executor. A {@code fetch}, {@code encode}
     * or {@code upload} call starts when the previous call is done. A call doesn't hold a thread
     * while it waits for an HTTP response or for the next server poll (though the default {@link
     * UrlConnectionHttpTransport} blocks a thread for each connection).
     *
     * <p>Defaults to a shared pool of daemon threads, created on first use. Work never runs on the
     * caller's thread. Replacement stages don't run on this executor. The caller still owns an
     * executor it passes in.
     */
    @CanIgnoreReturnValue
    public Builder setExecutor(Executor executor) {
      this.executor = checkNotNull(executor, "executor must not be null");
      return this;
    }

    /**
     * Sets the scheduler used for delayed tasks in the default stages and default {@link
     * HttpEngineHttpTransport} timeouts, such as waiting between long-running operation polls.
     *
     * <p>Defaults to a shared single-thread daemon timer, created on first use. The timer only
     * completes a future; stage work still runs on the builder's executor. The caller still owns a
     * scheduler it passes in.
     */
    @CanIgnoreReturnValue
    public Builder setScheduledExecutor(ScheduledExecutorService scheduledExecutor) {
      this.scheduledExecutor =
          checkNotNull(scheduledExecutor, "scheduledExecutor must not be null");
      return this;
    }

    /**
     * Sets the Android context. The client uses it for app-private files, including the SQLite
     * resource cache when {@link HttpTransport#cachesResources()} is false. Keeps only the
     * application context. Required.
     */
    @CanIgnoreReturnValue
    public Builder setContext(Context context) {
      this.context = checkNotNull(context, "context must not be null").getApplicationContext();
      return this;
    }

    /**
     * Turns off sampling without replacement (SWOR) in the default fetcher and uploader. SWOR is on
     * by default: the fetcher does not request workload sets uploaded to within their SWOR period,
     * and the uploader records each upload time. Replaced stages are not affected.
     */
    @CanIgnoreReturnValue
    public Builder disableSwor() {
      this.sworDisabled = true;
      return this;
    }

    /**
     * Sets the monitor that receives the diagnostic events of the default stages (see {@link
     * DiagnosticEvent}). Defaults to {@link StabilityMonitor#DEFAULT_STABILITY_MONITOR}, which logs
     * them to logcat at verbose level. Replaced stages log nothing unless they do so themselves.
     */
    @CanIgnoreReturnValue
    public Builder setStabilityMonitor(StabilityMonitor stabilityMonitor) {
      this.stabilityMonitor = checkNotNull(stabilityMonitor, "stabilityMonitor must not be null");
      return this;
    }

    /**
     * Sets the clock that diagnostic event durations are measured with. Defaults to {@code
     * SystemClock.elapsedRealtimeNanos()}, which keeps counting while the device sleeps. For tests.
     */
    @CanIgnoreReturnValue
    public Builder setTicker(Ticker ticker) {
      this.ticker = checkNotNull(ticker, "ticker must not be null");
      return this;
    }

    /**
     * Sets the wall clock. It is used for event timestamps, SWOR periods, and cache expiry. For
     * tests.
     */
    @CanIgnoreReturnValue
    public Builder setTimeSource(TimeSource timeSource) {
      this.timeSource = checkNotNull(timeSource, "timeSource must not be null");
      return this;
    }

    /**
     * Sets the provider of the device attestation measurement sent with the task assignment
     * request. Used by the default fetcher only. Defaults to {@link
     * DeviceAttestationProvider#NONE}.
     */
    @CanIgnoreReturnValue
    public Builder setDeviceAttestationProvider(
        DeviceAttestationProvider deviceAttestationProvider) {
      this.deviceAttestationProvider =
          checkNotNull(deviceAttestationProvider, "deviceAttestationProvider must not be null");
      return this;
    }

    /**
     * Sets the flags for the default fetcher and uploader: server URL, timeouts for the default
     * HTTP transport ({@link FcpClientFlags#httpRequestTimeout()} for {@link
     * HttpEngineHttpTransport} on API 34+, {@link FcpClientFlags#httpConnectTimeout()} and {@link
     * FcpClientFlags#httpReadTimeout()} for {@link UrlConnectionHttpTransport}), and resource cache
     * size. Custom transports manage their own timeouts. The cache size is ignored when {@link
     * HttpTransport#cachesResources()} is true. Defaults to {@link FcpClientFlags#DEFAULT}.
     *
     * <p>The flags are read once, in {@link #build()}. Changing them later does not affect an
     * instance that is already built.
     */
    @CanIgnoreReturnValue
    public Builder setFlags(FcpClientFlags flags) {
      this.flags = checkNotNull(flags, "flags must not be null");
      return this;
    }

    /**
     * Replaces the default fetcher. The replacement must follow the {@link WorkloadSetFetcher}
     * contract: return quickly, do blocking work on a thread of its own choosing, and report
     * failures through the returned future.
     */
    @CanIgnoreReturnValue
    public Builder setWorkloadSetFetcher(WorkloadSetFetcher workloadSetFetcher) {
      this.workloadSetFetcher =
          checkNotNull(workloadSetFetcher, "workloadSetFetcher must not be null");
      return this;
    }

    /**
     * Replaces the default encoder. The replacement must follow the {@link
     * ConfidentialPayloadEncoder} contract: verify {@link WorkloadSet#encryptionConfig()} and
     * {@link WorkloadSet#signedEndorsements()} against the endorsement options passed to {@code
     * encode} and encrypt to the verified key.
     */
    @CanIgnoreReturnValue
    public Builder setPayloadEncoder(ConfidentialPayloadEncoder payloadEncoder) {
      this.payloadEncoder = checkNotNull(payloadEncoder, "payloadEncoder must not be null");
      return this;
    }

    /**
     * Replaces the default uploader. The replacement must follow the {@link
     * ConfidentialPayloadUploader} contract and upload to {@link WorkloadSet#uploadTokens()}.
     */
    @CanIgnoreReturnValue
    public Builder setPayloadUploader(ConfidentialPayloadUploader payloadUploader) {
      this.payloadUploader = checkNotNull(payloadUploader, "payloadUploader must not be null");
      return this;
    }

    /**
     * Builds the {@link ConfidentialCompute} instance, creating a default for each stage that was
     * not replaced. The flags are read here.
     *
     * @throws IllegalStateException if a default stage is missing a setting it needs. The fetcher
     *     and uploader need {@code apiKey}. The encoder and fetcher need {@code context}. The
     *     uploader also needs {@code context} unless SWOR is disabled.
     */
    public ConfidentialCompute build() {
      // Shared by the default stages and created only if one of them is built.
      Supplier<Executor> stageExecutor = Suppliers.memoize(this::createStageExecutor);
      Supplier<ConfidentialComputeCrypto> stageCrypto =
          Suppliers.memoize(() -> crypto != null ? crypto : new TinkConfidentialComputeCrypto());
      Supplier<SworTracker> sworTracker = Suppliers.memoize(this::createSworTracker);
      @Nullable HttpTransport stageTransport = null;
      if (workloadSetFetcher == null || payloadUploader == null) {
        checkState(
            apiKey != null, "apiKey is required unless the fetcher and uploader are replaced");
        stageTransport = httpTransportProvider.get(context, executor, scheduledExecutor, flags);
      }
      // Shared by the default stages, so that one call of any of them runs at a time.
      CallSequencer calls = new CallSequencer();
      return new ConfidentialCompute(
          workloadSetFetcher != null
              ? workloadSetFetcher
              : createFetcher(checkNotNull(stageTransport), stageExecutor, sworTracker, calls),
          payloadEncoder != null
              ? payloadEncoder
              : createEncoder(stageExecutor.get(), stageCrypto.get(), calls),
          payloadUploader != null
              ? payloadUploader
              : createUploader(checkNotNull(stageTransport), stageExecutor, sworTracker, calls),
          ticker,
          timeSource,
          stabilityMonitor,
          context,
          stageExecutor,
          calls);
    }

    private WorkloadSetFetcher createFetcher(
        HttpTransport stageTransport,
        Supplier<Executor> stageExecutor,
        Supplier<SworTracker> sworTracker,
        CallSequencer calls) {
      checkState(context != null, "context is required unless the fetcher is replaced");
      long maxResourceCacheSizeBytes = flags.maxResourceCacheSizeBytes();
      WorkloadSetFetcher fetcher =
          new FcpWorkloadSetFetcher(
              FcpWorkloadSetFetcherDeps.builder()
                  .setServerUrl(flags.serverUrl())
                  .setApiKey(apiKey)
                  .setHttpTransport(stageTransport)
                  .setResourceCache(
                      maxResourceCacheSizeBytes > 0 && !stageTransport.cachesResources()
                          ? RoomResourceCache.forContext(
                              context, timeSource, maxResourceCacheSizeBytes)
                          : null)
                  .setSworTracker(sworTracker.get())
                  .setStabilityMonitor(stabilityMonitor)
                  .setTicker(ticker)
                  .setTimeSource(timeSource)
                  .setDeviceAttestationProvider(deviceAttestationProvider)
                  .setExecutor(stageExecutor.get())
                  .setScheduledExecutor(scheduledExecutor)
                  .build());
      return logSourceName -> calls.submit(() -> fetcher.fetch(logSourceName));
    }

    private ConfidentialPayloadEncoder createEncoder(
        Executor stageExecutor, ConfidentialComputeCrypto stageCrypto, CallSequencer calls) {
      checkState(context != null, "context is required unless the payload encoder is replaced");
      ConfidentialPayloadEncoder encoder =
          new ConfidentialPayloadEncoderImpl(
              stageCrypto,
              AttestationRecordLogger.LOGCAT,
              SourceIdSeedStore.forContext(context),
              stabilityMonitor,
              ticker,
              timeSource,
              stageExecutor);
      return new SequencedPayloadEncoder(encoder, stageExecutor, calls);
    }

    private ConfidentialPayloadUploader createUploader(
        HttpTransport stageTransport,
        Supplier<Executor> stageExecutor,
        Supplier<SworTracker> sworTracker,
        CallSequencer calls) {
      ConfidentialPayloadUploader uploader =
          new FcpConfidentialPayloadUploader(
              FcpConfidentialPayloadUploaderDeps.builder()
                  .setApiKey(apiKey)
                  .setHttpTransport(stageTransport)
                  .setSworTracker(sworTracker.get())
                  .setStabilityMonitor(stabilityMonitor)
                  .setTicker(ticker)
                  .setTimeSource(timeSource)
                  .setExecutor(stageExecutor.get())
                  .build());
      return (workloadSet, payload) -> calls.submit(() -> uploader.upload(workloadSet, payload));
    }

    /**
     * Returns the executor the default stages share. It runs one task at a time, so the stages
     * behave the same on a pool as on a single thread. {@link CallSequencer} keeps the steps of two
     * calls from interleaving.
     */
    private Executor createStageExecutor() {
      return newSequentialExecutor(executor != null ? executor : DEFAULT_POOL.get());
    }

    private SworTracker createSworTracker() {
      if (sworDisabled) {
        return SworTracker.DISABLED;
      }
      checkState(
          context != null,
          "context is required unless the fetcher and uploader are replaced or disableSwor() is"
              + " called");
      return SworTracker.forContext(context, timeSource);
    }
  }

  private static HttpTransportProvider defaultHttpTransportProvider() {
    UrlConnectionHttpTransportProvider urlConnectionProvider =
        new UrlConnectionHttpTransportProvider(HttpUrlConnectionEngine.DEFAULT);
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
      return new Api34HttpTransportProvider(
          Api34DefaultHttpEngine::tryGetEngine, urlConnectionProvider);
    }
    return urlConnectionProvider;
  }

  private static Duration validatedRequestTimeout(FcpClientFlags flags) {
    Duration requestTimeout = flags.httpRequestTimeout();
    checkNotNull(requestTimeout, "httpRequestTimeout must not be null");
    checkArgument(
        requestTimeout.compareTo(Duration.ofMillis(1)) >= 0,
        "httpRequestTimeout (%s) must be at least 1 ms",
        requestTimeout);
    return requestTimeout;
  }

  @VisibleForTesting
  interface HttpTransportProvider {
    HttpTransport get(
        @Nullable Context context,
        @Nullable Executor executor,
        @Nullable ScheduledExecutorService scheduledExecutor,
        FcpClientFlags flags);
  }

  @VisibleForTesting
  static final class UrlConnectionHttpTransportProvider implements HttpTransportProvider {
    private final HttpUrlConnectionEngine engine;

    UrlConnectionHttpTransportProvider(HttpUrlConnectionEngine engine) {
      this.engine = checkNotNull(engine);
    }

    @Override
    public HttpTransport get(
        @Nullable Context context,
        @Nullable Executor executor,
        @Nullable ScheduledExecutorService scheduledExecutor,
        FcpClientFlags flags) {
      var unused = validatedRequestTimeout(flags);
      Executor transportExecutor = executor != null ? executor : DEFAULT_POOL.get();
      return new UrlConnectionHttpTransport(
          UrlConnectionHttpTransportDeps.builder()
              .setEngine(engine)
              .setExecutor(transportExecutor)
              .setConnectTimeout(flags.httpConnectTimeout())
              .setReadTimeout(flags.httpReadTimeout())
              .build());
    }
  }

  @RequiresApi(Build.VERSION_CODES.UPSIDE_DOWN_CAKE)
  @VisibleForTesting
  static final class Api34HttpTransportProvider implements HttpTransportProvider {
    private final Api34HttpEngineProvider engineProvider;
    private final UrlConnectionHttpTransportProvider fallback;

    Api34HttpTransportProvider(Api34HttpEngineProvider engineProvider) {
      this(engineProvider, new UrlConnectionHttpTransportProvider(HttpUrlConnectionEngine.DEFAULT));
    }

    Api34HttpTransportProvider(
        Api34HttpEngineProvider engineProvider, UrlConnectionHttpTransportProvider fallback) {
      this.engineProvider = checkNotNull(engineProvider);
      this.fallback = checkNotNull(fallback);
    }

    @Override
    public HttpTransport get(
        @Nullable Context context,
        @Nullable Executor executor,
        @Nullable ScheduledExecutorService scheduledExecutor,
        FcpClientFlags flags) {
      if (context == null) {
        return fallback.get(/* context= */ null, executor, scheduledExecutor, flags);
      }
      Duration requestTimeout = validatedRequestTimeout(flags);
      Context appContext = context;
      Executor callbackExecutor = httpEngineCallbackExecutor(executor);
      @Nullable ScheduledExecutorService timeoutExecutor = scheduledExecutor;
      Duration connectTimeout = flags.httpConnectTimeout();
      Duration readTimeout = flags.httpReadTimeout();
      Executor transportExecutor = executor != null ? executor : DEFAULT_POOL.get();
      // Defer HttpEngine initialization to the first request so build() does not load native
      // networking libraries on the caller's thread.
      Supplier<HttpTransport> delegate =
          Suppliers.memoize(() -> {
            HttpEngine engine = engineProvider.tryGetEngine(appContext);
            if (engine != null) {
              return new HttpEngineHttpTransport(
                  HttpEngineHttpTransportDeps.builder()
                      .setEngine(engine)
                      .setCallbackExecutor(callbackExecutor)
                      .setTimeoutExecutor(timeoutExecutor)
                      .setRequestTimeout(requestTimeout)
                      .build());
            }
            return new UrlConnectionHttpTransport(
                UrlConnectionHttpTransportDeps.builder()
                    .setEngine(fallback.engine)
                    .setExecutor(transportExecutor)
                    .setConnectTimeout(connectTimeout)
                    .setReadTimeout(readTimeout)
                    .build());
          });
      return request -> delegate.get().execute(request);
    }
  }

  @VisibleForTesting
  static Executor httpEngineCallbackExecutor(@Nullable Executor executor) {
    return executor != null && !directExecutor().equals(executor) ? executor : DEFAULT_POOL.get();
  }

  @VisibleForTesting
  interface Api34HttpEngineProvider {
    @RequiresApi(Build.VERSION_CODES.UPSIDE_DOWN_CAKE)
    @Nullable
    HttpEngine tryGetEngine(Context context);
  }

  @RequiresApi(Build.VERSION_CODES.UPSIDE_DOWN_CAKE)
  private static final class Api34DefaultHttpEngine {
    // Not final, because building the engine needs the Context passed to tryGetEngine().
    @SuppressWarnings("NonFinalStaticField")
    @GuardedBy("Api34DefaultHttpEngine.class")
    @Nullable
    private static HttpEngine instance;

    @Nullable
    static synchronized HttpEngine tryGetEngine(Context context) {
      if (instance == null) {
        try {
          instance = new HttpEngine.Builder(context).build();
        } catch (RuntimeException | LinkageError | AssertionError e) {
          // HttpEngine.Builder#build() throws under Robolectric: LinkageError without native
          // Cronet, or AssertionError from ContextUtils on later test Applications. Fall back to
          // HttpURLConnection.
          Log.w(TAG, "Falling back to UrlConnectionHttpTransport", e);
          return null;
        }
      }
      return instance;
    }
  }

  /**
   * Runs the calls of the default stages one at a time, in order.
   *
   * <p>A fetch or upload is a chain of steps that gives up its thread while it waits for the
   * network. The sequential executor alone would let the steps of two calls interleave. That would
   * break the diagnostic events, which count the bytes the stage's HTTP client moved during a call.
   *
   * <p>Each call chains on the previous call's completion future without propagating cancellation
   * backwards, so cancelling a waiting call drops it without affecting earlier calls, and
   * cancelling the running call cancels its future and unblocks the next call.
   */
  @VisibleForTesting
  static final class CallSequencer {
    private final AtomicReference<ListenableFuture<Void>> tail =
        new AtomicReference<>(immediateVoidFuture());

    /**
     * Returns a future for the result of {@code call}. The call starts once every earlier call is
     * done. Cancelling the future cancels the call, or drops it right away if it hasn't started.
     */
    <T> ListenableFuture<T> submit(AsyncCallable<T> call) {
      SettableFuture<Void> done = SettableFuture.create();
      ListenableFuture<Void> prev = tail.getAndSet(done);
      ListenableFuture<T> result =
          Futures.transformAsync(
              Futures.nonCancellationPropagating(prev), unused -> call.call(), directExecutor());
      result.addListener(
          () -> {
            // Link done to prev so a cancelled waiting call still waits for earlier calls before
            // starting later ones, and so long runs of cancelled calls unwind without recursion.
            done.setFuture(prev);
            if (done.isDone()) {
              tail.compareAndSet(done, immediateVoidFuture());
            } else {
              done.addListener(
                  () -> tail.compareAndSet(done, immediateVoidFuture()), directExecutor());
            }
          },
          directExecutor());
      return result;
    }
  }

  /**
   * Sequences default encoder calls through {@link CallSequencer} and closes caller cursors if a
   * cursor encode is cancelled while waiting behind an earlier stage call.
   */
  private static final class SequencedPayloadEncoder implements ConfidentialPayloadEncoder {
    private final ConfidentialPayloadEncoder delegate;
    private final Executor stageExecutor;
    private final CallSequencer calls;

    SequencedPayloadEncoder(
        ConfidentialPayloadEncoder delegate, Executor stageExecutor, CallSequencer calls) {
      this.delegate = delegate;
      this.stageExecutor = stageExecutor;
      this.calls = calls;
    }

    @Override
    public ListenableFuture<EncodedPayload> encode(
        WorkloadSet workloadSet,
        AccessPolicyEndorsementOptions endorsementOptions,
        List<? extends TimestampedInput> inputs) {
      return calls.submit(() -> delegate.encode(workloadSet, endorsementOptions, inputs));
    }

    @Override
    public ListenableFuture<EncodedPayload> encode(
        WorkloadSet workloadSet, AccessPolicyEndorsementOptions endorsementOptions, Cursor rows) {
      checkNotNull(workloadSet);
      checkNotNull(endorsementOptions);
      ImmutableList<Cursor> cursors = ImmutableList.of(rows);
      return submitCursorEncode(
          cursors, () -> delegate.encode(workloadSet, endorsementOptions, rows));
    }

    @Override
    public ListenableFuture<EncodedPayload> encode(
        WorkloadSet workloadSet,
        AccessPolicyEndorsementOptions endorsementOptions,
        Map<String, ? extends Cursor> rowsByQuery) {
      checkNotNull(workloadSet);
      checkNotNull(endorsementOptions);
      ImmutableMap<String, Cursor> snapshot = ImmutableMap.copyOf(rowsByQuery);
      return submitCursorEncode(
          snapshot.values().asList(),
          () -> delegate.encode(workloadSet, endorsementOptions, snapshot));
    }

    private ListenableFuture<EncodedPayload> submitCursorEncode(
        ImmutableList<Cursor> cursors, AsyncCallable<EncodedPayload> call) {
      AtomicBoolean handedOff = new AtomicBoolean();
      ListenableFuture<EncodedPayload> future =
          calls.submit(() -> {
            if (!handedOff.compareAndSet(false, true)) {
              return immediateCancelledFuture();
            }
            return call.call();
          });
      // If cancelled while queued behind an earlier stage call, delegate.encode() never runs, so
      // close the cursors here on the stage executor instead.
      future.addListener(
          () -> {
            if (handedOff.compareAndSet(false, true)) {
              Runnable closeAll = () -> closeAllCursors(cursors);
              try {
                stageExecutor.execute(closeAll);
              } catch (RejectedExecutionException e) {
                closeAll.run();
              }
            }
          },
          directExecutor());
      return future;
    }

    private static void closeAllCursors(ImmutableList<Cursor> cursors) {
      RuntimeException failure = null;
      for (int i = 0; i < cursors.size(); i++) {
        try {
          cursors.get(i).close();
        } catch (RuntimeException e) {
          if (failure == null) {
            failure = e;
          } else {
            failure.addSuppressed(e);
          }
        }
      }
      if (failure != null) {
        throw failure;
      }
    }
  }
}
