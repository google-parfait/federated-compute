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
package com.google.fcp.client.confidentialcompute.internal.fetch;

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkNotNull;
import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.util.concurrent.Futures.immediateFailedFuture;
import static com.google.common.util.concurrent.Futures.immediateFuture;
import static com.google.common.util.concurrent.Futures.immediateVoidFuture;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static java.util.concurrent.TimeUnit.MINUTES;

import androidx.annotation.Nullable;
import com.google.auto.value.AutoValue;
import com.google.common.base.Supplier;
import com.google.common.base.Suppliers;
import com.google.common.base.Ticker;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.flogger.GoogleLogger;
import com.google.common.util.concurrent.AsyncCallable;
import com.google.common.util.concurrent.AsyncFunction;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.ThreadFactoryBuilder;
import com.google.fcp.client.TimeSource;
import com.google.fcp.client.confidentialcompute.DeviceAttestationProvider;
import com.google.fcp.client.confidentialcompute.LegacyFcpCompat;
import com.google.fcp.client.confidentialcompute.LegacyFcpCompat.OutputVectorDataType;
import com.google.fcp.client.confidentialcompute.LegacyFcpCompat.OutputVectorSpec;
import com.google.fcp.client.confidentialcompute.PrivacyIdSpec;
import com.google.fcp.client.confidentialcompute.UploadTokens;
import com.google.fcp.client.confidentialcompute.WorkloadSet;
import com.google.fcp.client.confidentialcompute.WorkloadSetFetcher;
import com.google.fcp.client.confidentialcompute.WorkloadSetSelectorSpec;
import com.google.fcp.client.confidentialcompute.internal.http.FcpHttpClient;
import com.google.fcp.client.confidentialcompute.internal.http.NetworkPhase;
import com.google.fcp.client.confidentialcompute.internal.http.UriEncoding;
import com.google.fcp.client.confidentialcompute.internal.swor.SworTracker;
import com.google.fcp.client.stabilitymonitor.DiagnosticEvent;
import com.google.fcp.client.stabilitymonitor.DiagnosticEvent.Kind;
import com.google.fcp.client.stabilitymonitor.StabilityMonitor;
import com.google.intelligence.fcp.client.ProdDiagCode;
import com.google.internal.federated.plan.ClientOnlyPlan;
import com.google.internal.federated.plan.DataType;
import com.google.internal.federated.plan.EligibilityPolicyEvalSpec;
import com.google.internal.federated.plan.ExampleQuerySpec;
import com.google.internal.federated.plan.PopulationEligibilitySpec;
import com.google.internal.federated.plan.PopulationEligibilitySpec.TaskInfo;
import com.google.internal.federated.plan.PopulationEligibilitySpec.TaskInfo.TaskAssignmentMode;
import com.google.internal.federatedcompute.v1.AttestationMeasurement;
import com.google.internal.federatedcompute.v1.ByteStreamResource;
import com.google.internal.federatedcompute.v1.ClientVersion;
import com.google.internal.federatedcompute.v1.EligibilityEvalTask;
import com.google.internal.federatedcompute.v1.EligibilityEvalTaskCapabilities;
import com.google.internal.federatedcompute.v1.EligibilityEvalTaskRequest;
import com.google.internal.federatedcompute.v1.EligibilityEvalTaskResponse;
import com.google.internal.federatedcompute.v1.ForwardingInfo;
import com.google.internal.federatedcompute.v1.PerformMultipleTaskAssignmentsRequest;
import com.google.internal.federatedcompute.v1.PerformMultipleTaskAssignmentsResponse;
import com.google.internal.federatedcompute.v1.ReportEligibilityEvalTaskResultRequest;
import com.google.internal.federatedcompute.v1.Resource;
import com.google.internal.federatedcompute.v1.ResourceCapabilities;
import com.google.internal.federatedcompute.v1.ResourceCompressionFormat;
import com.google.internal.federatedcompute.v1.StartConfidentialAggregationDataUploadRequest;
import com.google.internal.federatedcompute.v1.StartConfidentialAggregationDataUploadResponse;
import com.google.internal.federatedcompute.v1.TaskAssignment;
import com.google.longrunning.Operation;
import com.google.protobuf.ByteString;
import com.google.protobuf.ExtensionRegistryLite;
import com.google.rpc.Code;
import java.io.IOException;
import java.security.SecureRandom;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.CancellationException;
import java.util.concurrent.Executor;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledThreadPoolExecutor;
import java.util.concurrent.TimeoutException;

/**
 * {@link WorkloadSetFetcher} implementation over the FCP HTTP protocol, corresponding to {@code
 * HttpFederatedProtocol} ({@code fcp/client/http/http_federated_protocol.cc}) and the check-in flow
 * in {@code fcp/client/fl_runner.cc}.
 *
 * <p>Checks in via {@code EligibilityEvalCheckin}, extracts the {@code
 * TASK_ASSIGNMENT_MODE_MULTIPLE} tasks from the returned {@link PopulationEligibilitySpec}, reports
 * the eligibility eval result when policies are present, requests assignments via {@code
 * PerformMultipleTaskAssignments}, and for each assigned task starts a confidential aggregation
 * upload session ({@code StartConfidentialAggregationDataUpload}) and downloads its encryption
 * config. (Unlike C++ {@code HttpFederatedProtocol}, which opens the upload session during {@code
 * ReportCompleted}, this fetcher opens it during {@link #fetch} so each returned {@link
 * WorkloadSet} carries upload tokens.) The fetcher does not verify the encryption config; the
 * encoder does, as C++ {@code HttpFederatedProtocol::UploadResult} does.
 *
 * <p>Tasks within their SWOR period according to {@link FcpWorkloadSetFetcherDeps#sworTracker()}
 * are left out of the task assignment request.
 *
 * <p>The task assignment request carries the measurement from {@link
 * FcpWorkloadSetFetcherDeps#deviceAttestationProvider()}, obtained once per fetch when tasks
 * remain.
 *
 * <p>Check-in and assignment {@link DiagnosticEvent}s go to {@link
 * FcpWorkloadSetFetcherDeps#stabilityMonitor()}.
 *
 * <p>A check-in rejection ({@code rejection_info}) or a spec with no multiple-assignment tasks
 * resolves to an empty list. Transport errors or malformed responses before per-task resolution
 * fail the returned future with {@link IOException}. Per-task I/O or timeout failures skip only
 * that workload set (sending a best-effort {@code AbortConfidentialAggregation} if a session was
 * already opened). Tasks whose {@code ExampleQuerySpec.privacy_id_config} sets a {@code
 * windowing_schedule} are skipped before opening an upload session. Server retry windows are
 * ignored; scheduling is managed by the caller.
 *
 * <p>A fetch is a chain of futures. Its steps run one after another on {@link
 * FcpWorkloadSetFetcherDeps#executor()}. No thread is held while a request is in flight or between
 * operation polls. Cancelling the returned future cancels the current request and stops the chain.
 */
public final class FcpWorkloadSetFetcher implements WorkloadSetFetcher {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  private static final int MAX_LRO_POLL_ATTEMPTS = 30;

  /**
   * The client version reported at check-in and task assignment. The server maps it to the {@code
   * android_unbundled} runtime. It carries no app or library version.
   */
  public static final String CLIENT_VERSION = "android_unbundled";

  private static final SecureRandom SECURE_RANDOM = new SecureRandom();

  /**
   * Default timer for delays between operation polls when {@link
   * FcpWorkloadSetFetcherDeps#scheduledExecutor()} is null. Its single daemon thread only completes
   * a future. The next poll runs on the fetcher's executor. The thread exits after a minute of no
   * work, so the timer never needs a shutdown.
   */
  private static final Supplier<ScheduledExecutorService> POLL_TIMER =
      Suppliers.memoize(() -> {
        ScheduledThreadPoolExecutor timer =
            new ScheduledThreadPoolExecutor(
                1,
                new ThreadFactoryBuilder()
                    .setNameFormat("fcp-confidentialcompute-poll-timer")
                    .setDaemon(true)
                    .build());
        timer.setKeepAliveTime(1, MINUTES);
        timer.allowCoreThreadTimeOut(true);
        timer.setRemoveOnCancelPolicy(true);
        return timer;
      });

  private final String serverUrl;
  private final FcpHttpClient httpClient;
  private final ImmutableMap<String, String> requestHeaders;
  private final Executor executor;
  @Nullable private final ScheduledExecutorService scheduledExecutor;

  private final Duration pollingInterval;
  private final SworTracker sworTracker;
  private final StabilityMonitor stabilityMonitor;
  private final Ticker ticker;
  private final TimeSource timeSource;
  private final DeviceAttestationProvider deviceAttestationProvider;

  /**
   * Creates a fetcher that talks to deps.serverUrl() through deps.httpTransport() and runs the
   * steps of each fetch on deps.executor().
   */
  public FcpWorkloadSetFetcher(FcpWorkloadSetFetcherDeps deps) {
    this.serverUrl = stripTrailingSlash(deps.serverUrl());
    checkArgument(!this.serverUrl.isEmpty(), "serverUrl must not be empty");
    this.httpClient =
        new FcpHttpClient(deps.httpTransport(), deps.executor(), deps.resourceCache());
    Map<String, String> mergedHeaders = new HashMap<>(deps.requestHeaders());
    FcpHttpClient.putHeader(mergedHeaders, "x-goog-api-key", deps.apiKey());
    this.requestHeaders = ImmutableMap.copyOf(mergedHeaders);
    this.executor = deps.executor();
    this.scheduledExecutor = deps.scheduledExecutor();
    checkArgument(
        !deps.pollingInterval().isNegative(),
        "pollingInterval must not be negative: %s",
        deps.pollingInterval());
    this.pollingInterval = deps.pollingInterval();
    this.sworTracker = deps.sworTracker();
    this.stabilityMonitor = deps.stabilityMonitor();
    this.ticker = deps.ticker();
    this.timeSource = deps.timeSource();
    this.deviceAttestationProvider = deps.deviceAttestationProvider();
  }

  /**
   * Resource capabilities advertised on check-in and task assignment requests (see {@code
   * PerformEligibilityEvalTaskRequest} and {@code
   * PerformMultipleTaskAssignmentsAndReportEligibilityEvalResult} in {@code
   * fcp/client/http/http_federated_protocol.cc}).
   */
  private static ResourceCapabilities createResourceCapabilities() {
    return ResourceCapabilities.newBuilder()
        .addSupportedCompressionFormats(ResourceCompressionFormat.RESOURCE_COMPRESSION_FORMAT_GZIP)
        .setSupportsConfidentialAggregation(true)
        .setSupportsAttestationTransparencyVerifier(true)
        .build();
  }

  @Override
  public ListenableFuture<ImmutableList<WorkloadSet>> fetch(String privateLogSourceName) {
    // Futures.submitAsync throws if the executor is shut down; report that like any other failure.
    try {
      return Futures.submitAsync(() -> startFetch(privateLogSourceName), executor);
    } catch (RejectedExecutionException e) {
      return immediateFailedFuture(e);
    }
  }

  private ListenableFuture<ImmutableList<WorkloadSet>> startFetch(String privateLogSourceName) {
    logger.atFine().log("Starting workloadSet resolution for source: %s", privateLogSourceName);
    long fetchId = newFetchId();

    logDiagnosticEvent(
        DiagnosticEvent.builder(Kind.CHECKIN_STARTED), privateLogSourceName, fetchId);
    NetworkPhase checkin = NetworkPhase.start(httpClient, ticker);
    ListenableFuture<Optional<CheckIn>> checkInFuture =
        catchingIoOrRuntime(
            () -> checkIn(privateLogSourceName, fetchId, checkin),
            e -> {
              logDiagnosticEvent(
                  checkin.event(Kind.CHECKIN_ERROR).setError(e), privateLogSourceName, fetchId);
              return immediateFailedFuture(e);
            });
    return Futures.transformAsync(
        checkInFuture,
        checkIn -> {
          if (!checkIn.isPresent()) {
            return immediateFuture(ImmutableList.of());
          }
          logDiagnosticEvent(checkin.event(Kind.CHECKIN_COMPLETED), privateLogSourceName, fetchId);
          return reportAndAssign(privateLogSourceName, fetchId, checkIn.get());
        },
        executor);
  }

  /** Returns a random positive fetch id; 0 means no fetch id. */
  private static long newFetchId() {
    long fetchId = 0;
    while (fetchId == 0) {
      fetchId = SECURE_RANDOM.nextLong() & Long.MAX_VALUE;
    }
    return fetchId;
  }

  /**
   * Requests the eligibility eval task and parses its spec. The result is empty when the server
   * rejects the check-in.
   */
  private ListenableFuture<Optional<CheckIn>> checkIn(
      String privateLogSourceName, long fetchId, NetworkPhase checkin) {
    // Step 1: Request EligibilityEvalTask from server
    return Futures.transformAsync(
        requestEligibilityEvalTask(privateLogSourceName),
        eetResponse -> {
          switch (eetResponse.getResultCase()) {
            case REJECTION_INFO -> {
              // Matches Rejection in HttpFederatedProtocol::HandleEligibilityEvalTaskResponse.
              logger.atFine().log("EET check-in rejected for source: %s", privateLogSourceName);
              logDiagnosticEvent(
                  checkin.event(Kind.CHECKIN_REJECTED), privateLogSourceName, fetchId);
              return immediateFuture(Optional.empty());
            }
            case NO_ELIGIBILITY_EVAL_CONFIGURED ->
                // Multiple task assignment requires a PopulationEligibilitySpec listing the task
                // names (in C++ fl_runner.cc, NO_ELIGIBILITY_EVAL_CONFIGURED only supports
                // single-task Checkin).
                throw new IOException(
                    "Server returned no_eligibility_eval_configured for population "
                        + privateLogSourceName
                        + "; multiple task assignment requires a population eligibility spec"
                        + " listing the tasks");
            case RESULT_NOT_SET ->
                // Matches the default branch in
                // HttpFederatedProtocol::HandleEligibilityEvalTaskResponse.
                throw new IOException(
                    "EligibilityEvalTaskResponse has no result set for population "
                        + privateLogSourceName);
            case ELIGIBILITY_EVAL_TASK -> {}
          }
          logDiagnosticEvent(checkin.event(Kind.CHECKIN_RECEIVED), privateLogSourceName, fetchId);

          String taskAssignPrefix =
              resolveForwardingPrefix(serverUrl, eetResponse.getTaskAssignmentForwardingInfo());

          // Step 2: Parse the EligibilityEvalTask spec
          return Futures.transform(
              parseEligibilityEvalSpec(eetResponse.getEligibilityEvalTask(), privateLogSourceName),
              parsedSpec -> Optional.of(CheckIn.create(eetResponse, taskAssignPrefix, parsedSpec)),
              directExecutor());
        },
        executor);
  }

  /** Reports the eligibility eval result if the spec has policies, then requests assignments. */
  private ListenableFuture<ImmutableList<WorkloadSet>> reportAndAssign(
      String privateLogSourceName, long fetchId, CheckIn checkIn) {
    EligibilityEvalTaskResponse eetResponse = checkIn.eetResponse();
    ParsedEligibilitySpec parsedSpec = checkIn.parsedSpec();
    String checkInSession = eetResponse.getSessionId();
    Map<String, String> taskAssignHeaders = new HashMap<>(this.requestHeaders);
    FcpHttpClient.putAllHeaders(
        taskAssignHeaders,
        eetResponse.getTaskAssignmentForwardingInfo().getExtraRequestHeadersMap());
    // Match C++ HttpFederatedProtocol::HandleEligibilityEvalTaskResponse, which enables
    // ReportEligibilityEvalTaskResult only when population_eligibility_spec.eligibility_policies
    // is non-empty.
    ListenableFuture<Void> reported =
        parsedSpec.hasEligibilityPolicies()
            ? reportEetResult(privateLogSourceName, checkInSession, fetchId)
            : immediateVoidFuture();
    return Futures.transformAsync(
        reported,
        unused -> {
          if (parsedSpec.multipleAssignmentTaskNames().isEmpty()) {
            logger.atFine().log(
                "No multiple-assignment tasks in spec for source: %s", privateLogSourceName);
            return immediateFuture(ImmutableList.of());
          }

          // Step 3: Perform multiple task assignment
          return Futures.transform(
              assignAndResolveWorkloadSets(
                  privateLogSourceName,
                  fetchId,
                  checkInSession,
                  checkIn.taskAssignPrefix(),
                  taskAssignHeaders,
                  parsedSpec),
              resolvedWorkloadSets -> {
                logger.atFine().log(
                    "Resolved %d workloadSets for source: %s",
                    resolvedWorkloadSets.size(), privateLogSourceName);
                return resolvedWorkloadSets;
              },
              executor);
        },
        executor);
  }

  /**
   * The {@code try { ... } catch (IOException | RuntimeException e)} of a future chain. Runs {@code
   * body} on the calling thread. If it throws one of these, or its future fails with one, {@code
   * handler} runs on the executor and its future is the result. Any other failure is passed on.
   */
  private <T> ListenableFuture<T> catchingIoOrRuntime(
      AsyncCallable<T> body, AsyncFunction<Exception, T> handler) {
    return Futures.catchingAsync(
        Futures.submitAsync(body, directExecutor()),
        Exception.class,
        e ->
            e instanceof IOException || e instanceof RuntimeException
                ? handler.apply(e)
                : immediateFailedFuture(e),
        executor);
  }

  private ListenableFuture<EligibilityEvalTaskResponse> requestEligibilityEvalTask(
      String privateLogSourceName) {
    String encodedLogSource = UriEncoding.encodePathSegment(privateLogSourceName);
    // The device attestation measurement is left unset here, as the C++ client's host sends it
    // empty; the server treats unset and empty the same.
    EligibilityEvalTaskRequest eetRequest =
        EligibilityEvalTaskRequest.newBuilder()
            .setPopulationName(privateLogSourceName)
            .setClientVersion(ClientVersion.newBuilder().setVersionCode(CLIENT_VERSION))
            .setResourceCapabilities(createResourceCapabilities())
            .setEligibilityEvalTaskCapabilities(
                EligibilityEvalTaskCapabilities.newBuilder()
                    .setSupportsMultipleTaskAssignment(true)
                    .setSupportsNativeEets(true))
            .build();

    return Futures.transformAsync(
        httpClient.post(
            String.format(
                "%s/v1/eligibilityevaltasks/%s:request?%%24alt=proto", serverUrl, encodedLogSource),
            eetRequest.toByteString(),
            requestHeaders),
        eetResponseBytes ->
            immediateFuture(
                EligibilityEvalTaskResponse.parseFrom(
                    eetResponseBytes, ExtensionRegistryLite.getEmptyRegistry())),
        executor);
  }

  private ListenableFuture<ParsedEligibilitySpec> parseEligibilityEvalSpec(
      EligibilityEvalTask eet, String privateLogSourceName) {
    if (!eet.hasPopulationEligibilitySpec()) {
      return immediateFailedFuture(
          new IOException(
              "EligibilityEvalTask has no population eligibility spec for population "
                  + privateLogSourceName));
    }
    return Futures.transformAsync(
        downloadResource(eet.getPopulationEligibilitySpec()),
        popSpecBytes -> {
          PopulationEligibilitySpec popSpec =
              PopulationEligibilitySpec.parseFrom(
                  popSpecBytes, ExtensionRegistryLite.getEmptyRegistry());

          ImmutableList<String> multipleAssignmentTasks =
              popSpec.getTaskInfoList().stream()
                  .filter(taskInfo ->
                      taskInfo.getTaskAssignmentMode()
                          == TaskAssignmentMode.TASK_ASSIGNMENT_MODE_MULTIPLE)
                  .map(TaskInfo::getTaskName)
                  .distinct()
                  .collect(toImmutableList());
          ImmutableMap<String, Duration> sworPeriods = getMultipleAssignmentSworPeriods(popSpec);
          // Skip sets that have been uploaded to within their SWOR period, so that no task
          // assignment is requested for them. Sets with no SWOR policy are always requested.
          ImmutableSet<String> withinSworPeriod = sworTracker.workloadSetsWithinPeriod(sworPeriods);
          ImmutableList<String> tasksToRequest =
              multipleAssignmentTasks.stream()
                  .filter(taskName -> !withinSworPeriod.contains(taskName))
                  .collect(toImmutableList());

          logger.atFine().log(
              "EET check-in succeeded for source %s. Multiple-assignment tasks: %s",
              privateLogSourceName, tasksToRequest);
          return immediateFuture(
              ParsedEligibilitySpec.create(
                  tasksToRequest,
                  /* hasEligibilityPolicies= */ popSpec.getEligibilityPoliciesCount() > 0));
        },
        executor);
  }

  /**
   * Returns the TASK_ASSIGNMENT_MODE_MULTIPLE tasks in {@code popSpec} that have a SWOR policy with
   * a min period, in spec order, mapped to their SWOR periods. Tasks without a SWOR policy are not
   * checked (see {@code ComputeEligibility} in {@code fcp/client/eligibility_decider.cc}).
   */
  private static ImmutableMap<String, Duration> getMultipleAssignmentSworPeriods(
      PopulationEligibilitySpec popSpec) {
    ImmutableMap.Builder<String, Duration> sworPeriods = ImmutableMap.builder();
    for (TaskInfo taskInfo : popSpec.getTaskInfoList()) {
      if (taskInfo.getTaskAssignmentMode() == TaskAssignmentMode.TASK_ASSIGNMENT_MODE_MULTIPLE) {
        getSworPeriod(taskInfo, popSpec)
            .ifPresent(period -> sworPeriods.put(taskInfo.getTaskName(), period));
      }
    }
    return sworPeriods.buildKeepingLast();
  }

  /**
   * Returns the sampling-without-replacement period from {@code taskInfo}'s eligibility policies in
   * {@code popSpec} (see {@code ComputeEligibility} in {@code fcp/client/eligibility_decider.cc}),
   * or empty if none is configured.
   */
  private static Optional<Duration> getSworPeriod(
      TaskInfo taskInfo, PopulationEligibilitySpec popSpec) {
    Optional<Duration> sworPeriod = Optional.empty();
    for (int policyIndex : taskInfo.getEligibilityPolicyIndicesList()) {
      if (policyIndex < 0 || policyIndex >= popSpec.getEligibilityPoliciesCount()) {
        continue;
      }
      EligibilityPolicyEvalSpec policySpec = popSpec.getEligibilityPolicies(policyIndex);
      if (policySpec.getSworPolicy().hasMinPeriod()) {
        sworPeriod =
            Optional.of(
                Duration.ofSeconds(
                    policySpec.getSworPolicy().getMinPeriod().getSeconds(),
                    policySpec.getSworPolicy().getMinPeriod().getNanos()));
      }
    }
    return sworPeriod;
  }

  private ListenableFuture<ImmutableList<WorkloadSet>> assignAndResolveWorkloadSets(
      String privateLogSourceName,
      long fetchId,
      String checkInSession,
      String taskAssignPrefix,
      Map<String, String> taskAssignHeaders,
      ParsedEligibilitySpec parsedSpec) {
    logDiagnosticEvent(
        DiagnosticEvent.builder(Kind.ASSIGNMENT_STARTED), privateLogSourceName, fetchId);
    NetworkPhase assignment = NetworkPhase.start(httpClient, ticker);
    ListenableFuture<List<TaskAssignment>> assignmentsFuture =
        catchingIoOrRuntime(
            () -> {
              ListenableFuture<String> measurementFuture =
                  Futures.catchingAsync(
                      deviceAttestationProvider.getAttestationMeasurement(
                          privateLogSourceName, checkInSession, fetchId),
                      Exception.class,
                      e ->
                          immediateFailedFuture(
                              e instanceof CancellationException
                                  ? new IOException(
                                      "Device attestation measurement was cancelled", e)
                                  : new IOException(
                                      "Failed to get the device attestation measurement", e)),
                      executor);
              return Futures.transformAsync(
                  measurementFuture,
                  deviceAttestationMeasurement -> {
                    checkNotNull(
                        deviceAttestationMeasurement,
                        "DeviceAttestationProvider.getAttestationMeasurement() completed with"
                            + " null");
                    return performMultipleTaskAssignments(
                        privateLogSourceName,
                        checkInSession,
                        taskAssignPrefix,
                        taskAssignHeaders,
                        parsedSpec,
                        deviceAttestationMeasurement);
                  },
                  executor);
            },
            e -> {
              logDiagnosticEvent(
                  assignment.event(Kind.ASSIGNMENT_ERROR).setError(e),
                  privateLogSourceName,
                  fetchId);
              return immediateFailedFuture(e);
            });
    return Futures.transformAsync(
        assignmentsFuture,
        workloadSetAssignments -> {
          logDiagnosticEvent(
              assignment.event(Kind.ASSIGNMENT_RECEIVED), privateLogSourceName, fetchId);

          if (workloadSetAssignments.isEmpty()) {
            logDiagnosticEvent(
                assignment.event(Kind.ASSIGNMENT_REJECTED), privateLogSourceName, fetchId);
            return immediateFuture(ImmutableList.of());
          }

          return Futures.transform(
              resolveRemainingAssignments(
                  workloadSetAssignments.iterator(),
                  new ArrayList<>(),
                  taskAssignPrefix,
                  privateLogSourceName,
                  fetchId),
              resolvedWorkloadSets -> {
                // As in IssueMultipleTaskAssignments, completed means every assigned set was
                // resolved.
                if (resolvedWorkloadSets.size() == workloadSetAssignments.size()) {
                  logDiagnosticEvent(
                      assignment.event(Kind.ASSIGNMENT_COMPLETED), privateLogSourceName, fetchId);
                } else {
                  logDiagnosticEvent(
                      assignment.event(Kind.ASSIGNMENT_PARTIALLY_COMPLETED),
                      privateLogSourceName,
                      fetchId);
                }
                return ImmutableList.copyOf(resolvedWorkloadSets);
              },
              executor);
        },
        executor);
  }

  /**
   * Resolves the assignments in {@code remaining} one at a time and adds each resolved set to
   * {@code resolved}.
   *
   * <p>Each workload set is resolved on its own, as in IssueMultipleTaskAssignments in
   * fcp/client/fl_runner.cc. An I/O error or timeout on one set doesn't drop the others. An
   * unchecked exception fails the whole fetch(). Sessions that were already opened then expire on
   * the server.
   */
  private ListenableFuture<List<WorkloadSet>> resolveRemainingAssignments(
      Iterator<TaskAssignment> remaining,
      List<WorkloadSet> resolved,
      String taskAssignPrefix,
      String privateLogSourceName,
      long fetchId) {
    if (!remaining.hasNext()) {
      return immediateFuture(resolved);
    }
    TaskAssignment workloadSetAssignment = remaining.next();
    String workloadSetName = workloadSetAssignment.getTaskName();
    logger.atFine().log("Processing workload set assignment: %s", workloadSetName);
    ListenableFuture<Optional<WorkloadSet>> workloadSetFuture =
        Futures.catchingAsync(
            Futures.submitAsync(
                () -> {
                  String aggregationDataPrefix =
                      resolveForwardingPrefix(
                          taskAssignPrefix,
                          workloadSetAssignment.getAggregationDataForwardingInfo());
                  return resolveWorkloadSetAssignment(
                      WorkloadSetResolutionContext.create(
                          workloadSetAssignment,
                          aggregationDataPrefix,
                          privateLogSourceName,
                          fetchId));
                },
                directExecutor()),
            Exception.class,
            e -> {
              if (e instanceof IOException || e instanceof TimeoutException) {
                logger.atWarning().withCause(e).log(
                    "Failed to resolve workload set %s; skipping it", workloadSetName);
                return immediateFuture(Optional.empty());
              }
              return immediateFailedFuture(e);
            },
            executor);
    return Futures.transformAsync(
        workloadSetFuture,
        workloadSet -> {
          workloadSet.ifPresent(resolved::add);
          return resolveRemainingAssignments(
              remaining, resolved, taskAssignPrefix, privateLogSourceName, fetchId);
        },
        executor);
  }

  private void logDiagnosticEvent(
      DiagnosticEvent.Builder event, String privateLogSourceName, long fetchId) {
    stabilityMonitor.logDiagnosticEvent(
        event
            .setTimestamp(timeSource.now())
            .setLogSourceName(privateLogSourceName)
            .setFetchId(fetchId)
            .build());
  }

  private ListenableFuture<List<TaskAssignment>> performMultipleTaskAssignments(
      String privateLogSourceName,
      String checkInSession,
      String taskAssignPrefix,
      Map<String, String> taskAssignHeaders,
      ParsedEligibilitySpec parsedSpec,
      String deviceAttestationMeasurement) {
    String encodedLogSource = UriEncoding.encodePathSegment(privateLogSourceName);
    String encodedCheckInSession = UriEncoding.encodePathSegment(checkInSession);

    // C++ leaves session_id and population_name unset in the body since they are in the URL.
    PerformMultipleTaskAssignmentsRequest assignRequest =
        PerformMultipleTaskAssignmentsRequest.newBuilder()
            .setSessionId(checkInSession)
            .setPopulationName(privateLogSourceName)
            .setClientVersion(ClientVersion.newBuilder().setVersionCode(CLIENT_VERSION))
            .addAllTaskNames(parsedSpec.multipleAssignmentTaskNames())
            .setResourceCapabilities(createResourceCapabilities())
            // C++ sets the measurement whenever the environment returned one, including "".
            .setAttestationMeasurement(
                AttestationMeasurement.newBuilder().setValue(deviceAttestationMeasurement))
            .build();

    return Futures.transformAsync(
        httpClient.post(
            String.format(
                "%s/v1/populations/%s/taskassignments/%s:performmultiple?%%24alt=proto",
                taskAssignPrefix, encodedLogSource, encodedCheckInSession),
            assignRequest.toByteString(),
            taskAssignHeaders),
        assignResponseBytes -> {
          PerformMultipleTaskAssignmentsResponse assignResponse =
              PerformMultipleTaskAssignmentsResponse.parseFrom(
                  assignResponseBytes, ExtensionRegistryLite.getEmptyRegistry());

          logger.atFine().log(
              "PerformMultipleTaskAssignments returned %d assignments.",
              assignResponse.getTaskAssignmentsCount());
          return immediateFuture(assignResponse.getTaskAssignmentsList());
        },
        executor);
  }

  /**
   * Polls a long-running {@link Operation} until done, waiting {@link
   * FcpWorkloadSetFetcherDeps#pollingInterval()} before each poll (see {@code
   * PollOperationResponseUntilDone} and {@code CreateGetOperationRequest} in {@code
   * fcp/client/http/protocol_request_helper.cc}).
   *
   * <p>No thread is held during the wait or the poll. The future fails with a {@link
   * TimeoutException} if the operation still isn't done after {@link #MAX_LRO_POLL_ATTEMPTS} polls.
   * Cancelling it cancels the current wait or poll.
   *
   * @param pollsDone the number of polls already made for this operation
   */
  private ListenableFuture<Operation> pollOperationUntilDone(
      Operation op,
      String baseUrlPrefix,
      Map<String, String> headers,
      String operationLabel,
      int pollsDone) {
    if (op.getDone()) {
      return immediateFuture(op);
    }
    if (pollsDone >= MAX_LRO_POLL_ATTEMPTS) {
      return immediateFailedFuture(
          new TimeoutException("Timed out waiting for " + operationLabel + " operation"));
    }
    if (!op.getName().startsWith("operations/")) {
      return immediateFailedFuture(new IOException("Invalid operation name: " + op.getName()));
    }
    return Futures.transformAsync(
        pollDelay(),
        unused ->
            Futures.transformAsync(
                // Mirrors C++ CreateGetOperationRequest (protocol_request_helper.cc), which
                // percent-encodes the operation name and always requests $alt=proto.
                httpClient.get(
                    baseUrlPrefix
                        + "/v1/"
                        + UriEncoding.encodePathSegments(op.getName())
                        + "?%24alt=proto",
                    headers),
                getBytes ->
                    pollOperationUntilDone(
                        Operation.parseFrom(getBytes, ExtensionRegistryLite.getEmptyRegistry()),
                        baseUrlPrefix,
                        headers,
                        operationLabel,
                        pollsDone + 1),
                executor),
        executor);
  }

  /**
   * Returns a future that is done after the polling interval. The configured scheduler (or the
   * default shared timer) completes it, so the wait holds no thread of the executor. A zero
   * interval schedules nothing.
   */
  private ListenableFuture<Void> pollDelay() {
    if (pollingInterval.isZero()) {
      return immediateVoidFuture();
    }
    return Futures.scheduleAsync(
        Futures::immediateVoidFuture,
        pollingInterval,
        scheduledExecutor != null ? scheduledExecutor : POLL_TIMER.get());
  }

  /**
   * Best-effort report; a failed report is logged, with the diag code C++ logs, and never fails the
   * fetch (see {@code PerformMultipleTaskAssignmentsAndReportEligibilityEvalResult} in {@code
   * fcp/client/http/http_federated_protocol.cc}).
   */
  private ListenableFuture<Void> reportEetResult(
      String privateLogSourceName, String checkInSession, long fetchId) {
    String encodedLogSource = UriEncoding.encodePathSegment(privateLogSourceName);
    String encodedCheckInSession = UriEncoding.encodePathSegment(checkInSession);
    ReportEligibilityEvalTaskResultRequest reportRequest =
        ReportEligibilityEvalTaskResultRequest.newBuilder()
            .setPopulationName(privateLogSourceName)
            .setSessionId(checkInSession)
            .setStatusCode(Code.OK)
            .build();
    ListenableFuture<Void> reported =
        Futures.transform(
            httpClient.post(
                String.format(
                    "%s/v1/populations/%s/eligibilityevaltasks/%s:reportresult?%%24alt=proto",
                    serverUrl, encodedLogSource, encodedCheckInSession),
                reportRequest.toByteString(),
                requestHeaders),
            unused -> null,
            directExecutor());
    return Futures.catching(
        reported,
        IOException.class,
        e -> {
          logger.atWarning().withCause(e).log(
              "Failed to report EET result for source: %s", privateLogSourceName);
          stabilityMonitor.logDiagCode(
              ProdDiagCode.HTTP_REPORT_ELIGIBILITY_EVAL_RESULT_REQUEST_FAILED_VALUE, fetchId);
          return null;
        },
        executor);
  }

  @AutoValue
  abstract static class WorkloadSetResolutionContext {
    abstract TaskAssignment workloadSetAssignment();

    abstract String aggregationDataPrefix();

    abstract String logSourceName();

    abstract long fetchId();

    static WorkloadSetResolutionContext create(
        TaskAssignment workloadSetAssignment,
        String aggregationDataPrefix,
        String logSourceName,
        long fetchId) {
      return new AutoValue_FcpWorkloadSetFetcher_WorkloadSetResolutionContext(
          workloadSetAssignment, aggregationDataPrefix, logSourceName, fetchId);
    }
  }

  /**
   * Resolves a single {@link TaskAssignment} into a {@link WorkloadSet} (corresponding to {@code
   * HandleMultipleTaskAssignmentsInnerResponse} and {@code CreatePerUploadInfo} in {@code
   * fcp/client/http/http_federated_protocol.cc}). The result is empty when the assignment has no
   * session to upload to.
   */
  private ListenableFuture<Optional<WorkloadSet>> resolveWorkloadSetAssignment(
      WorkloadSetResolutionContext ctx) {
    TaskAssignment workloadSetAssignment = ctx.workloadSetAssignment();
    if (workloadSetAssignment.getAggregationId().isEmpty()
        || workloadSetAssignment.getAuthorizationToken().isEmpty()) {
      logger.atWarning().log("Workload set assignment missing aggregationId or authorizationToken");
      return immediateFuture(Optional.empty());
    }

    // Download and parse the plan and signed endorsements before opening the aggregation session
    // so that any download or parse failure (or unsupported plan feature) skips this workload set
    // without needing to abort an open session.
    return Futures.transformAsync(
        extractExampleQuerySpec(workloadSetAssignment),
        exampleQuerySpec -> {
          if (exampleQuerySpec.isPresent()
              && exampleQuerySpec.get().hasPrivacyIdConfig()
              && exampleQuerySpec.get().getPrivacyIdConfig().hasWindowingSchedule()) {
            logger.atWarning().log(
                "Skipping workload set %s: rotating privacy IDs (windowing_schedule) are not"
                    + " supported",
                workloadSetAssignment.getTaskName());
            return immediateFuture(Optional.empty());
          }
          if (exampleQuerySpec.isPresent() && exampleQuerySpec.get().getExampleQueriesCount() > 0) {
            for (ExampleQuerySpec.OutputVectorSpec spec :
                exampleQuerySpec.get().getExampleQueries(0).getOutputVectorSpecsMap().values()) {
              if (spec.getDataType() == DataType.UNRECOGNIZED) {
                logger.atWarning().log(
                    "Skipping workload set %s: unrecognized output vector data type",
                    workloadSetAssignment.getTaskName());
                return immediateFuture(Optional.empty());
              }
            }
          }
          return Futures.transformAsync(
              workloadSetAssignment.getConfidentialAggregationInfo().hasSignedEndorsements()
                  ? downloadResource(
                      workloadSetAssignment
                          .getConfidentialAggregationInfo()
                          .getSignedEndorsements())
                  : immediateFuture(ByteString.EMPTY),
              endorsementsBytes ->
                  // Open the aggregation session during fetch to get the TEE's encryption config
                  // and upload tokens. If the caller never uploads to the WorkloadSet, the session
                  // expires on the server.
                  Futures.transformAsync(
                      startDataUpload(ctx),
                      uploadResp ->
                          uploadResp.isPresent()
                              ? resolveOpenedSession(
                                  ctx, uploadResp.get(), endorsementsBytes, exampleQuerySpec)
                              : immediateFuture(Optional.empty()),
                      executor),
              executor);
        },
        executor);
  }

  /**
   * Downloads the encryption config for the session that {@code uploadResp} opened and builds the
   * {@link WorkloadSet}. If this fails once the abort URI prefix is known, it sends a best-effort
   * abort before passing the failure on.
   */
  private ListenableFuture<Optional<WorkloadSet>> resolveOpenedSession(
      WorkloadSetResolutionContext ctx,
      StartConfidentialAggregationDataUploadResponse uploadResp,
      ByteString endorsementsBytes,
      Optional<ExampleQuerySpec> exampleQuerySpec)
      throws IOException {
    // Resolve the aggregation protocol (submit/abort) and data upload URI prefixes against this
    // workload set's aggregation data prefix. If the aggregation protocol prefix is missing or
    // invalid, we cannot send an abort request, so let the session expire on the server.
    String submitPrefix =
        resolveForwardingPrefix(
            ctx.aggregationDataPrefix(), uploadResp.getAggregationProtocolForwardingInfo());
    return catchingIoOrRuntime(
        () -> {
          String uploadPrefix =
              resolveForwardingPrefix(
                  ctx.aggregationDataPrefix(),
                  uploadResp.getResource().getDataUploadForwardingInfo());
          return Futures.transform(
              downloadResource(uploadResp.getEncryptionConfig()),
              encConfigBytes ->
                  Optional.of(
                      buildWorkloadSet(
                          ctx,
                          uploadResp,
                          endorsementsBytes,
                          encConfigBytes,
                          exampleQuerySpec.orElse(null),
                          submitPrefix,
                          uploadPrefix)),
              executor);
        },
        e -> failAfterAbort(ctx, uploadResp, submitPrefix, e));
  }

  private Map<String, String> headersFor(ForwardingInfo info) {
    Map<String, String> headers = new HashMap<>(this.requestHeaders);
    FcpHttpClient.putAllHeaders(headers, info.getExtraRequestHeadersMap());
    return headers;
  }

  /** Sends a best-effort abort for the session, then fails with {@code failure}. */
  private <T> ListenableFuture<T> failAfterAbort(
      WorkloadSetResolutionContext ctx,
      StartConfidentialAggregationDataUploadResponse uploadResp,
      String submitPrefix,
      Exception failure) {
    return Futures.transformAsync(
        abortSession(ctx, uploadResp, submitPrefix, Code.INTERNAL_VALUE),
        unused -> immediateFailedFuture(failure),
        directExecutor());
  }

  /**
   * Sends a best-effort abort for a session opened during fetch that will not be returned to the
   * caller. The returned future never fails, so the caller's own error handling still runs. A
   * failed abort is logged with the same diag code as in C++.
   */
  private ListenableFuture<Void> abortSession(
      WorkloadSetResolutionContext ctx,
      StartConfidentialAggregationDataUploadResponse uploadResp,
      String submitPrefix,
      int rpcStatusCode) {
    TaskAssignment workloadSetAssignment = ctx.workloadSetAssignment();
    return catchingIoOrRuntime(
        () ->
            AggregationAbortSender.sendAbort(
                httpClient,
                submitPrefix,
                headersFor(uploadResp.getAggregationProtocolForwardingInfo()),
                workloadSetAssignment.getAggregationId(),
                uploadResp.getClientToken(),
                rpcStatusCode),
        e -> {
          logger.atWarning().withCause(e).log(
              "Best-effort abort failed for workload set %s", workloadSetAssignment.getTaskName());
          stabilityMonitor.logDiagCode(
              ProdDiagCode.HTTP_CANCELLATION_OR_ABORT_REQUEST_FAILED_VALUE, ctx.fetchId());
          return immediateVoidFuture();
        });
  }

  /** The result is empty when the operation completed with an error, i.e. no session was opened. */
  private ListenableFuture<Optional<StartConfidentialAggregationDataUploadResponse>>
      startDataUpload(WorkloadSetResolutionContext ctx) {
    TaskAssignment workloadSetAssignment = ctx.workloadSetAssignment();
    String encodedAggregationId =
        UriEncoding.encodePathSegment(workloadSetAssignment.getAggregationId());
    String encodedAuthToken =
        UriEncoding.encodePathSegment(workloadSetAssignment.getAuthorizationToken());
    String targetUriPrefix = ctx.aggregationDataPrefix();

    Map<String, String> caHeaders =
        headersFor(workloadSetAssignment.getAggregationDataForwardingInfo());

    StartConfidentialAggregationDataUploadRequest startUploadRequest =
        StartConfidentialAggregationDataUploadRequest.newBuilder()
            .setAggregationId(workloadSetAssignment.getAggregationId())
            .build();

    return Futures.transformAsync(
        httpClient.post(
            targetUriPrefix
                + "/v1/confidentialaggregations/"
                + encodedAggregationId
                + "/clients/"
                + encodedAuthToken
                + ":startdataupload?%24alt=proto",
            startUploadRequest.toByteString(),
            caHeaders),
        startUploadRespBytes ->
            Futures.transformAsync(
                pollOperationUntilDone(
                    Operation.parseFrom(
                        startUploadRespBytes, ExtensionRegistryLite.getEmptyRegistry()),
                    targetUriPrefix,
                    caHeaders,
                    "StartConfidentialAggregationDataUpload",
                    /* pollsDone= */ 0),
                uploadOp -> {
                  if (uploadOp.hasError()) {
                    logger.atWarning().log(
                        "Failed to start confidential data upload for workload set %s: %s",
                        workloadSetAssignment.getTaskName(), uploadOp.getError().getMessage());
                    return immediateFuture(Optional.empty());
                  }

                  return immediateFuture(
                      Optional.of(
                          StartConfidentialAggregationDataUploadResponse.parseFrom(
                              uploadOp.getResponse().getValue(),
                              ExtensionRegistryLite.getEmptyRegistry())));
                },
                executor),
        executor);
  }

  private WorkloadSet buildWorkloadSet(
      WorkloadSetResolutionContext ctx,
      StartConfidentialAggregationDataUploadResponse uploadResponse,
      ByteString endorsementsBytes,
      ByteString encConfigBytes,
      @Nullable ExampleQuerySpec exampleQuerySpec,
      String submitPrefix,
      String uploadPrefix) {
    TaskAssignment workloadSetAssignment = ctx.workloadSetAssignment();
    ByteStreamResource byteStreamResource = uploadResponse.getResource();

    UploadTokens uploadTokens =
        UploadTokens.builder()
            .setAggregationId(workloadSetAssignment.getAggregationId())
            .setClientToken(uploadResponse.getClientToken())
            .setUploadUri(uploadPrefix)
            .setResourceName(byteStreamResource.getResourceName())
            .setSubmitUriPrefix(submitPrefix)
            .setSubmitExtraHeaders(
                uploadResponse.getAggregationProtocolForwardingInfo().getExtraRequestHeadersMap())
            .setUploadExtraHeaders(
                byteStreamResource.getDataUploadForwardingInfo().getExtraRequestHeadersMap())
            .build();

    WorkloadSetSelectorSpec selectorSpec = WorkloadSetSelectorSpec.of(ByteString.EMPTY);
    LegacyFcpCompat legacyFcpCompat = LegacyFcpCompat.of("");
    PrivacyIdSpec privacyIdSpec = PrivacyIdSpec.NONE;
    if (exampleQuerySpec != null) {
      if (exampleQuerySpec.hasPrivacyIdConfig()) {
        privacyIdSpec = PrivacyIdSpec.STATIC;
      }
      if (exampleQuerySpec.getExampleQueriesCount() > 0) {
        ExampleQuerySpec.ExampleQuery query = exampleQuerySpec.getExampleQueries(0);
        // The encoder names and types the checkpoint tensors after these, as the C++ client does in
        // ExampleQueryPlanEngine::RunPlan (fcp/client/engine/example_query_plan_engine.cc).
        ImmutableMap.Builder<String, OutputVectorSpec> outputVectorSpecs = ImmutableMap.builder();
        query
            .getOutputVectorSpecsMap()
            .forEach((outputName, spec) ->
                outputVectorSpecs.put(
                    outputName,
                    OutputVectorSpec.of(
                        spec.getVectorName(), toOutputVectorDataType(spec.getDataType()))));
        legacyFcpCompat =
            LegacyFcpCompat.of(
                query.getExampleSelector().getCollectionUri(), outputVectorSpecs.buildOrThrow());
        ByteString criteriaBytes = query.getExampleSelector().getCriteria().toByteString();
        if (!criteriaBytes.isEmpty()) {
          selectorSpec = WorkloadSetSelectorSpec.of(criteriaBytes);
        }
      }
    }

    return WorkloadSet.builder()
        .setName(workloadSetAssignment.getTaskName())
        .setLogSourceName(ctx.logSourceName())
        .setFetchId(ctx.fetchId())
        .setSelectorSpec(selectorSpec)
        .setLegacyFcpCompat(legacyFcpCompat)
        .setSignedEndorsements(endorsementsBytes)
        .setEncryptionConfig(encConfigBytes)
        .setUploadTokens(uploadTokens)
        .setPrivacyIdSpec(privacyIdSpec)
        .build();
  }

  private static OutputVectorDataType toOutputVectorDataType(DataType dataType) {
    return switch (dataType) {
      case DATA_TYPE_UNSPECIFIED -> OutputVectorDataType.UNSPECIFIED;
      case INT32 -> OutputVectorDataType.INT32;
      case INT64 -> OutputVectorDataType.INT64;
      case BOOL -> OutputVectorDataType.BOOL;
      case FLOAT -> OutputVectorDataType.FLOAT;
      case DOUBLE -> OutputVectorDataType.DOUBLE;
      case BYTES -> OutputVectorDataType.BYTES;
      case STRING -> OutputVectorDataType.STRING;
      case UNRECOGNIZED ->
          throw new IllegalArgumentException("Unrecognized output vector data type");
    };
  }

  /**
   * Extracts the {@link ExampleQuerySpec} from the task's {@link ClientOnlyPlan} (see {@code
   * CreateCheckinResultFromTaskAssignment} in {@code fcp/client/fl_runner.cc}), or returns empty if
   * no plan or example query spec is present.
   */
  private ListenableFuture<Optional<ExampleQuerySpec>> extractExampleQuerySpec(
      TaskAssignment workloadSetAssignment) {
    if (!workloadSetAssignment.hasPlan()) {
      return immediateFuture(Optional.empty());
    }
    return Futures.transformAsync(
        downloadResource(workloadSetAssignment.getPlan()),
        planBytes -> {
          if (planBytes.isEmpty()) {
            return immediateFuture(Optional.empty());
          }
          ClientOnlyPlan plan =
              ClientOnlyPlan.parseFrom(planBytes, ExtensionRegistryLite.getEmptyRegistry());
          if (plan.getPhase().hasExampleQuerySpec()) {
            return immediateFuture(Optional.of(plan.getPhase().getExampleQuerySpec()));
          }
          return immediateFuture(Optional.empty());
        },
        executor);
  }

  /** Returns the resource's data. An invalid resource is a failed future, not a throw. */
  private ListenableFuture<ByteString> downloadResource(Resource resource) {
    // Mirrors ConvertResourceToUriOrInlineData in fcp/client/http/http_federated_protocol.cc.
    try {
      return switch (resource.getResourceCase()) {
        case URI -> {
          if (resource.getUri().isEmpty()) {
            throw new IOException("Resource.uri must be non-empty when set");
          }
          yield httpClient.getResource(
              resource.getUri(),
              resource.getClientCacheId(),
              protoDurationToJavaDuration(
                  resource.getMaxAge().getSeconds(), resource.getMaxAge().getNanos()));
        }
        case INLINE_RESOURCE -> {
          ByteString data = resource.getInlineResource().getData();
          yield immediateFuture(
              switch (resource.getInlineResource().getCompressionFormat()) {
                case RESOURCE_COMPRESSION_FORMAT_UNSPECIFIED -> data;
                case RESOURCE_COMPRESSION_FORMAT_GZIP -> httpClient.gunzip(data);
                case UNRECOGNIZED -> throw new IOException("Unknown ResourceCompressionFormat");
              });
        }
        // Neither field set is treated as empty inline data, as in the C++ client.
        case RESOURCE_NOT_SET -> immediateFuture(ByteString.EMPTY);
      };
    } catch (IOException e) {
      return immediateFailedFuture(e);
    }
  }

  private static Duration protoDurationToJavaDuration(long seconds, int nanos) {
    try {
      return Duration.ofSeconds(seconds, nanos);
    } catch (ArithmeticException e) {
      return seconds < 0 ? Duration.ZERO : Duration.ofMillis(Long.MAX_VALUE);
    }
  }

  /**
   * Resolves {@code forwardingInfo.getTargetUriPrefix()} against {@code previousBaseUrl} and strips
   * any trailing slash, matching {@code
   * GetNextTargetUriPrefixAndMaybeUpdateMostRecentForwardingPrefix} in {@code
   * fcp/client/http/http_federated_protocol.cc} and {@code ProtocolRequestCreator::Create} in
   * {@code fcp/client/http/protocol_request_helper.cc}.
   *
   * <p>An absolute prefix is used as-is; a relative prefix (starting with {@code '/'}) is resolved
   * against the scheme and authority of {@code previousBaseUrl}, replacing its path.
   *
   * @throws IOException if {@code target_uri_prefix} is empty
   */
  static String resolveForwardingPrefix(String previousBaseUrl, ForwardingInfo forwardingInfo)
      throws IOException {
    String prefix = forwardingInfo.getTargetUriPrefix();
    if (prefix.isEmpty()) {
      throw new IOException("Missing ForwardingInfo.target_uri_prefix");
    }
    if (prefix.startsWith("/")) {
      int authorityStart = previousBaseUrl.indexOf("//");
      int pathStart = previousBaseUrl.indexOf('/', authorityStart < 0 ? 0 : authorityStart + 2);
      String origin = pathStart < 0 ? previousBaseUrl : previousBaseUrl.substring(0, pathStart);
      prefix = origin + prefix;
    }
    return stripTrailingSlash(prefix);
  }

  /**
   * Returns the base URI to which "/v1/..." suffixes are appended, with a single trailing '/'
   * removed, as {@code JoinBaseUriWithSuffix} in {@code fcp/client/http/http_client_util.cc} does.
   */
  static String stripTrailingSlash(String baseUrl) {
    return baseUrl.endsWith("/") ? baseUrl.substring(0, baseUrl.length() - 1) : baseUrl;
  }

  @AutoValue
  abstract static class ParsedEligibilitySpec {
    abstract ImmutableList<String> multipleAssignmentTaskNames();

    abstract boolean hasEligibilityPolicies();

    static ParsedEligibilitySpec create(
        ImmutableList<String> multipleAssignmentTaskNames, boolean hasEligibilityPolicies) {
      return new AutoValue_FcpWorkloadSetFetcher_ParsedEligibilitySpec(
          multipleAssignmentTaskNames, hasEligibilityPolicies);
    }
  }

  /** What a check-in that the server did not reject returns. */
  @AutoValue
  abstract static class CheckIn {
    abstract EligibilityEvalTaskResponse eetResponse();

    abstract String taskAssignPrefix();

    abstract ParsedEligibilitySpec parsedSpec();

    static CheckIn create(
        EligibilityEvalTaskResponse eetResponse,
        String taskAssignPrefix,
        ParsedEligibilitySpec parsedSpec) {
      return new AutoValue_FcpWorkloadSetFetcher_CheckIn(eetResponse, taskAssignPrefix, parsedSpec);
    }
  }
}
