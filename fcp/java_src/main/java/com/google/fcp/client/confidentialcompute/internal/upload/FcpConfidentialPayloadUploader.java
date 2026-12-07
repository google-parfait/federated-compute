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
package com.google.fcp.client.confidentialcompute.internal.upload;

import static com.google.common.util.concurrent.Futures.immediateFailedFuture;
import static com.google.common.util.concurrent.Futures.immediateVoidFuture;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;

import com.google.common.base.Ticker;
import com.google.common.collect.ImmutableMap;
import com.google.common.flogger.GoogleLogger;
import com.google.common.util.concurrent.AsyncCallable;
import com.google.common.util.concurrent.AsyncFunction;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.fcp.client.TimeSource;
import com.google.fcp.client.confidentialcompute.ConfidentialPayloadUploader;
import com.google.fcp.client.confidentialcompute.EncodedPayload;
import com.google.fcp.client.confidentialcompute.UploadAbortedException;
import com.google.fcp.client.confidentialcompute.UploadTokens;
import com.google.fcp.client.confidentialcompute.WorkloadSet;
import com.google.fcp.client.confidentialcompute.internal.fetch.AggregationAbortSender;
import com.google.fcp.client.confidentialcompute.internal.http.FcpHttpClient;
import com.google.fcp.client.confidentialcompute.internal.http.FcpHttpException;
import com.google.fcp.client.confidentialcompute.internal.http.NetworkPhase;
import com.google.fcp.client.confidentialcompute.internal.http.UriEncoding;
import com.google.fcp.client.confidentialcompute.internal.http.UrlRedaction;
import com.google.fcp.client.confidentialcompute.internal.swor.SworTracker;
import com.google.fcp.client.confidentialcompute.internal.swor.SworTracker.SworRecord;
import com.google.fcp.client.stabilitymonitor.DiagnosticEvent;
import com.google.fcp.client.stabilitymonitor.DiagnosticEvent.Kind;
import com.google.fcp.client.stabilitymonitor.StabilityMonitor;
import com.google.intelligence.fcp.client.ProdDiagCode;
import com.google.internal.federatedcompute.v1.SubmitConfidentialAggregationResultRequest;
import com.google.rpc.Code;
import java.io.IOException;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.Executor;
import java.util.concurrent.RejectedExecutionException;

/**
 * Uploads encrypted confidential aggregation payloads and reports aggregation completion.
 *
 * <p>Mirrors the confidential aggregation upload in {@code
 * fcp/client/http/http_federated_protocol.cc}: {@code HttpFederatedProtocol::UploadResult}, which
 * runs {@code UploadDataViaByteStreamProtocol}, calls {@code AbortAggregation} on any failure other
 * than ABORTED or authorization refusal, and otherwise finishes with {@code
 * SubmitAggregationResult}.
 *
 * <p>The SWOR upload time is recorded through {@link
 * FcpConfidentialPayloadUploaderDeps#sworTracker()} before the blob upload and restored if the
 * server aborts or refuses it.
 *
 * <p>Upload {@link DiagnosticEvent}s go to {@link
 * FcpConfidentialPayloadUploaderDeps#stabilityMonitor()}.
 *
 * <p>An upload is a chain of futures. Its steps run one after another on {@link
 * FcpConfidentialPayloadUploaderDeps#executor()}. No thread is held while a request is in flight.
 * Cancelling the returned future cancels the current request and stops the chain.
 */
public final class FcpConfidentialPayloadUploader implements ConfidentialPayloadUploader {

  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  private final FcpHttpClient httpClient;
  private final Executor executor;
  private final String apiKey;
  private final ImmutableMap<String, String> requestHeaders;
  private final SworTracker sworTracker;
  private final StabilityMonitor stabilityMonitor;
  private final Ticker ticker;
  private final TimeSource timeSource;

  public FcpConfidentialPayloadUploader(FcpConfidentialPayloadUploaderDeps deps) {
    this.httpClient = new FcpHttpClient(deps.httpTransport(), deps.executor());
    this.executor = deps.executor();
    this.apiKey = deps.apiKey();
    this.requestHeaders = deps.requestHeaders();
    this.sworTracker = deps.sworTracker();
    this.stabilityMonitor = deps.stabilityMonitor();
    this.ticker = deps.ticker();
    this.timeSource = deps.timeSource();
  }

  @Override
  public ListenableFuture<Void> upload(WorkloadSet workloadSet, EncodedPayload payload) {
    // Futures.submitAsync throws if the executor is shut down; report that like any other failure.
    try {
      return Futures.submitAsync(() -> startUpload(workloadSet, payload), executor);
    } catch (RejectedExecutionException e) {
      return immediateFailedFuture(e);
    }
  }

  /**
   * Uploads the encrypted payload blob via the ByteStream protocol and then submits the aggregation
   * result to complete the session.
   *
   * <p>Fails with {@link UploadAbortedException} when we know the payload wasn't stored. That is
   * when the server answers the blob upload with {@code ABORTED} (HTTP 409) or {@code
   * PERMISSION_DENIED} (HTTP 403, for example an expired session token), or when writing the SWOR
   * record fails before the upload starts.
   *
   * <p>Any other blob upload failure sends a best-effort abort, as in C++, and fails with the
   * original exception. The blob may have been stored anyway, and an abort doesn't delete it.
   *
   * <p>A failed submit sends no abort, because the blob is already stored. It fails with the submit
   * exception.
   */
  private ListenableFuture<Void> startUpload(WorkloadSet workloadSet, EncodedPayload payload)
      throws InterruptedException, UploadAbortedException {
    UploadTokens tokens = workloadSet.uploadTokens();
    // Recorded before the upload starts, like EVENT_KIND_RESULT_UPLOAD_STARTED in the C++ client,
    // so that the same data is never uploaded twice.
    SworRecord sworRecord = sworTracker.recordUpload(workloadSet.name());
    logger.atFine().log("Starting payload upload for workload set: %s", workloadSet.name());
    logDiagnosticEvent(DiagnosticEvent.builder(Kind.UPLOAD_STARTED), workloadSet);
    NetworkPhase upload = NetworkPhase.start(httpClient, ticker);
    ListenableFuture<Void> blobUploaded =
        catchingIoOrRuntime(
            () -> uploadBlob(tokens, payload),
            e -> {
              // No warning here. The failure is passed on, maybe wrapped, and the caller logs it.
              int statusCode =
                  e instanceof IOException ioException
                      ? FcpHttpException.toRpcStatusCode(ioException)
                      : Code.INTERNAL_VALUE;
              if (statusCode == Code.ABORTED_VALUE || statusCode == Code.PERMISSION_DENIED_VALUE) {
                // The server rejected the blob (HTTP 409) or the token (HTTP 403, for example an
                // expired session token). The blob wasn't stored, so there is nothing to abort. An
                // abort would be refused with the same token anyway.
                sworTracker.restoreUpload(sworRecord);
                UploadAbortedException aborted =
                    new UploadAbortedException(
                        "Server aborted or refused the upload for workload set "
                            + workloadSet.name(),
                        e);
                logDiagnosticEvent(
                    upload.event(Kind.UPLOAD_ABORTED).setError(aborted), workloadSet);
                return immediateFailedFuture(aborted);
              }
              // Same as UploadResult in C++. The abort only tells the server why we stopped. It
              // doesn't delete a blob that was stored, so we don't know if the payload was stored.
              return Futures.transformAsync(
                  abort(workloadSet, statusCode),
                  unused -> {
                    logDiagnosticEvent(upload.event(Kind.UPLOAD_ERROR).setError(e), workloadSet);
                    return immediateFailedFuture(e);
                  },
                  executor);
            });
    return Futures.transformAsync(
        blobUploaded,
        unused ->
            Futures.transform(
                // A failure after the blob upload sends no abort, as in C++ (UploadResult and
                // SubmitAggregationResult in http_federated_protocol.cc). The blob is already
                // stored, so the outcome is unknown.
                catchingIoOrRuntime(
                    () -> submit(tokens),
                    e -> {
                      logDiagnosticEvent(upload.event(Kind.UPLOAD_ERROR).setError(e), workloadSet);
                      return immediateFailedFuture(e);
                    }),
                unused2 -> {
                  logger.atFine().log(
                      "Payload upload completed for workload set: %s", workloadSet.name());
                  logDiagnosticEvent(upload.event(Kind.UPLOAD_COMPLETED), workloadSet);
                  return null;
                },
                executor),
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

  private void logDiagnosticEvent(DiagnosticEvent.Builder event, WorkloadSet workloadSet) {
    stabilityMonitor.logDiagnosticEvent(
        event
            .setTimestamp(timeSource.now())
            .setLogSourceName(workloadSet.logSourceName())
            .setFetchId(workloadSet.fetchId())
            .setWorkloadSetName(workloadSet.name())
            .build());
  }

  /**
   * Uploads the encrypted envelope via raw ByteStream POST (see {@code
   * UploadDataViaByteStreamProtocol} and {@code CreateByteStreamUploadUriSuffix} in {@code
   * fcp/client/http/http_federated_protocol.cc}).
   */
  private ListenableFuture<Void> uploadBlob(UploadTokens tokens, EncodedPayload payload) {
    String uploadUrl =
        String.format(
            "%s/upload/v1/media/%s?upload_protocol=raw",
            tokens.uploadUri(), UriEncoding.encodePathSegments(tokens.resourceName()));
    Map<String, String> headers = headers(tokens.uploadExtraHeaders());
    // The C++ client sends no Content-Type here; FcpHttpClient would default the body to
    // application/x-protobuf, and the encrypted envelope is not a proto.
    FcpHttpClient.putHeader(headers, "Content-Type", "application/octet-stream");

    logger.atFine().log("Uploading blob to %s", UrlRedaction.redact(uploadUrl));
    return Futures.transform(
        httpClient.post(uploadUrl, payload.encryptedEnvelope(), headers),
        unused -> null,
        directExecutor());
  }

  /**
   * Notifies the server that the blob upload is complete (see {@code SubmitAggregationResult} and
   * {@code CreateSubmitConfidentialAggregationResultUriSuffix} in {@code
   * fcp/client/http/http_federated_protocol.cc}).
   */
  private ListenableFuture<Void> submit(UploadTokens tokens) {
    String submitUrl =
        String.format(
            "%s/v1/confidentialaggregations/%s/clients/%s:submit?%%24alt=proto",
            tokens.submitUriPrefix(),
            UriEncoding.encodePathSegment(tokens.aggregationId()),
            UriEncoding.encodePathSegment(tokens.clientToken()));

    SubmitConfidentialAggregationResultRequest request =
        SubmitConfidentialAggregationResultRequest.newBuilder()
            .setResourceName(tokens.resourceName())
            .build();

    logger.atFine().log("Submitting aggregation result to %s", UrlRedaction.redact(submitUrl));
    return Futures.transform(
        httpClient.post(submitUrl, request.toByteString(), headers(tokens.submitExtraHeaders())),
        unused -> null,
        directExecutor());
  }

  /**
   * Sends a best-effort abort after a failed blob upload. The returned future never fails, so the
   * caller can still report the original upload error. A failed abort is logged with the same diag
   * code as in C++.
   */
  private ListenableFuture<Void> abort(WorkloadSet workloadSet, int statusCode) {
    UploadTokens tokens = workloadSet.uploadTokens();
    return catchingIoOrRuntime(
        () ->
            AggregationAbortSender.sendAbort(
                httpClient,
                tokens.submitUriPrefix(),
                headers(tokens.submitExtraHeaders()),
                tokens.aggregationId(),
                tokens.clientToken(),
                statusCode),
        e -> {
          logger.atWarning().withCause(e).log("Failed to abort aggregation after upload failure");
          stabilityMonitor.logDiagCode(
              ProdDiagCode.HTTP_CANCELLATION_OR_ABORT_REQUEST_FAILED_VALUE, workloadSet.fetchId());
          return immediateVoidFuture();
        });
  }

  /**
   * Returns a mutable map with the caller-supplied request headers, the API key, and the
   * server-provided forwarding headers from the tokens; later entries win, so the API key overrides
   * a caller header of the same name and forwarding headers override both, as in the fetcher and
   * the C++ client.
   */
  private Map<String, String> headers(Map<String, String> tokenHeaders) {
    Map<String, String> headers = new HashMap<>(requestHeaders);
    FcpHttpClient.putHeader(headers, "x-goog-api-key", apiKey);
    FcpHttpClient.putAllHeaders(headers, tokenHeaders);
    return headers;
  }
}
