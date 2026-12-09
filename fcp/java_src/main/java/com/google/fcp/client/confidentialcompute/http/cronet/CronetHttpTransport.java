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
package com.google.fcp.client.confidentialcompute.http.cronet;

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkNotNull;
import static com.google.common.base.Preconditions.checkState;
import static com.google.common.base.Strings.isNullOrEmpty;
import static com.google.common.base.Strings.nullToEmpty;
import static com.google.common.util.concurrent.Futures.immediateFailedFuture;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static java.util.concurrent.TimeUnit.MILLISECONDS;
import static java.util.concurrent.TimeUnit.MINUTES;

import androidx.annotation.GuardedBy;
import androidx.annotation.Nullable;
import androidx.annotation.VisibleForTesting;
import com.google.common.base.Ascii;
import com.google.common.base.Supplier;
import com.google.common.base.Suppliers;
import com.google.common.net.HttpHeaders;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.SettableFuture;
import com.google.common.util.concurrent.ThreadFactoryBuilder;
import com.google.fcp.client.confidentialcompute.http.HttpRequest;
import com.google.fcp.client.confidentialcompute.http.HttpResponse;
import com.google.fcp.client.confidentialcompute.http.HttpTransport;
import com.google.fcp.client.confidentialcompute.http.InvalidRequestException;
import com.google.protobuf.ByteString;
import java.io.IOException;
import java.net.SocketTimeoutException;
import java.net.URI;
import java.net.URISyntaxException;
import java.nio.ByteBuffer;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Executor;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.ScheduledThreadPoolExecutor;
import org.chromium.net.CronetEngine;
import org.chromium.net.CronetException;
import org.chromium.net.UploadDataProvider;
import org.chromium.net.UploadDataSink;
import org.chromium.net.UrlRequest;
import org.chromium.net.UrlResponseInfo;

/**
 * {@link HttpTransport} backed by a native {@link CronetEngine}.
 *
 * <p>Rejects {@code JavaCronetEngine} because it falls back to {@code HttpURLConnection}, reads
 * {@code CookieHandler.getDefault()}, and ignores {@code disableCache()}.
 *
 * <p>Sends HTTPS requests only. Redirects must stay on HTTPS, and requests carrying headers or a
 * body follow same-origin redirects only. Requests time out after 60 seconds. Thread-safe.
 */
public final class CronetHttpTransport implements HttpTransport {

  private static final Duration REQUEST_TIMEOUT = Duration.ofSeconds(60);
  private static final Duration MIN_REQUEST_TIMEOUT = Duration.ofMillis(1);
  private static final Duration MAX_REQUEST_TIMEOUT = Duration.ofMillis(Long.MAX_VALUE);
  private static final int READ_BUFFER_SIZE_BYTES = 16 * 1024;
  private static final String JAVA_CRONET_VERSION_PREFIX = "CronetHttpURLConnection/";
  private static final String JAVA_CRONET_ENGINE_CLASS_NAME =
      "org.chromium.net.impl.JavaCronetEngine";

  private static final Supplier<ScheduledExecutorService> DEFAULT_TIMEOUT_EXECUTOR =
      Suppliers.memoize(CronetHttpTransport::createDefaultTimeoutExecutor);

  private static ScheduledExecutorService createDefaultTimeoutExecutor() {
    ScheduledThreadPoolExecutor executor =
        new ScheduledThreadPoolExecutor(
            /* corePoolSize= */ 1,
            new ThreadFactoryBuilder()
                .setNameFormat("fcp-cronet-timeout-%d")
                .setDaemon(true)
                .build());
    executor.setKeepAliveTime(1, MINUTES);
    executor.allowCoreThreadTimeOut(true);
    executor.setRemoveOnCancelPolicy(true);
    return executor;
  }

  private final CronetEngine engine;
  private final Executor callbackExecutor;
  private final boolean cachesResources;
  private final Supplier<ScheduledExecutorService> timeoutExecutor;
  private final long requestTimeoutMillis;

  /**
   * Creates a transport with HTTP caching disabled. See {@link #CronetHttpTransport(CronetEngine,
   * Executor, boolean)}.
   */
  public CronetHttpTransport(CronetEngine engine, Executor callbackExecutor) {
    this(engine, callbackExecutor, /* cachesResources= */ false);
  }

  /**
   * Creates a transport on a native {@code engine}. {@code callbackExecutor} runs Cronet callbacks
   * and must not be a direct executor. Request timeouts use a shared daemon timer thread that exits
   * after a minute of idleness.
   *
   * <p>Pass {@code cachesResources = true} only if {@code engine} has an HTTP cache. When true,
   * only {@link HttpRequest#cacheable()} requests use the cache; when false, caching is disabled on
   * every request.
   */
  public CronetHttpTransport(
      CronetEngine engine, Executor callbackExecutor, boolean cachesResources) {
    this(engine, callbackExecutor, cachesResources, DEFAULT_TIMEOUT_EXECUTOR, REQUEST_TIMEOUT);
  }

  /**
   * Creates a transport with HTTP caching disabled and caller-owned {@code timeoutExecutor}. See
   * {@link #CronetHttpTransport(CronetEngine, Executor, boolean, ScheduledExecutorService)}.
   */
  public CronetHttpTransport(
      CronetEngine engine, Executor callbackExecutor, ScheduledExecutorService timeoutExecutor) {
    this(engine, callbackExecutor, /* cachesResources= */ false, timeoutExecutor);
  }

  /**
   * Creates a transport on a native {@code engine}. {@code callbackExecutor} runs Cronet callbacks
   * and must not be a direct executor. {@code timeoutExecutor} schedules request timeouts and
   * remains owned by the caller.
   *
   * <p>Pass {@code cachesResources = true} only if {@code engine} has an HTTP cache. When true,
   * only {@link HttpRequest#cacheable()} requests use the cache; when false, caching is disabled on
   * every request.
   */
  public CronetHttpTransport(
      CronetEngine engine,
      Executor callbackExecutor,
      boolean cachesResources,
      ScheduledExecutorService timeoutExecutor) {
    this(engine, callbackExecutor, cachesResources, timeoutExecutor, REQUEST_TIMEOUT);
  }

  @VisibleForTesting
  CronetHttpTransport(
      CronetEngine engine,
      Executor callbackExecutor,
      ScheduledExecutorService timeoutExecutor,
      Duration requestTimeout) {
    this(engine, callbackExecutor, /* cachesResources= */ false, timeoutExecutor, requestTimeout);
  }

  @VisibleForTesting
  CronetHttpTransport(
      CronetEngine engine,
      Executor callbackExecutor,
      boolean cachesResources,
      ScheduledExecutorService timeoutExecutor,
      Duration requestTimeout) {
    this(
        engine,
        callbackExecutor,
        cachesResources,
        Suppliers.ofInstance(checkNotNull(timeoutExecutor, "timeoutExecutor must not be null")),
        requestTimeout);
  }

  private CronetHttpTransport(
      CronetEngine engine,
      Executor callbackExecutor,
      boolean cachesResources,
      Supplier<ScheduledExecutorService> timeoutExecutor,
      Duration requestTimeout) {
    this.engine = checkNotNull(engine, "engine must not be null");
    String version = engine.getVersionString();
    checkArgument(
        !engine.getClass().getName().equals(JAVA_CRONET_ENGINE_CLASS_NAME)
            && !isNullOrEmpty(version)
            && !version.startsWith(JAVA_CRONET_VERSION_PREFIX),
        "JavaCronetEngine fallback or uninitialized CronetEngine is not supported; pass a native"
            + " CronetEngine");
    checkNotNull(callbackExecutor, "callbackExecutor must not be null");
    checkArgument(
        !directExecutor().equals(callbackExecutor),
        "callbackExecutor must not be a direct executor");
    this.callbackExecutor = callbackExecutor;
    this.cachesResources = cachesResources;
    this.timeoutExecutor = checkNotNull(timeoutExecutor, "timeoutExecutor must not be null");
    this.requestTimeoutMillis = toTimeoutMillis(requestTimeout);
  }

  private static long toTimeoutMillis(Duration requestTimeout) {
    checkNotNull(requestTimeout, "requestTimeout must not be null");
    checkArgument(
        requestTimeout.compareTo(MIN_REQUEST_TIMEOUT) >= 0,
        "requestTimeout (%s) must be at least 1 ms",
        requestTimeout);
    return requestTimeout.compareTo(MAX_REQUEST_TIMEOUT) >= 0
        ? Long.MAX_VALUE
        : requestTimeout.toMillis();
  }

  @Override
  public boolean cachesResources() {
    return cachesResources;
  }

  @Override
  public ListenableFuture<HttpResponse> execute(HttpRequest request) {
    checkNotNull(request, "request must not be null");
    if (!isHttpsWithHost(request.uri())) {
      return immediateFailedFuture(new InvalidRequestException("Non-HTTPS URL rejected"));
    }
    if (!request.body().isEmpty() && !hasNonEmptyContentType(request.headers())) {
      return immediateFailedFuture(
          new InvalidRequestException(
              "Request with body must set a non-empty Content-Type header"));
    }
    SettableFuture<HttpResponse> responseFuture = SettableFuture.create();
    UrlRequest urlRequest = null;
    try {
      try {
        ResponseCallback callback =
            new ResponseCallback(
                responseFuture,
                request.maxResponseBytes(),
                request.uri(),
                !request.headers().isEmpty());
        UrlRequest.Builder builder =
            engine.newUrlRequestBuilder(request.uri().toString(), callback, callbackExecutor);
        builder.setHttpMethod(request.method());
        for (Map.Entry<String, String> header : request.headers().entrySet()) {
          builder.addHeader(header.getKey(), header.getValue());
        }
        if (!request.body().isEmpty()) {
          builder.setUploadDataProvider(
              new ByteStringUploadDataProvider(request.body()), callbackExecutor);
        }
        if (!cachesResources || !request.cacheable()) {
          builder.disableCache();
        }
        // Native Cronet's UrlRequest API has no cookie store, and the constructor rejects
        // JavaCronetEngine, so there is nothing to check.
        urlRequest = builder.build();
        UrlRequest builtRequest = urlRequest;
        responseFuture.addListener(
            () -> {
              if (responseFuture.isCancelled()) {
                builtRequest.cancel();
              }
            },
            directExecutor());
        urlRequest.start();
      } catch (IllegalArgumentException e) {
        // Omit Cronet's exception message so an older or wrapped engine cannot leak a raw header
        // value or URL into caller logs.
        if (responseFuture.setException(new InvalidRequestException("Cronet rejected request"))
            && urlRequest != null) {
          urlRequest.cancel();
        }
        return responseFuture;
      }
      if (!responseFuture.isDone()) {
        TimeoutTask timeoutTask = new TimeoutTask(responseFuture, urlRequest);
        ScheduledFuture<?> scheduledTimeout =
            timeoutExecutor.get().schedule(timeoutTask, requestTimeoutMillis, MILLISECONDS);
        responseFuture.addListener(
            () -> {
              timeoutTask.clear();
              scheduledTimeout.cancel(/* mayInterruptIfRunning= */ false);
            },
            directExecutor());
      }
    } catch (RuntimeException | Error t) {
      if (responseFuture.setException(t) && urlRequest != null) {
        urlRequest.cancel();
      }
    }
    return responseFuture;
  }

  private static final class TimeoutTask implements Runnable {
    @Nullable private volatile SettableFuture<HttpResponse> responseFuture;
    @Nullable private volatile UrlRequest urlRequest;

    TimeoutTask(SettableFuture<HttpResponse> responseFuture, UrlRequest urlRequest) {
      this.responseFuture = responseFuture;
      this.urlRequest = urlRequest;
    }

    @Override
    public void run() {
      SettableFuture<HttpResponse> future = responseFuture;
      UrlRequest request = urlRequest;
      clear();
      if (future != null
          && request != null
          && future.setException(new SocketTimeoutException("Request timed out"))) {
        request.cancel();
      }
    }

    void clear() {
      responseFuture = null;
      urlRequest = null;
    }
  }

  private static boolean hasNonEmptyContentType(Map<String, String> headers) {
    for (Map.Entry<String, String> entry : headers.entrySet()) {
      if (Ascii.equalsIgnoreCase(HttpHeaders.CONTENT_TYPE, entry.getKey())
          && !entry.getValue().trim().isEmpty()) {
        return true;
      }
    }
    return false;
  }

  private static final class ByteStringUploadDataProvider extends UploadDataProvider {
    private final ByteString body;
    private int offset;

    ByteStringUploadDataProvider(ByteString body) {
      this.body = body;
    }

    @Override
    public long getLength() {
      return body.size();
    }

    @Override
    public void read(UploadDataSink sink, ByteBuffer target) {
      checkState(target.hasRemaining(), "Upload target buffer has no remaining space");
      checkState(offset < body.size(), "Upload body already fully read");
      int toRead = Math.min(target.remaining(), body.size() - offset);
      body.substring(offset, offset + toRead).copyTo(target);
      offset += toRead;
      sink.onReadSucceeded(false);
    }

    @Override
    public void rewind(UploadDataSink sink) {
      offset = 0;
      sink.onRewindSucceeded();
    }
  }

  private static boolean isHttpsWithHost(URI uri) {
    return Ascii.equalsIgnoreCase(nullToEmpty(uri.getScheme()), "https")
        && !nullToEmpty(uri.getHost()).isEmpty();
  }

  @Nullable
  private static String redirectRejectionReason(
      @Nullable String newLocationUrl, URI initialUri, boolean requireSameOrigin) {
    if (newLocationUrl == null) {
      return "Invalid or non-HTTPS redirect rejected";
    }
    URI targetUri;
    try {
      targetUri = new URI(newLocationUrl);
    } catch (URISyntaxException e) {
      return "Invalid or non-HTTPS redirect rejected";
    }
    if (!isHttpsWithHost(targetUri)) {
      return "Invalid or non-HTTPS redirect rejected";
    }
    if (requireSameOrigin && !hasSameOrigin(initialUri, targetUri)) {
      return "Cross-origin redirect rejected";
    }
    return null;
  }

  private static boolean hasSameOrigin(URI first, URI second) {
    return Ascii.equalsIgnoreCase(nullToEmpty(first.getScheme()), nullToEmpty(second.getScheme()))
        && Ascii.equalsIgnoreCase(nullToEmpty(first.getHost()), nullToEmpty(second.getHost()))
        && effectiveHttpsPort(first) == effectiveHttpsPort(second);
  }

  private static int effectiveHttpsPort(URI uri) {
    return uri.getPort() != -1 ? uri.getPort() : 443;
  }

  private static final class ResponseCallback extends UrlRequest.Callback {
    private final Object lock = new Object();
    private final SettableFuture<HttpResponse> responseFuture;
    private final int maxResponseBytes;
    private final URI initialUri;
    private final boolean requireSameOriginRedirect;

    @GuardedBy("lock")
    private final List<ByteString> chunks = new ArrayList<>();

    @GuardedBy("lock")
    private int bodySize;

    @GuardedBy("lock")
    private boolean responseStarted;

    @GuardedBy("lock")
    private int statusCode;

    @GuardedBy("lock")
    private String contentType = "";

    @GuardedBy("lock")
    private boolean isSuccess;

    ResponseCallback(
        SettableFuture<HttpResponse> responseFuture,
        int maxResponseBytes,
        URI initialUri,
        boolean requireSameOriginRedirect) {
      this.responseFuture = responseFuture;
      this.maxResponseBytes = maxResponseBytes;
      this.initialUri = initialUri;
      this.requireSameOriginRedirect = requireSameOriginRedirect;
    }

    @Override
    public void onRedirectReceived(
        UrlRequest request, UrlResponseInfo info, String newLocationUrl) {
      try {
        if (responseFuture.isDone()) {
          clearChunks();
          request.cancel();
          return;
        }
        String rejectionReason =
            redirectRejectionReason(newLocationUrl, initialUri, requireSameOriginRedirect);
        if (rejectionReason != null) {
          clearChunks();
          responseFuture.setException(new InvalidRequestException(rejectionReason));
          request.cancel();
          return;
        }
        request.followRedirect();
      } catch (RuntimeException | Error t) {
        failFromCallback(request, t, /* cancelRequest= */ true);
      }
    }

    @Override
    public void onResponseStarted(UrlRequest request, UrlResponseInfo info) {
      try {
        if (responseFuture.isDone()) {
          clearChunks();
          request.cancel();
          return;
        }
        int code = info.getHttpStatusCode();
        if (code < 100) {
          clearChunks();
          responseFuture.setException(new IOException("Invalid HTTP response code: " + code));
          request.cancel();
          return;
        }
        String type = contentType(info);
        synchronized (lock) {
          responseStarted = true;
          statusCode = code;
          contentType = type;
          isSuccess = is2xx(code);
        }
        request.read(ByteBuffer.allocateDirect(READ_BUFFER_SIZE_BYTES));
      } catch (RuntimeException | Error t) {
        failFromCallback(request, t, /* cancelRequest= */ true);
      }
    }

    @Override
    public void onReadCompleted(UrlRequest request, UrlResponseInfo info, ByteBuffer byteBuffer) {
      try {
        HttpResponse truncatedErrorResponse = null;
        IOException bodyTooLarge = null;
        boolean shouldCancel = false;
        synchronized (lock) {
          if (responseFuture.isDone()) {
            chunks.clear();
            shouldCancel = true;
          } else {
            byteBuffer.flip();
            int bytesRead = byteBuffer.remaining();
            if (isSuccess) {
              if (bodySize + (long) bytesRead > maxResponseBytes) {
                chunks.clear();
                bodyTooLarge =
                    new IOException("Response body exceeded " + maxResponseBytes + " bytes");
                shouldCancel = true;
              } else if (bytesRead > 0) {
                chunks.add(ByteString.copyFrom(byteBuffer));
                bodySize += bytesRead;
              }
            } else {
              int toCopy = Math.min(bytesRead, MAX_ERROR_BODY_BYTES - bodySize);
              if (toCopy > 0) {
                byteBuffer.limit(byteBuffer.position() + toCopy);
                chunks.add(ByteString.copyFrom(byteBuffer));
                bodySize += toCopy;
              }
              if (bodySize >= MAX_ERROR_BODY_BYTES) {
                truncatedErrorResponse = createResponseLocked(info);
                chunks.clear();
                shouldCancel = true;
              }
            }
          }
        }
        if (bodyTooLarge != null) {
          responseFuture.setException(bodyTooLarge);
          request.cancel();
          return;
        }
        if (truncatedErrorResponse != null) {
          responseFuture.set(truncatedErrorResponse);
          request.cancel();
          return;
        }
        if (shouldCancel) {
          request.cancel();
          return;
        }
        byteBuffer.clear();
        request.read(byteBuffer);
      } catch (RuntimeException | Error t) {
        failFromCallback(request, t, /* cancelRequest= */ true);
      }
    }

    @Override
    public void onSucceeded(UrlRequest request, UrlResponseInfo info) {
      try {
        HttpResponse response;
        synchronized (lock) {
          if (responseFuture.isDone()) {
            chunks.clear();
            return;
          }
          response = createResponseLocked(info);
          chunks.clear();
        }
        responseFuture.set(response);
      } catch (RuntimeException | Error t) {
        failFromCallback(request, t, /* cancelRequest= */ false);
      }
    }

    @Override
    public void onFailed(UrlRequest request, UrlResponseInfo info, CronetException error) {
      try {
        HttpResponse non2xxResponse = null;
        synchronized (lock) {
          if (responseFuture.isDone()) {
            chunks.clear();
            return;
          }
          if (responseStarted && !isSuccess) {
            non2xxResponse = createResponseLocked(info);
          }
          chunks.clear();
        }
        if (non2xxResponse != null) {
          responseFuture.set(non2xxResponse);
        } else {
          responseFuture.setException(error);
        }
      } catch (RuntimeException | Error t) {
        failFromCallback(request, t, /* cancelRequest= */ false);
      }
    }

    @Override
    public void onCanceled(UrlRequest request, UrlResponseInfo info) {
      try {
        clearChunks();
        responseFuture.cancel(/* mayInterruptIfRunning= */ false);
      } catch (RuntimeException | Error t) {
        failFromCallback(request, t, /* cancelRequest= */ false);
      }
    }

    private void failFromCallback(UrlRequest request, Throwable t, boolean cancelRequest) {
      clearChunks();
      responseFuture.setException(t);
      if (cancelRequest) {
        try {
          request.cancel();
        } catch (RuntimeException | Error cancelError) {
          t.addSuppressed(cancelError);
        }
      }
      if (t instanceof Error error) {
        throw error;
      }
    }

    private void clearChunks() {
      synchronized (lock) {
        chunks.clear();
      }
    }

    @GuardedBy("lock")
    private HttpResponse createResponseLocked(@Nullable UrlResponseInfo info) {
      ByteString body = ByteString.copyFrom(chunks);
      if (info != null) {
        // Check receivedByteCount before wasCached(). A 304 revalidation should report the bytes of
        // its headers, not 0.
        long receivedBytes = info.getReceivedByteCount();
        if (receivedBytes > 0) {
          return HttpResponse.create(statusCode, contentType, body, receivedBytes);
        }
        if (info.wasCached()) {
          return HttpResponse.create(statusCode, contentType, body, 0);
        }
      }
      return HttpResponse.create(statusCode, contentType, body);
    }

    private static boolean is2xx(int statusCode) {
      return statusCode >= 200 && statusCode < 300;
    }

    private static String contentType(UrlResponseInfo info) {
      String contentType = "";
      for (Map.Entry<String, String> header : info.getAllHeadersAsList()) {
        if (Ascii.equalsIgnoreCase(HttpHeaders.CONTENT_TYPE, header.getKey())) {
          contentType = nullToEmpty(header.getValue());
        }
      }
      return contentType;
    }
  }
}
