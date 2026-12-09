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
package com.google.fcp.client.confidentialcompute.internal.http;

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkNotNull;
import static com.google.common.base.Strings.nullToEmpty;
import static com.google.common.util.concurrent.Futures.immediateFailedFuture;
import static com.google.common.util.concurrent.Futures.immediateFuture;

import androidx.annotation.Nullable;
import androidx.annotation.VisibleForTesting;
import com.google.common.base.Ascii;
import com.google.common.collect.ImmutableMap;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.fcp.client.confidentialcompute.http.HttpRequest;
import com.google.fcp.client.confidentialcompute.http.HttpResponse;
import com.google.fcp.client.confidentialcompute.http.HttpTransport;
import com.google.fcp.client.confidentialcompute.http.InvalidRequestException;
import com.google.fcp.client.confidentialcompute.internal.cache.ResourceCache;
import com.google.protobuf.ByteString;
import java.io.IOException;
import java.io.InputStream;
import java.net.MalformedURLException;
import java.net.URI;
import java.net.URISyntaxException;
import java.time.Duration;
import java.util.Iterator;
import java.util.Map;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executor;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.atomic.AtomicLong;
import java.util.zip.GZIPInputStream;

/**
 * The HTTP client of the confidential compute protocol, on top of an {@link HttpTransport}.
 *
 * <p>The transport sends one request and returns a future for the response. This class handles the
 * parts that are the same for every transport. It checks the URL, sets the protocol's {@code
 * Content-Type}, turns a non-2xx status into an {@link FcpHttpException}, gunzips a body whose
 * Content-Type ends in {@code +gzip}, and caps the response size.
 *
 * <p>{@link #post}, {@link #get}, and {@link #getResource} return a future without holding a thread
 * while a request is in flight. Most requests run on the calling thread; when a {@link
 * ResourceCache} is set and the request is cacheable, {@link #getResource} checks the cache and
 * sends misses on the executor.
 *
 * <p>Responses are processed, and the cache is read and written, on the executor passed to the
 * constructor. They are never processed on the transport's callback thread.
 *
 * <p>Errors fail the returned future. A non-2xx status fails it with {@link FcpHttpException}, a
 * refused URL with {@link InvalidRequestException}, and anything else with the transport's
 * exception.
 * Cancelling the returned future cancels the transport's future.
 *
 * <p>Behaviour follows the C++ {@code HttpClient} contract and {@code
 * in_memory_request_response.cc}: HTTPS only (plus {@code http://localhost} for tests), no caching
 * except for {@linkplain HttpRequest#cacheable() cacheable} resource GETs, redirects followed, a
 * body whose Content-Type ends with {@code +gzip} is gunzipped, and no {@code Accept} header is
 * sent. The no-cookie rule of that contract is the transport's to keep; see {@link HttpTransport}.
 *
 * <p>Deliberate differences from the C++ client:
 *
 * <ul>
 *   <li>Request bodies are not gzip-compressed (the protocol requests are small and the upload
 *       payload is already encrypted).
 *   <li>HTTP-level {@code Content-Encoding: gzip} is left to the transport.
 *   <li>There is no built-in retry loop (PrivateLogger uploads are themselves periodic).
 *   <li>The resource cache is optional. It is one SQLite database instead of one file per entry.
 *       See {@link ResourceCache}.
 *   <li>Timeouts are fixed by the transport.
 *   <li>Response bodies are capped at 16 MiB (they are buffered in the app heap, and the cap also
 *       bounds gzip inflation) while {@code Content-Length} framing is left to the transport rather
 *       than re-checked here.
 * </ul>
 *
 * <p>Tracks bytes sent and received for diagnostic events; see {@link #bytesUploaded} and {@link
 * #bytesDownloaded}.
 */
public final class FcpHttpClient {

  private static final int MAX_ERROR_BODY_CHARS = 512;
  private static final String CLIENT_DECODED_GZIP_SUFFIX = "+gzip";

  private static final int MAX_RESPONSE_BYTES = 16 * 1024 * 1024;

  private final HttpTransport transport;
  private final Executor executor;
  @Nullable private final ResourceCache resourceCache;
  private final int maxResponseBytes;
  private final AtomicLong bytesUploaded = new AtomicLong();
  private final AtomicLong bytesDownloaded = new AtomicLong();

  /**
   * Creates a client that sends its requests with {@code transport}, processes the responses on
   * {@code executor} and caches nothing.
   */
  public FcpHttpClient(HttpTransport transport, Executor executor) {
    this(transport, executor, /* resourceCache= */ null);
  }

  /**
   * Creates a client that sends its requests with {@code transport} and processes the responses on
   * {@code executor}. If {@code resourceCache} is not null, {@link #getResource} uses it, also on
   * {@code executor}.
   */
  public FcpHttpClient(
      HttpTransport transport, Executor executor, @Nullable ResourceCache resourceCache) {
    this(transport, executor, resourceCache, MAX_RESPONSE_BYTES);
  }

  @VisibleForTesting
  FcpHttpClient(HttpTransport transport, Executor executor, int maxResponseBytes) {
    this(transport, executor, /* resourceCache= */ null, maxResponseBytes);
  }

  @VisibleForTesting
  FcpHttpClient(
      HttpTransport transport,
      Executor executor,
      @Nullable ResourceCache resourceCache,
      int maxResponseBytes) {
    this.transport = checkNotNull(transport, "transport must not be null");
    this.executor = checkNotNull(executor, "executor must not be null");
    this.resourceCache = resourceCache;
    checkArgument(maxResponseBytes > 0, "maxResponseBytes (%s) must be positive", maxResponseBytes);
    this.maxResponseBytes = maxResponseBytes;
  }

  /** Sends a protocol POST and returns the 2xx body; non-2xx is an FcpHttpException. */
  public ListenableFuture<ByteString> post(
      String urlString, ByteString requestBody, Map<String, String> extraHeaders) {
    return execute("POST", urlString, requestBody, extraHeaders, /* cacheable= */ false);
  }

  /** Sends a protocol GET and returns the 2xx body; non-2xx is an FcpHttpException. */
  public ListenableFuture<ByteString> get(String urlString, Map<String, String> extraHeaders) {
    return execute("GET", urlString, /* requestBody= */ null, extraHeaders, /* cacheable= */ false);
  }

  /**
   * Fetches a {@code Resource} URI.
   *
   * <ul>
   *   <li>If {@code cacheId} is empty or {@code maxAge} is not positive, downloads without caching
   *       and skips {@code resourceCache}.
   *   <li>Otherwise, if {@code resourceCache} is null, marks the request cacheable for the
   *       transport's HTTP cache.
   *   <li>Otherwise, returns an unexpired {@code resourceCache} entry for {@code cacheId}. On a
   *       miss, downloads with {@code cacheable = false} (to avoid double caching) and stores the
   *       unzipped body for {@code maxAge}.
   * </ul>
   */
  public ListenableFuture<ByteString> getResource(
      String urlString, String cacheId, Duration maxAge) {
    checkNotNull(cacheId, "cacheId must not be null");
    checkNotNull(maxAge, "maxAge must not be null");
    boolean cacheable = !cacheId.isEmpty() && !maxAge.isNegative() && !maxAge.isZero();
    if (!cacheable) {
      return execute(
          "GET",
          urlString,
          /* requestBody= */ null,
          /* extraHeaders= */ ImmutableMap.of(),
          /* cacheable= */ false);
    }
    ResourceCache cache = resourceCache;
    if (cache == null) {
      return execute(
          "GET",
          urlString,
          /* requestBody= */ null,
          /* extraHeaders= */ ImmutableMap.of(),
          /* cacheable= */ true);
    }
    // The cache blocks on SQLite, so it is read and written on the executor. Download misses with
    // cacheable = false so a custom transport never double-caches alongside SQLite.
    try {
      return Futures.submitAsync(
          () -> {
            ByteString cached = cache.get(cacheId);
            if (cached != null && cached.size() <= maxResponseBytes) {
              return immediateFuture(cached);
            }
            return Futures.transform(
                execute(
                    "GET",
                    urlString,
                    /* requestBody= */ null,
                    /* extraHeaders= */ ImmutableMap.of(),
                    /* cacheable= */ false),
                downloaded -> {
                  cache.put(cacheId, downloaded, maxAge);
                  return downloaded;
                },
                executor);
          },
          executor);
    } catch (RejectedExecutionException e) {
      return immediateFailedFuture(e);
    }
  }

  /**
   * Request body bytes of the requests the transport completed since this client was created. The
   * counter never resets: callers measure one phase as the difference between two readings, which
   * is what {@link NetworkPhase} does.
   */
  public long bytesUploaded() {
    return bytesUploaded.get();
  }

  /**
   * Cumulative bytes downloaded across all transport responses, including non-2xx responses. Uses
   * {@link HttpResponse#receivedByteCount()} when present (wire bytes, or 0 on a local cache hit,
   * matching {@code HttpRequestHandle::TotalSentReceivedBytes} in {@code
   * fcp/client/http/http_client.h}); otherwise uses {@code response.body().size()} before {@code
   * +gzip} decoding. Never resets.
   */
  public long bytesDownloaded() {
    return bytesDownloaded.get();
  }

  /** Inflates a gzip body; also used by the fetcher for gzip-compressed inline resources. */
  public ByteString gunzip(ByteString compressed) throws IOException {
    try (GZIPInputStream gzipIn = new GZIPInputStream(compressed.newInput())) {
      return readStream(gzipIn, maxResponseBytes);
    }
  }

  /**
   * Parses and checks {@code urlString}, allowing only HTTPS, plus {@code http://localhost} for
   * local test servers, as {@code InMemoryHttpRequest::Create} in {@code
   * fcp/client/http/in_memory_request_response.cc} does.
   *
   * <p>The parse exceptions' messages contain the full, unredacted URL, so the cause attached to
   * the thrown exception is a copy of the same type built from the redacted URL (see {@link
   * #malformedUrl}).
   */
  private static URI checkHttpsUrl(String urlString) throws InvalidRequestException {
    URI uri;
    try {
      uri = new URI(urlString);
    } catch (URISyntaxException e) {
      String redactedUrl = UrlRedaction.redact(urlString);
      // The index still refers to the original URL.
      throw malformedUrl(
          redactedUrl, new URISyntaxException(redactedUrl, e.getReason(), e.getIndex()), e);
    }
    String scheme = nullToEmpty(uri.getScheme());
    String host = nullToEmpty(uri.getHost());
    boolean allowed =
        (Ascii.equalsIgnoreCase(scheme, "https") && !host.isEmpty())
            || (Ascii.equalsIgnoreCase(scheme, "http")
                && Ascii.equalsIgnoreCase(host, "localhost"));
    if (!allowed) {
      throw new InvalidRequestException(
          "Non-HTTPS URL rejected: " + UrlRedaction.redact(urlString));
    }
    try {
      var unused = uri.toURL();
    } catch (MalformedURLException e) {
      String redactedUrl = UrlRedaction.redact(urlString);
      throw malformedUrl(redactedUrl, new MalformedURLException(redactedUrl), e);
    }
    return uri;
  }

  /**
   * Returns the exception thrown for an unparseable URL, with {@code redactedCause} as its cause.
   * {@code redactedCause} is a copy of {@code cause} without the raw URL; it takes over {@code
   * cause}'s stack trace.
   */
  private static InvalidRequestException malformedUrl(
      String redactedUrl, Exception redactedCause, Exception cause) {
    redactedCause.setStackTrace(cause.getStackTrace());
    return new InvalidRequestException("Malformed request URL: " + redactedUrl, redactedCause);
  }

  /**
   * Hands the request to the transport on the calling thread and returns a future for the decoded
   * 2xx body. {@link #readResponse} runs on the executor once the transport's future is done.
   */
  private ListenableFuture<ByteString> execute(
      String method,
      String urlString,
      @Nullable ByteString requestBody,
      Map<String, String> extraHeaders,
      boolean cacheable) {
    URI uri;
    try {
      uri = checkHttpsUrl(urlString);
    } catch (InvalidRequestException e) {
      return immediateFailedFuture(e);
    }
    ByteString body = requestBody != null ? requestBody : ByteString.EMPTY;
    Map<String, String> headers;
    if (body.isEmpty() || hasContentType(extraHeaders)) {
      headers = extraHeaders;
    } else {
      ImmutableMap.Builder<String, String> builder =
          ImmutableMap.builderWithExpectedSize(extraHeaders.size() + 1);
      builder.put("Content-Type", "application/x-protobuf");
      builder.putAll(extraHeaders);
      headers = builder.buildOrThrow();
    }

    ListenableFuture<HttpResponse> responseFuture;
    try {
      responseFuture =
          checkNotNull(
              transport.execute(
                  HttpRequest.create(method, uri, headers, body, maxResponseBytes, cacheable)),
              "HttpTransport.execute() returned null");
    } catch (RuntimeException e) {
      return immediateFailedFuture(e);
    }
    // Cancelling the combined future cancels responseFuture.
    return Futures.whenAllComplete(responseFuture)
        .call(() -> readResponse(method, urlString, body.size(), responseFuture), executor);
  }

  /**
   * Counts the bytes of a finished request and returns its decoded 2xx body. Throws {@link
   * FcpHttpException} for a non-2xx status. If the transport's future failed, rethrows its error
   * (see {@link #getDone}).
   */
  private ByteString readResponse(
      String method,
      String urlString,
      int requestBodySize,
      ListenableFuture<HttpResponse> responseFuture)
      throws IOException {
    HttpResponse response = getDone(responseFuture);
    bytesUploaded.addAndGet(requestBodySize);
    bytesDownloaded.addAndGet(response.receivedByteCount().orElse(response.body().size()));

    int statusCode = response.statusCode();
    if (statusCode < 200 || statusCode >= 300) {
      ByteString errorBody = response.body();
      String errorText =
          errorBody.isEmpty()
              ? "none"
              : truncate(
                  errorBody
                      .substring(0, Math.min(errorBody.size(), HttpTransport.MAX_ERROR_BODY_BYTES))
                      .toStringUtf8());
      throw new FcpHttpException(
          statusCode,
          String.format(
              "HTTP %s to %s failed with code %d. Error: %s",
              method, UrlRedaction.redact(urlString), statusCode, errorText));
    }
    if (response.body().size() > maxResponseBytes) {
      throw new IOException("Response body exceeded " + maxResponseBytes + " bytes");
    }
    if (Ascii.toLowerCase(response.contentType()).endsWith(CLIENT_DECODED_GZIP_SUFFIX)) {
      return gunzip(response.body());
    }
    return response.body();
  }

  /**
   * Returns the result of the transport's future, which must be done. An {@link IOException} or
   * unchecked exception from the future is rethrown as is.
   */
  private static HttpResponse getDone(ListenableFuture<HttpResponse> future) throws IOException {
    try {
      return checkNotNull(Futures.getDone(future), "HttpTransport.execute() completed with null");
    } catch (CancellationException e) {
      throw new IOException("HTTP request was cancelled", e);
    } catch (ExecutionException e) {
      Throwable cause = e.getCause();
      if (cause instanceof IOException ioException) {
        throw ioException;
      }
      if (cause instanceof RuntimeException runtimeException) {
        throw runtimeException;
      }
      if (cause instanceof Error error) {
        throw error;
      }
      throw new IOException("HTTP request failed", cause);
    }
  }

  /**
   * Puts {@code name -> value} into {@code headers}, removing any existing entry whose name matches
   * {@code name} case-insensitively so callback-based transports do not send duplicate headers.
   */
  public static void putHeader(Map<String, String> headers, String name, String value) {
    if (!headers.isEmpty()) {
      for (Iterator<String> it = headers.keySet().iterator(); it.hasNext(); ) {
        if (Ascii.equalsIgnoreCase(it.next(), name)) {
          it.remove();
        }
      }
    }
    headers.put(name, value);
  }

  /** Merges {@code overrides} into {@code headers}, replacing existing names case-insensitively. */
  public static void putAllHeaders(Map<String, String> headers, Map<String, String> overrides) {
    for (Map.Entry<String, String> entry : overrides.entrySet()) {
      putHeader(headers, entry.getKey(), entry.getValue());
    }
  }

  /** Header names are case-insensitive, and a transport sends every entry it is given. */
  private static boolean hasContentType(Map<String, String> headers) {
    for (String name : headers.keySet()) {
      if (Ascii.equalsIgnoreCase(name, "Content-Type")) {
        return true;
      }
    }
    return false;
  }

  private static String truncate(String s) {
    return s.length() <= MAX_ERROR_BODY_CHARS ? s : s.substring(0, MAX_ERROR_BODY_CHARS) + "...";
  }

  private static ByteString readStream(InputStream is, int maxBytes) throws IOException {
    // Check the cap as bytes arrive so a gzip bomb fails without being inflated into memory.
    byte[] buffer = new byte[8192];
    ByteString.Output out = ByteString.newOutput(Math.min(maxBytes, 1024));
    long totalBytes = 0;
    int read;
    while ((read = is.read(buffer)) != -1) {
      totalBytes += read;
      if (totalBytes > maxBytes) {
        throw new IOException("Response body exceeded " + maxBytes + " bytes");
      }
      out.write(buffer, 0, read);
    }
    return out.toByteString();
  }
}
