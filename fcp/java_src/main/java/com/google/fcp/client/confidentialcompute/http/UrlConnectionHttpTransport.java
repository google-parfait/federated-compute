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
package com.google.fcp.client.confidentialcompute.http;

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkNotNull;
import static com.google.common.base.Strings.nullToEmpty;
import static com.google.common.util.concurrent.Futures.immediateFailedFuture;
import static com.google.common.util.concurrent.Futures.immediateFuture;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;

import com.google.common.base.Ascii;
import com.google.common.io.ByteStreams;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.SettableFuture;
import com.google.protobuf.ByteString;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.CookieHandler;
import java.net.HttpURLConnection;
import java.net.MalformedURLException;
import java.net.URI;
import java.net.URL;
import java.time.Duration;
import java.util.Map;
import java.util.concurrent.Executor;
import java.util.concurrent.RejectedExecutionException;

/**
 * {@link HttpTransport} that sends each request over an {@link HttpURLConnection} opened by an
 * {@link HttpUrlConnectionEngine}. Default below API 34 or when {@code HttpEngine} is unavailable.
 * Pass {@link HttpUrlConnectionEngine#DEFAULT} for the platform HTTP stack, or a custom engine for
 * stacks that expose {@code HttpURLConnection} (such as Cronet's {@code openConnection}).
 *
 * <p>Refuses to run while a system-wide {@link CookieHandler} is installed, and refuses URLs that
 * are not HTTPS (HTTP to {@code localhost} is allowed for tests). Either way the returned future
 * fails with an {@link InvalidRequestException}.
 *
 * <p>Connect and read timeouts default to 10 s and 30 s and can be set at construction. HTTP-level
 * {@code Content-Encoding: gzip} is left to the {@code HttpURLConnection}, which also enforces
 * {@code Content-Length} framing. A connection whose response was read to the end is left open for
 * reuse.
 *
 * <p>{@code HttpURLConnection} blocks, so each request occupies one thread of the transport's
 * executor from start to end. Cancelling the returned {@link ListenableFuture} while the request is
 * in flight disconnects the connection. With the one-argument constructor the request runs on the
 * thread that calls {@link #execute}, which returns a future that is already done; there is then
 * nothing to cancel.
 */
public final class UrlConnectionHttpTransport implements HttpTransport {

  // Conservative defaults; the protocol requests are small and the upload has its own retry at the
  // scheduler.
  private static final Duration DEFAULT_CONNECT_TIMEOUT = Duration.ofSeconds(10);
  private static final Duration DEFAULT_READ_TIMEOUT = Duration.ofSeconds(30);
  private static final Duration MIN_TIMEOUT = Duration.ofMillis(1);
  private static final Duration MAX_TIMEOUT = Duration.ofMillis(Integer.MAX_VALUE);

  private final HttpUrlConnectionEngine engine;
  private final Executor executor;
  private final int connectTimeoutMs;
  private final int readTimeoutMs;
  private final boolean cachesResources;

  /**
   * Creates a transport using {@code engine} on {@code executor} with the given connect and read
   * timeouts.
   *
   * <p>Pass {@code cachesResources = true} only if {@code engine} has an HTTP cache. When true,
   * {@code setUseCaches} is enabled only for {@link HttpRequest#cacheable()} requests; when false,
   * caching is disabled on every request. {@link HttpURLConnection} does not expose wire bytes or
   * cache hits, so {@link HttpResponse#receivedByteCount()} is always empty.
   */
  public UrlConnectionHttpTransport(
      HttpUrlConnectionEngine engine,
      Executor executor,
      Duration connectTimeout,
      Duration readTimeout,
      boolean cachesResources) {
    this.engine = checkNotNull(engine, "engine must not be null");
    this.executor = checkNotNull(executor, "executor must not be null");
    this.connectTimeoutMs = toTimeoutMillis(connectTimeout, "connectTimeout");
    this.readTimeoutMs = toTimeoutMillis(readTimeout, "readTimeout");
    this.cachesResources = cachesResources;
  }

  /**
   * Creates a transport that opens its connections with {@code engine} on {@code executor} with the
   * given connect and read timeouts.
   */
  public UrlConnectionHttpTransport(
      HttpUrlConnectionEngine engine,
      Executor executor,
      Duration connectTimeout,
      Duration readTimeout) {
    this(engine, executor, connectTimeout, readTimeout, /* cachesResources= */ false);
  }

  /**
   * Creates a transport using {@code engine} on {@code executor} with default timeouts (10 s
   * connect, 30 s read). Pass {@code cachesResources = true} only if {@code engine} has an HTTP
   * cache; see the five-argument constructor for caching behavior.
   */
  public UrlConnectionHttpTransport(
      HttpUrlConnectionEngine engine, Executor executor, boolean cachesResources) {
    this(engine, executor, DEFAULT_CONNECT_TIMEOUT, DEFAULT_READ_TIMEOUT, cachesResources);
  }

  /**
   * Creates a transport that opens its connections with {@code engine} on {@code executor} with the
   * default timeouts (10 s connect, 30 s read).
   */
  public UrlConnectionHttpTransport(HttpUrlConnectionEngine engine, Executor executor) {
    this(engine, executor, /* cachesResources= */ false);
  }

  /**
   * Creates a transport that opens its connections with {@code engine} on the calling thread with
   * the default timeouts (10 s connect, 30 s read).
   */
  public UrlConnectionHttpTransport(HttpUrlConnectionEngine engine) {
    this(engine, directExecutor());
  }

  @Override
  public boolean cachesResources() {
    return cachesResources;
  }

  private static int toTimeoutMillis(Duration timeout, String name) {
    checkNotNull(timeout, "%s must not be null", name);
    // HttpURLConnection reads a 0 ms timeout as no timeout.
    checkArgument(
        timeout.compareTo(MIN_TIMEOUT) >= 0, "%s must be at least 1 ms: %s", name, timeout);
    return timeout.compareTo(MAX_TIMEOUT) >= 0 ? Integer.MAX_VALUE : (int) timeout.toMillis();
  }

  @Override
  public ListenableFuture<HttpResponse> execute(HttpRequest request) {
    checkNotNull(request, "request must not be null");
    URL url;
    try {
      checkNoCookieHandler();
      url = toHttpsUrl(request.uri());
    } catch (InvalidRequestException e) {
      return immediateFailedFuture(e);
    }

    if (directExecutor().equals(executor)) {
      try {
        return immediateFuture(executeBlocking(openAndConfigure(url, request), request));
      } catch (Throwable t) {
        return immediateFailedFuture(t);
      }
    }

    SettableFuture<HttpResponse> responseFuture = SettableFuture.create();
    try {
      executor.execute(() -> run(url, request, responseFuture));
    } catch (RejectedExecutionException e) {
      responseFuture.setException(e);
    }
    return responseFuture;
  }

  private void run(URL url, HttpRequest request, SettableFuture<HttpResponse> responseFuture) {
    if (responseFuture.isCancelled()) {
      return;
    }
    HttpResponse response;
    try {
      HttpURLConnection connection = openAndConfigure(url, request);
      responseFuture.addListener(
          () -> {
            if (responseFuture.isCancelled()) {
              connection.disconnect();
            }
          },
          directExecutor());
      // A disconnected HttpURLConnection connects again when it is used, so do not use it.
      if (responseFuture.isCancelled()) {
        return;
      }
      response = executeBlocking(connection, request);
    } catch (Throwable t) {
      // Match Futures.submit so execute() always completes the future, including on Errors.
      responseFuture.setException(t);
      return;
    }
    responseFuture.set(response);
  }

  private HttpURLConnection openAndConfigure(URL url, HttpRequest request) throws IOException {
    HttpURLConnection connection = engine.openConnection(url);
    // Set up the connection before a cancellation can disconnect it from another thread:
    // HttpURLConnection's setters are not thread-safe.
    boolean configured = false;
    try {
      configure(connection, request);
      configured = true;
    } finally {
      if (!configured) {
        connection.disconnect();
      }
    }
    return connection;
  }

  /**
   * Accepts HTTPS URIs, and HTTP to localhost for tests. The exception does not carry the URI,
   * which can carry tokens.
   */
  // MalformedURLException's message can carry the URI, which may contain tokens.
  @SuppressWarnings("UnusedException")
  private static URL toHttpsUrl(URI uri) throws InvalidRequestException {
    String scheme = nullToEmpty(uri.getScheme());
    String host = nullToEmpty(uri.getHost());
    boolean allowed =
        (Ascii.equalsIgnoreCase(scheme, "https") && !host.isEmpty())
            || (Ascii.equalsIgnoreCase(scheme, "http")
                && Ascii.equalsIgnoreCase(host, "localhost"));
    if (!allowed) {
      throw new InvalidRequestException("Request URL is not HTTPS");
    }
    try {
      return uri.toURL();
    } catch (MalformedURLException e) {
      throw new InvalidRequestException("Malformed request URL");
    }
  }

  private void configure(HttpURLConnection connection, HttpRequest request) throws IOException {
    connection.setRequestMethod(request.method());
    if (!request.body().isEmpty()) {
      connection.setDoOutput(true);
      connection.setFixedLengthStreamingMode(request.body().size());
    }
    connection.setConnectTimeout(connectTimeoutMs);
    connection.setReadTimeout(readTimeoutMs);
    connection.setUseCaches(cachesResources && request.cacheable());
    connection.setInstanceFollowRedirects(true);
    for (Map.Entry<String, String> entry : request.headers().entrySet()) {
      connection.setRequestProperty(entry.getKey(), entry.getValue());
    }
  }

  private HttpResponse executeBlocking(HttpURLConnection connection, HttpRequest request)
      throws IOException {
    boolean responseConsumed = false;

    try {
      ByteString requestBody = request.body();
      if (!requestBody.isEmpty()) {
        try (OutputStream os = connection.getOutputStream();
            InputStream is = requestBody.newInput()) {
          // Not requestBody.writeTo(os): LiteralByteString.writeTo copies the entire backing
          // byte[] via toByteArray(), which spikes heap on multi-MiB upload payloads. Not
          // ByteStreams.copy: its buffer is always 8 KiB, while most requests are a few hundred
          // bytes.
          byte[] buffer = new byte[Math.min(requestBody.size(), 8192)];
          int read;
          while ((read = is.read(buffer)) != -1) {
            os.write(buffer, 0, read);
          }
        }
      }

      int responseCode = connection.getResponseCode();
      if (responseCode < 100) {
        throw new IOException("Invalid HTTP response code: " + responseCode);
      }
      if (responseCode >= 200 && responseCode < 300) {
        ByteString body;
        try (InputStream is = connection.getInputStream()) {
          body = readBody(is, connection.getContentLength(), request.maxResponseBytes());
        }
        responseConsumed = true;
        return HttpResponse.create(responseCode, nullToEmpty(connection.getContentType()), body);
      }
      ByteString errorBody = ByteString.EMPTY;
      try (InputStream err = connection.getErrorStream()) {
        if (err != null) {
          errorBody = ByteString.readFrom(ByteStreams.limit(err, MAX_ERROR_BODY_BYTES));
        }
      } catch (IOException ignored) {
        // The status code is what matters; report the response without its body.
      }
      return HttpResponse.create(responseCode, nullToEmpty(connection.getContentType()), errorBody);
    } finally {
      // A connection whose response body was read to EOF goes back to the platform's keep-alive
      // pool; disconnect() would close the socket instead. Error responses (whose body may be cut
      // off at MAX_ERROR_BODY_BYTES) and failures are still disconnected.
      if (!responseConsumed) {
        connection.disconnect();
      }
    }
  }

  // A cookie is a server-assigned identifier that would link a device's check-ins and uploads
  // across rounds. HttpURLConnection consults the process-wide CookieHandler on every request and
  // has no per-connection opt-out, so refuse to run while one is installed.
  private static void checkNoCookieHandler() throws InvalidRequestException {
    if (CookieHandler.getDefault() != null) {
      throw new InvalidRequestException(
          "A system-wide java.net.CookieHandler is installed; the confidential compute client must"
              + " not send or store cookies");
    }
  }

  /**
   * Reads {@code is} to EOF. {@code contentLength} is only a hint: an {@code HttpURLConnection}
   * that decodes {@code Content-Encoding} may still report the encoded {@code Content-Length}, so
   * the stream can be longer or shorter than the header says.
   */
  private static ByteString readBody(InputStream is, int contentLength, int maxBytes)
      throws IOException {
    if (contentLength > maxBytes) {
      throw new IOException("Response body exceeded " + maxBytes + " bytes");
    }
    // Not ByteStreams.copy, for two reasons. The cap is checked as bytes arrive, so an oversized
    // body fails without being buffered. And a body that fits in the first buffer becomes one flat
    // ByteString; a multi-chunk ByteString makes every proto parse of it allocate a 4 KiB
    // CodedInputStream buffer.
    int initialBufferSize =
        (int)
            Math.min(
                (long) maxBytes + 1,
                contentLength >= 0 ? Math.min((long) contentLength + 1, 8192) : 8192);
    byte[] buffer = new byte[initialBufferSize];
    int buffered = 0;
    while (buffered < buffer.length) {
      int read = is.read(buffer, buffered, buffer.length - buffered);
      if (read == -1) {
        return buffered == 0 ? ByteString.EMPTY : ByteString.copyFrom(buffer, 0, buffered);
      }
      buffered += read;
      if (buffered > maxBytes) {
        throw new IOException("Response body exceeded " + maxBytes + " bytes");
      }
    }
    // Larger responses (or responses whose Content-Length under-reported a decoded body) spill into
    // a ByteString.Output sized from the hint when available.
    ByteString.Output out =
        ByteString.newOutput(
            contentLength > buffered ? contentLength : Math.max(buffered * 2, 8192));
    out.write(buffer, 0, buffered);
    if (buffer.length < 8192) {
      buffer = new byte[8192];
    }
    long totalBytes = buffered;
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
