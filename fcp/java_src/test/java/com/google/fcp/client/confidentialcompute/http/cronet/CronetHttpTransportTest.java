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

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.fcp.client.confidentialcompute.http.HttpRequest;
import com.google.fcp.client.confidentialcompute.http.HttpResponse;
import com.google.fcp.client.confidentialcompute.http.HttpTransport;
import com.google.fcp.client.confidentialcompute.http.InvalidRequestException;
import com.google.protobuf.ByteString;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.net.SocketTimeoutException;
import java.net.URI;
import java.nio.ByteBuffer;
import java.time.Duration;
import java.util.AbstractMap.SimpleImmutableEntry;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.AbstractExecutorService;
import java.util.concurrent.Callable;
import java.util.concurrent.Delayed;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executor;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.TimeUnit;
import org.chromium.net.CronetEngine;
import org.chromium.net.CronetException;
import org.chromium.net.UploadDataProvider;
import org.chromium.net.UploadDataSink;
import org.chromium.net.UrlRequest;
import org.chromium.net.UrlResponseInfo;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

public final class CronetHttpTransportTest {

  private static final int MAX_RESPONSE_BYTES = 1024;
  private static final Duration TIMEOUT = Duration.ofSeconds(15);

  private final CronetEngine engine = mock(CronetEngine.class);
  private final FakeScheduledExecutorService timeoutExecutor = new FakeScheduledExecutorService();
  private final ExecutorService callbackExecutor = Executors.newSingleThreadExecutor();
  private CronetHttpTransport transport;

  private FakeUrlRequest lastRequest;
  private RuntimeException builderException;
  private Throwable startException;
  private Runnable onStartAction;

  @Before
  public void setUp() {
    when(engine.getVersionString()).thenReturn("Cronet/143.0");
    transport =
        new CronetHttpTransport(
            CronetHttpTransportDeps.builder()
                .setEngine(engine)
                .setCallbackExecutor(callbackExecutor)
                .setTimeoutExecutor(timeoutExecutor)
                .setRequestTimeout(TIMEOUT)
                .build());
    when(engine.newUrlRequestBuilder(
            anyString(), any(UrlRequest.Callback.class), any(Executor.class)))
        .thenAnswer(invocation -> {
          if (builderException != null) {
            throw builderException;
          }
          String url = invocation.getArgument(0);
          UrlRequest.Callback callback = invocation.getArgument(1);
          Executor executor = invocation.getArgument(2);
          return new FakeUrlRequestBuilder(url, callback, executor);
        });
  }

  @After
  public void tearDown() {
    callbackExecutor.shutdownNow();
  }

  private static HttpRequest get(String url) {
    return HttpRequest.create(
        "GET", URI.create(url), ImmutableMap.of(), ByteString.EMPTY, MAX_RESPONSE_BYTES);
  }

  private static UrlResponseInfo responseInfo(
      int statusCode, List<Map.Entry<String, String>> headers) {
    UrlResponseInfo info = mock(UrlResponseInfo.class);
    when(info.getHttpStatusCode()).thenReturn(statusCode);
    when(info.getAllHeadersAsList()).thenReturn(headers);
    return info;
  }

  private static UrlResponseInfo responseInfo(int statusCode) {
    return responseInfo(statusCode, ImmutableList.of());
  }

  @Test
  public void cachesResources_reflectsDeps() {
    CronetHttpTransport defaultTransport =
        new CronetHttpTransport(
            CronetHttpTransportDeps.builder()
                .setEngine(engine)
                .setCallbackExecutor(callbackExecutor)
                .build());
    CronetHttpTransport uncachedTransport =
        new CronetHttpTransport(
            CronetHttpTransportDeps.builder()
                .setEngine(engine)
                .setCallbackExecutor(callbackExecutor)
                .setCachesResources(false)
                .build());
    CronetHttpTransport cachedTransport =
        new CronetHttpTransport(
            CronetHttpTransportDeps.builder()
                .setEngine(engine)
                .setCallbackExecutor(callbackExecutor)
                .setCachesResources(true)
                .build());
    CronetHttpTransport cachedWithScheduler =
        new CronetHttpTransport(
            CronetHttpTransportDeps.builder()
                .setEngine(engine)
                .setCallbackExecutor(callbackExecutor)
                .setCachesResources(true)
                .setTimeoutExecutor(timeoutExecutor)
                .build());

    assertThat(defaultTransport.cachesResources()).isFalse();
    assertThat(uncachedTransport.cachesResources()).isFalse();
    assertThat(cachedTransport.cachesResources()).isTrue();
    assertThat(cachedWithScheduler.cachesResources()).isTrue();
  }

  @Test
  public void execute_withCachingAndTimeoutExecutor_usesBoth() {
    CronetHttpTransport cachingTransport =
        new CronetHttpTransport(
            CronetHttpTransportDeps.builder()
                .setEngine(engine)
                .setCallbackExecutor(callbackExecutor)
                .setCachesResources(true)
                .setTimeoutExecutor(timeoutExecutor)
                .build());
    HttpRequest cacheableRequest =
        HttpRequest.create(
            "GET",
            URI.create("https://example.com/resource"),
            ImmutableMap.of(),
            ByteString.EMPTY,
            MAX_RESPONSE_BYTES,
            /* cacheable= */ true);

    ListenableFuture<HttpResponse> future = cachingTransport.execute(cacheableRequest);

    assertThat(lastRequest.cacheDisabled).isFalse();
    assertThat(timeoutExecutor.lastDelayMillis).isEqualTo(Duration.ofSeconds(60).toMillis());
    future.cancel(false);
  }

  @Test
  public void execute_caching_enabledOnlyWhenTransportCachesAndRequestIsCacheable()
      throws Exception {
    CronetHttpTransport cachingTransport =
        new CronetHttpTransport(
            CronetHttpTransportDeps.builder()
                .setEngine(engine)
                .setCallbackExecutor(callbackExecutor)
                .setCachesResources(true)
                .setTimeoutExecutor(timeoutExecutor)
                .setRequestTimeout(TIMEOUT)
                .build());
    HttpRequest cacheableRequest =
        HttpRequest.create(
            "GET",
            URI.create("https://example.com/resource"),
            ImmutableMap.of(),
            ByteString.EMPTY,
            MAX_RESPONSE_BYTES,
            /* cacheable= */ true);

    ListenableFuture<HttpResponse> f1 = cachingTransport.execute(cacheableRequest);
    assertThat(lastRequest.cacheDisabled).isFalse();
    f1.cancel(false);

    ListenableFuture<HttpResponse> f2 =
        cachingTransport.execute(get("https://example.com/non-cacheable"));
    assertThat(lastRequest.cacheDisabled).isTrue();
    f2.cancel(false);

    ListenableFuture<HttpResponse> f3 = transport.execute(cacheableRequest);
    assertThat(lastRequest.cacheDisabled).isTrue();
    f3.cancel(false);
  }

  @Test
  public void execute_get_setsMethodHeadersAndDisablesCache() throws Exception {
    HttpRequest request =
        HttpRequest.create(
            "GET",
            URI.create("https://example.com/test"),
            ImmutableMap.of("x-first", "one", "x-second", "two"),
            ByteString.EMPTY,
            MAX_RESPONSE_BYTES);

    ListenableFuture<HttpResponse> future = transport.execute(request);
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    urlRequest.callback.onResponseStarted(urlRequest, info);
    urlRequest.callback.onSucceeded(urlRequest, info);
    var unused = future.get();

    assertThat(urlRequest.url).isEqualTo("https://example.com/test");
    assertThat(urlRequest.callbackExecutor).isSameInstanceAs(callbackExecutor);
    assertThat(urlRequest.method).isEqualTo("GET");
    assertThat(urlRequest.headers)
        .containsExactly(
            new SimpleImmutableEntry<>("x-first", "one"),
            new SimpleImmutableEntry<>("x-second", "two"))
        .inOrder();
    assertThat(urlRequest.cacheDisabled).isTrue();
    assertThat(urlRequest.uploadDataProvider).isNull();
    assertThat(urlRequest.started).isTrue();
    assertThat(timeoutExecutor.lastFuture.cancelled).isTrue();
  }

  @Test
  public void execute_post_sendsBody() throws Exception {
    HttpRequest request =
        HttpRequest.create(
            "POST",
            URI.create("https://example.com/upload"),
            ImmutableMap.of("Content-Type", "application/x-protobuf", "x-custom", "value"),
            ByteString.copyFromUtf8("hello"),
            MAX_RESPONSE_BYTES);

    ListenableFuture<HttpResponse> future = transport.execute(request);
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    urlRequest.callback.onResponseStarted(urlRequest, info);
    urlRequest.callback.onSucceeded(urlRequest, info);
    var unused = future.get();

    assertThat(urlRequest.method).isEqualTo("POST");
    assertThat(urlRequest.headers)
        .containsExactly(
            new SimpleImmutableEntry<>("Content-Type", "application/x-protobuf"),
            new SimpleImmutableEntry<>("x-custom", "value"))
        .inOrder();
    assertThat(urlRequest.uploadExecutor).isSameInstanceAs(callbackExecutor);
    assertThat(readUploadBytes(urlRequest.uploadDataProvider)).isEqualTo("hello".getBytes(UTF_8));
  }

  @Test
  public void execute_2xx_returnsStatusContentTypeAndBody() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo info =
        responseInfo(
            201,
            ImmutableList.of(
                new SimpleImmutableEntry<>("X-Other", "ignored"),
                new SimpleImmutableEntry<>("Content-Type", "application/x-protobuf+gzip")));

    urlRequest.callback.onResponseStarted(urlRequest, info);
    urlRequest.driveRead("hello ".getBytes(UTF_8), info);
    urlRequest.driveRead("world".getBytes(UTF_8), info);
    urlRequest.callback.onSucceeded(urlRequest, info);

    assertThat(future.get())
        .isEqualTo(
            HttpResponse.create(
                201, "application/x-protobuf+gzip", ByteString.copyFromUtf8("hello world")));
    assertThat(urlRequest.readCount).isEqualTo(3);
    assertThat(urlRequest.cancelled).isFalse();
  }

  @Test
  public void execute_multipleContentTypeHeaders_returnsLastCaseInsensitively() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo info =
        responseInfo(
            200,
            ImmutableList.of(
                new SimpleImmutableEntry<>("Content-Type", "text/plain"),
                new SimpleImmutableEntry<>("content-type", "application/octet-stream")));

    urlRequest.callback.onResponseStarted(urlRequest, info);
    urlRequest.callback.onSucceeded(urlRequest, info);

    assertThat(future.get().contentType()).isEqualTo("application/octet-stream");
  }

  @Test
  public void execute_noContentType_returnsEmptyContentType() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo info = responseInfo(204);

    urlRequest.callback.onResponseStarted(urlRequest, info);
    urlRequest.callback.onSucceeded(urlRequest, info);

    assertThat(future.get().contentType()).isEmpty();
  }

  @Test
  public void execute_bodyAtCap_isReturned() throws Exception {
    byte[] payload = new byte[MAX_RESPONSE_BYTES];
    Arrays.fill(payload, (byte) 'X');

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo info = responseInfo(200);

    urlRequest.callback.onResponseStarted(urlRequest, info);
    urlRequest.driveRead(Arrays.copyOf(payload, 512), info);
    urlRequest.driveRead(Arrays.copyOfRange(payload, 512, MAX_RESPONSE_BYTES), info);
    urlRequest.callback.onSucceeded(urlRequest, info);

    assertThat(future.get().body()).isEqualTo(ByteString.copyFrom(payload));
    assertThat(urlRequest.cancelled).isFalse();
  }

  @Test
  public void execute_bodyOverCap_failsWithIOExceptionAndCancels() throws Exception {
    byte[] chunk1 = new byte[MAX_RESPONSE_BYTES];
    byte[] chunk2 = new byte[] {1};

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo info = responseInfo(200);

    urlRequest.callback.onResponseStarted(urlRequest, info);
    urlRequest.driveRead(chunk1, info);
    urlRequest.driveRead(chunk2, info);
    urlRequest.callback.onCanceled(urlRequest, info);

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(IOException.class);
    assertThat(thrown)
        .hasCauseThat()
        .hasMessageThat()
        .contains("Response body exceeded 1024 bytes");
    assertThat(urlRequest.cancelled).isTrue();
    assertThat(timeoutExecutor.lastFuture.cancelled).isTrue();
  }

  @Test
  public void execute_non2xxOverMaxErrorBodyBytes_truncatesAndCancels() throws Exception {
    byte[] largeError = new byte[HttpTransport.MAX_ERROR_BODY_BYTES + 256];
    Arrays.fill(largeError, (byte) 'E');

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo info =
        responseInfo(
            500, ImmutableList.of(new SimpleImmutableEntry<>("Content-Type", "text/plain")));

    urlRequest.callback.onResponseStarted(urlRequest, info);
    urlRequest.driveRead(Arrays.copyOf(largeError, 1000), info);
    urlRequest.driveRead(Arrays.copyOfRange(largeError, 1000, largeError.length), info);
    urlRequest.callback.onCanceled(urlRequest, info);

    assertThat(future.get())
        .isEqualTo(
            HttpResponse.create(
                500,
                "text/plain",
                ByteString.copyFrom(
                    Arrays.copyOf(largeError, HttpTransport.MAX_ERROR_BODY_BYTES))));
    assertThat(urlRequest.cancelled).isTrue();
    assertThat(urlRequest.readCount).isEqualTo(2);
    assertThat(timeoutExecutor.lastFuture.cancelled).isTrue();
  }

  @Test
  public void execute_non2xxShortBody_returnsBodyWithoutCancelling() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo info =
        responseInfo(
            503, ImmutableList.of(new SimpleImmutableEntry<>("Content-Type", "text/plain")));

    urlRequest.callback.onResponseStarted(urlRequest, info);
    urlRequest.driveRead("unavailable".getBytes(UTF_8), info);
    urlRequest.callback.onSucceeded(urlRequest, info);

    assertThat(future.get())
        .isEqualTo(HttpResponse.create(503, "text/plain", ByteString.copyFromUtf8("unavailable")));
    assertThat(urlRequest.cancelled).isFalse();
  }

  @Test
  public void execute_redirect_followsRedirect() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/start"));
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo redirectInfo = responseInfo(302);
    UrlResponseInfo finalInfo = responseInfo(200);

    urlRequest.callback.onRedirectReceived(urlRequest, redirectInfo, "https://example.com/next");
    urlRequest.callback.onResponseStarted(urlRequest, finalInfo);
    urlRequest.driveRead("ok".getBytes(UTF_8), finalInfo);
    urlRequest.callback.onSucceeded(urlRequest, finalInfo);

    assertThat(urlRequest.followRedirectCount).isEqualTo(1);
    assertThat(future.get()).isEqualTo(HttpResponse.create(200, "", ByteString.copyFromUtf8("ok")));
  }

  @Test
  public void execute_httpsToHttpRedirect_failsWithInvalidRequestExceptionAndCancels()
      throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/start"));
    FakeUrlRequest urlRequest = lastRequest;

    urlRequest.callback.onRedirectReceived(
        urlRequest, responseInfo(302), "http://example.com/cleartext?token=secret");

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
    assertThat(thrown).hasCauseThat().hasMessageThat().doesNotContain("secret");
    assertThat(urlRequest.followRedirectCount).isEqualTo(0);
    assertThat(urlRequest.cancelled).isTrue();
  }

  @Test
  public void execute_httpsToLocalhostHttpRedirect_failsWithInvalidRequestExceptionAndCancels()
      throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/start"));
    FakeUrlRequest urlRequest = lastRequest;

    urlRequest.callback.onRedirectReceived(
        urlRequest, responseInfo(302), "http://localhost:8080/next");

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
    assertThat(urlRequest.followRedirectCount).isEqualTo(0);
    assertThat(urlRequest.cancelled).isTrue();
  }

  @Test
  public void execute_crossOriginHttpsRedirectWithoutHeaders_followsRedirect() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/start"));
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo finalInfo = responseInfo(200);

    urlRequest.callback.onRedirectReceived(
        urlRequest, responseInfo(302), "https://cdn.other.example/next");
    urlRequest.callback.onResponseStarted(urlRequest, finalInfo);
    urlRequest.driveRead("ok".getBytes(UTF_8), finalInfo);
    urlRequest.callback.onSucceeded(urlRequest, finalInfo);

    assertThat(urlRequest.followRedirectCount).isEqualTo(1);
    assertThat(future.get()).isEqualTo(HttpResponse.create(200, "", ByteString.copyFromUtf8("ok")));
  }

  @Test
  public void execute_sameOriginHttpsRedirectWithHeaders_followsRedirect() throws Exception {
    HttpRequest defaultPortRequest =
        HttpRequest.create(
            "GET",
            URI.create("https://example.com/start"),
            ImmutableMap.of("x-goog-api-key", "secret"),
            ByteString.EMPTY,
            MAX_RESPONSE_BYTES);
    ListenableFuture<HttpResponse> future = transport.execute(defaultPortRequest);
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo finalInfo = responseInfo(200);

    urlRequest.callback.onRedirectReceived(
        urlRequest, responseInfo(302), "https://EXAMPLE.COM:443/next");
    urlRequest.callback.onResponseStarted(urlRequest, finalInfo);
    urlRequest.callback.onSucceeded(urlRequest, finalInfo);

    assertThat(urlRequest.followRedirectCount).isEqualTo(1);
    assertThat(future.get().statusCode()).isEqualTo(200);

    HttpRequest customPortRequest =
        HttpRequest.create(
            "GET",
            URI.create("https://example.com:8443/start"),
            ImmutableMap.of("x-goog-api-key", "secret"),
            ByteString.EMPTY,
            MAX_RESPONSE_BYTES);
    ListenableFuture<HttpResponse> customPortFuture = transport.execute(customPortRequest);
    FakeUrlRequest customPortUrlRequest = lastRequest;

    customPortUrlRequest.callback.onRedirectReceived(
        customPortUrlRequest, responseInfo(302), "https://example.com:8443/next");
    customPortUrlRequest.callback.onResponseStarted(customPortUrlRequest, finalInfo);
    customPortUrlRequest.callback.onSucceeded(customPortUrlRequest, finalInfo);

    assertThat(customPortUrlRequest.followRedirectCount).isEqualTo(1);
    assertThat(customPortFuture.get().statusCode()).isEqualTo(200);
  }

  @Test
  public void execute_crossOriginRedirectWithHeaders_failsWithInvalidRequestExceptionAndCancels()
      throws Exception {
    for (String crossOriginTarget :
        ImmutableList.of(
            "https://other.example.com/steal?token=secret", "https://example.com:8443/next")) {
      HttpRequest request =
          HttpRequest.create(
              "GET",
              URI.create("https://example.com/start"),
              ImmutableMap.of("x-goog-api-key", "secret"),
              ByteString.EMPTY,
              MAX_RESPONSE_BYTES);
      ListenableFuture<HttpResponse> future = transport.execute(request);
      FakeUrlRequest urlRequest = lastRequest;

      urlRequest.callback.onRedirectReceived(urlRequest, responseInfo(302), crossOriginTarget);

      ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
      assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
      assertThat(thrown).hasCauseThat().hasMessageThat().doesNotContain("secret");
      assertThat(urlRequest.followRedirectCount).isEqualTo(0);
      assertThat(urlRequest.cancelled).isTrue();
    }

    // Second hop leaving the initial origin is also rejected.
    HttpRequest multiHopRequest =
        HttpRequest.create(
            "GET",
            URI.create("https://example.com/start"),
            ImmutableMap.of("x-goog-api-key", "secret"),
            ByteString.EMPTY,
            MAX_RESPONSE_BYTES);
    ListenableFuture<HttpResponse> multiHopFuture = transport.execute(multiHopRequest);
    FakeUrlRequest multiHopUrlRequest = lastRequest;

    multiHopUrlRequest.callback.onRedirectReceived(
        multiHopUrlRequest, responseInfo(302), "https://example.com/hop1");
    multiHopUrlRequest.callback.onRedirectReceived(
        multiHopUrlRequest, responseInfo(302), "https://other.example.com/hop2");

    ExecutionException thrown = assertThrows(ExecutionException.class, multiHopFuture::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
    assertThat(multiHopUrlRequest.followRedirectCount).isEqualTo(1);
    assertThat(multiHopUrlRequest.cancelled).isTrue();
  }

  @Test
  public void execute_crossOriginRedirectOnPost_failsWithInvalidRequestExceptionAndCancels()
      throws Exception {
    HttpRequest request =
        HttpRequest.create(
            "POST",
            URI.create("https://example.com/upload"),
            ImmutableMap.of("Content-Type", "application/octet-stream"),
            ByteString.copyFromUtf8("payload"),
            MAX_RESPONSE_BYTES);
    ListenableFuture<HttpResponse> future = transport.execute(request);
    FakeUrlRequest urlRequest = lastRequest;

    urlRequest.callback.onRedirectReceived(
        urlRequest, responseInfo(307), "https://other.example.com/upload");

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
    assertThat(urlRequest.followRedirectCount).isEqualTo(0);
    assertThat(urlRequest.cancelled).isTrue();
  }

  @Test
  public void execute_onFailed_failsFutureWithCronetException() {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;
    CronetException error = new CronetException("network failure", null) {};

    urlRequest.callback.onFailed(urlRequest, /* info= */ null, error);

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isSameInstanceAs(error);
    assertThat(timeoutExecutor.lastFuture.cancelled).isTrue();
  }

  @Test
  public void execute_non2xxThenOnFailed_returnsStatusAndBodyReadSoFar() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo info =
        responseInfo(
            503, ImmutableList.of(new SimpleImmutableEntry<>("Content-Type", "text/plain")));
    CronetException error = new CronetException("read failed", null) {};

    urlRequest.callback.onResponseStarted(urlRequest, info);
    urlRequest.driveRead("partial".getBytes(UTF_8), info);
    urlRequest.callback.onFailed(urlRequest, info, error);

    assertThat(future.get())
        .isEqualTo(HttpResponse.create(503, "text/plain", ByteString.copyFromUtf8("partial")));
    assertThat(timeoutExecutor.lastFuture.cancelled).isTrue();
  }

  @Test
  public void execute_2xxThenOnFailed_failsFutureWithCronetException() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    CronetException error = new CronetException("read failed", null) {};

    urlRequest.callback.onResponseStarted(urlRequest, info);
    urlRequest.driveRead("partial".getBytes(UTF_8), info);
    urlRequest.callback.onFailed(urlRequest, info, error);

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isSameInstanceAs(error);
    assertThat(timeoutExecutor.lastFuture.cancelled).isTrue();
  }

  @Test
  public void execute_cancelledFuture_cancelsRequest() {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;

    assertThat(future.cancel(true)).isTrue();
    urlRequest.callback.onCanceled(urlRequest, /* info= */ null);

    assertThat(future.isCancelled()).isTrue();
    assertThat(urlRequest.cancelled).isTrue();
    assertThat(timeoutExecutor.lastFuture.cancelled).isTrue();
  }

  @Test
  public void execute_timeout_failsWithSocketTimeoutExceptionAndCancels() {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;

    assertThat(timeoutExecutor.lastDelayMillis).isEqualTo(TIMEOUT.toMillis());
    timeoutExecutor.lastCommand.run();
    urlRequest.callback.onCanceled(urlRequest, /* info= */ null);

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(SocketTimeoutException.class);
    assertThat(thrown).hasCauseThat().hasMessageThat().isEqualTo("Request timed out");
    assertThat(urlRequest.cancelled).isTrue();
  }

  @Test
  public void execute_builderThrows_failsFuture() {
    RuntimeException failure = new IllegalStateException("builder failed");
    builderException = failure;

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isSameInstanceAs(failure);
    assertThat(timeoutExecutor.lastCommand).isNull();
  }

  @Test
  public void execute_builderThrowsIllegalArgument_failsWithSanitizedInvalidRequestException() {
    builderException = new IllegalArgumentException("Invalid header X-Api-Key=secret-token");

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
    assertThat(thrown).hasCauseThat().hasMessageThat().doesNotContain("secret-token");
    assertThat(thrown.getCause().getCause()).isNull();
    assertThat(timeoutExecutor.lastCommand).isNull();
  }

  @Test
  public void execute_startThrowsIllegalArgument_failsWithSanitizedExceptionAndCancels() {
    startException = new IllegalArgumentException("Invalid header X-Api-Key=secret-token");

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
    assertThat(thrown).hasCauseThat().hasMessageThat().doesNotContain("secret-token");
    assertThat(thrown.getCause().getCause()).isNull();
    assertThat(lastRequest.cancelled).isTrue();
  }

  @Test
  public void execute_startThrows_failsFuture() {
    RuntimeException failure = new IllegalStateException("start failed");
    startException = failure;

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isSameInstanceAs(failure);
    assertThat(lastRequest.cancelled).isTrue();
  }

  @Test
  public void constructor_invalidArgs_throws() {
    assertThrows(NullPointerException.class, () -> new CronetHttpTransport(null));
    CronetHttpTransportDeps.Builder builder = CronetHttpTransportDeps.builder();
    assertThrows(NullPointerException.class, () -> builder.setEngine(null));
    assertThrows(NullPointerException.class, () -> builder.setCallbackExecutor(null));
    assertThrows(NullPointerException.class, () -> builder.setRequestTimeout(null));
    CronetHttpTransportDeps zeroTimeout =
        CronetHttpTransportDeps.builder()
            .setEngine(engine)
            .setCallbackExecutor(callbackExecutor)
            .setTimeoutExecutor(timeoutExecutor)
            .setRequestTimeout(Duration.ZERO)
            .build();
    assertThrows(IllegalArgumentException.class, () -> new CronetHttpTransport(zeroTimeout));
    CronetHttpTransportDeps negativeTimeout =
        CronetHttpTransportDeps.builder()
            .setEngine(engine)
            .setCallbackExecutor(callbackExecutor)
            .setTimeoutExecutor(timeoutExecutor)
            .setRequestTimeout(Duration.ofSeconds(-1))
            .build();
    assertThrows(IllegalArgumentException.class, () -> new CronetHttpTransport(negativeTimeout));
    CronetHttpTransportDeps subMillisecondTimeout =
        CronetHttpTransportDeps.builder()
            .setEngine(engine)
            .setCallbackExecutor(callbackExecutor)
            .setTimeoutExecutor(timeoutExecutor)
            .setRequestTimeout(Duration.ofNanos(999_999))
            .build();
    assertThrows(
        IllegalArgumentException.class, () -> new CronetHttpTransport(subMillisecondTimeout));

    CronetEngine javaFallbackEngine = mock(CronetEngine.class);
    when(javaFallbackEngine.getVersionString()).thenReturn("CronetHttpURLConnection/143.0");
    CronetHttpTransportDeps javaFallbackDeps =
        CronetHttpTransportDeps.builder()
            .setEngine(javaFallbackEngine)
            .setCallbackExecutor(callbackExecutor)
            .build();
    assertThrows(IllegalArgumentException.class, () -> new CronetHttpTransport(javaFallbackDeps));

    CronetEngine nullVersionEngine = mock(CronetEngine.class);
    CronetHttpTransportDeps nullVersionDeps =
        CronetHttpTransportDeps.builder()
            .setEngine(nullVersionEngine)
            .setCallbackExecutor(callbackExecutor)
            .build();
    assertThrows(IllegalArgumentException.class, () -> new CronetHttpTransport(nullVersionDeps));

    CronetEngine emptyVersionEngine = mock(CronetEngine.class);
    when(emptyVersionEngine.getVersionString()).thenReturn("");
    CronetHttpTransportDeps emptyVersionDeps =
        CronetHttpTransportDeps.builder()
            .setEngine(emptyVersionEngine)
            .setCallbackExecutor(callbackExecutor)
            .build();
    assertThrows(IllegalArgumentException.class, () -> new CronetHttpTransport(emptyVersionDeps));

    CronetHttpTransportDeps directCallback =
        CronetHttpTransportDeps.builder()
            .setEngine(engine)
            .setCallbackExecutor(directExecutor())
            .build();
    assertThrows(IllegalArgumentException.class, () -> new CronetHttpTransport(directCallback));
  }

  @Test
  public void constructor_bareHttpEngineVersionString_succeeds() {
    CronetEngine httpEngineWrapper = mock(CronetEngine.class);
    when(httpEngineWrapper.getVersionString()).thenReturn("143.0.7445.0");

    assertThat(
            new CronetHttpTransport(
                CronetHttpTransportDeps.builder()
                    .setEngine(httpEngineWrapper)
                    .setCallbackExecutor(callbackExecutor)
                    .build()))
        .isNotNull();
  }

  @Test
  public void execute_defaultDeps_succeeds() throws Exception {
    CronetHttpTransport defaultTimeoutTransport =
        new CronetHttpTransport(
            CronetHttpTransportDeps.builder()
                .setEngine(engine)
                .setCallbackExecutor(callbackExecutor)
                .build());

    ListenableFuture<HttpResponse> future =
        defaultTimeoutTransport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    urlRequest.callback.onResponseStarted(urlRequest, info);
    urlRequest.callback.onSucceeded(urlRequest, info);

    assertThat(future.get()).isEqualTo(HttpResponse.create(200, "", ByteString.EMPTY));
    assertThat(urlRequest.callbackExecutor).isSameInstanceAs(callbackExecutor);
  }

  @Test
  public void execute_customRequestTimeoutWithDefaultScheduler_succeeds() throws Exception {
    CronetHttpTransport customTimeoutTransport =
        new CronetHttpTransport(
            CronetHttpTransportDeps.builder()
                .setEngine(engine)
                .setCallbackExecutor(callbackExecutor)
                .setTimeoutExecutor(null)
                .setRequestTimeout(Duration.ofSeconds(30))
                .build());

    ListenableFuture<HttpResponse> future =
        customTimeoutTransport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    urlRequest.callback.onResponseStarted(urlRequest, info);
    urlRequest.callback.onSucceeded(urlRequest, info);

    assertThat(future.get()).isEqualTo(HttpResponse.create(200, "", ByteString.EMPTY));
    assertThat(urlRequest.callbackExecutor).isSameInstanceAs(callbackExecutor);
  }

  @Test
  public void execute_withTimeoutExecutor_usesCallerScheduler() throws Exception {
    CronetHttpTransport customSchedulerTransport =
        new CronetHttpTransport(
            CronetHttpTransportDeps.builder()
                .setEngine(engine)
                .setCallbackExecutor(callbackExecutor)
                .setTimeoutExecutor(timeoutExecutor)
                .build());

    ListenableFuture<HttpResponse> future =
        customSchedulerTransport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;
    assertThat(urlRequest.callbackExecutor).isSameInstanceAs(callbackExecutor);
    assertThat(timeoutExecutor.lastDelayMillis).isEqualTo(Duration.ofSeconds(60).toMillis());
    timeoutExecutor.lastCommand.run();

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(SocketTimeoutException.class);
    assertThat(urlRequest.cancelled).isTrue();
  }

  @Test
  public void execute_hugeTimeout_clampsToLongMaxMillis() throws Exception {
    CronetHttpTransport hugeTimeoutTransport =
        new CronetHttpTransport(
            CronetHttpTransportDeps.builder()
                .setEngine(engine)
                .setCallbackExecutor(callbackExecutor)
                .setTimeoutExecutor(timeoutExecutor)
                .setRequestTimeout(Duration.ofSeconds(Long.MAX_VALUE))
                .build());

    ListenableFuture<HttpResponse> future =
        hugeTimeoutTransport.execute(get("https://example.com/test"));
    assertThat(timeoutExecutor.lastDelayMillis).isEqualTo(Long.MAX_VALUE);
    UrlResponseInfo info = responseInfo(200);
    lastRequest.callback.onResponseStarted(lastRequest, info);
    lastRequest.callback.onSucceeded(lastRequest, info);
    var unused = future.get();
  }

  @Test
  public void execute_nullRequest_throwsNullPointerException() {
    assertThrows(NullPointerException.class, () -> transport.execute(null));
  }

  @Test
  public void execute_nonHttpsInitialUrl_failsWithInvalidRequestExceptionWithoutStartingRequest() {
    assertDisallowedInitialUrl("http://example.com/cleartext");
    assertDisallowedInitialUrl("http://localhost:8080/test");
    assertDisallowedInitialUrl("HTTP://LOCALHOST:8080/test");
    assertDisallowedInitialUrl("https://" + "/no-host");
  }

  private void assertDisallowedInitialUrl(String badUrl) {
    ListenableFuture<HttpResponse> future = transport.execute(get(badUrl));

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
    assertThat(lastRequest).isNull();
    assertThat(timeoutExecutor.lastCommand).isNull();
  }

  @Test
  public void execute_caseInsensitiveSchemeAndHost_succeeds() throws Exception {
    assertUrlSucceeds("HTTPS://EXAMPLE.COM/test");
  }

  private void assertUrlSucceeds(String url) throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get(url));
    UrlResponseInfo info = responseInfo(200);
    lastRequest.callback.onResponseStarted(lastRequest, info);
    lastRequest.callback.onSucceeded(lastRequest, info);
    assertThat(future.get().statusCode()).isEqualTo(200);
  }

  @Test
  public void execute_postWithoutContentType_failsWithInvalidRequestException() {
    assertPostWithoutContentTypeFails(ImmutableMap.of());
    assertPostWithoutContentTypeFails(ImmutableMap.of("Content-Type", "   "));
  }

  private void assertPostWithoutContentTypeFails(ImmutableMap<String, String> headers) {
    HttpRequest request =
        HttpRequest.create(
            "POST",
            URI.create("https://example.com/upload"),
            headers,
            ByteString.copyFromUtf8("body"),
            MAX_RESPONSE_BYTES);

    ListenableFuture<HttpResponse> future = transport.execute(request);

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
    assertThat(lastRequest).isNull();
  }

  @Test
  public void execute_disallowedRedirects_failWithInvalidRequestExceptionAndCancel()
      throws Exception {
    assertDisallowedRedirect("http://example.com/next");
    assertDisallowedRedirect("http://localhost:8080/next");
    assertDisallowedRedirect("https://" + "/no-host");
    assertDisallowedRedirect("https://bad url");
    assertDisallowedRedirect("/relative/next");
    assertDisallowedRedirect(null);
  }

  private void assertDisallowedRedirect(String badRedirect) throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/start"));
    FakeUrlRequest urlRequest = lastRequest;

    urlRequest.callback.onRedirectReceived(urlRequest, responseInfo(302), badRedirect);

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
    assertThat(urlRequest.followRedirectCount).isEqualTo(0);
    assertThat(urlRequest.cancelled).isTrue();
  }

  @Test
  public void execute_invalidResponseCode_failsWithIOExceptionAndCancels() throws Exception {
    assertInvalidResponseCodeFails(0);
    assertInvalidResponseCodeFails(99);
  }

  private void assertInvalidResponseCodeFails(int invalidCode) throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;

    urlRequest.callback.onResponseStarted(urlRequest, responseInfo(invalidCode));

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(IOException.class);
    assertThat(thrown)
        .hasCauseThat()
        .hasMessageThat()
        .contains("Invalid HTTP response code: " + invalidCode);
    assertThat(urlRequest.cancelled).isTrue();
    assertThat(timeoutExecutor.lastFuture.cancelled).isTrue();
  }

  @Test
  public void execute_statusCodeBoundaries_respect2xxRange() throws Exception {
    byte[] overMaxError = new byte[HttpTransport.MAX_ERROR_BODY_BYTES + 10];
    Arrays.fill(overMaxError, (byte) 'E');
    assertNon2xxCapsErrorBody(100, overMaxError);
    assertNon2xxCapsErrorBody(199, overMaxError);
    assertNon2xxCapsErrorBody(300, overMaxError);

    ListenableFuture<HttpResponse> ok299 = transport.execute(get("https://example.com/test"));
    FakeUrlRequest okRequest = lastRequest;
    UrlResponseInfo info299 = responseInfo(299);
    okRequest.callback.onResponseStarted(okRequest, info299);
    okRequest.driveRead(new byte[0], info299);
    okRequest.driveRead("ok".getBytes(UTF_8), info299);
    okRequest.callback.onSucceeded(okRequest, info299);
    assertThat(ok299.get()).isEqualTo(HttpResponse.create(299, "", ByteString.copyFromUtf8("ok")));
  }

  private void assertNon2xxCapsErrorBody(int non2xx, byte[] overMaxError) throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo info = responseInfo(non2xx);

    urlRequest.callback.onResponseStarted(urlRequest, info);
    urlRequest.driveRead(overMaxError, info);

    HttpResponse response = future.get();
    assertThat(response.statusCode()).isEqualTo(non2xx);
    assertThat(response.body().size()).isEqualTo(HttpTransport.MAX_ERROR_BODY_BYTES);
    assertThat(urlRequest.cancelled).isTrue();
  }

  @Test
  public void execute_non2xxExactMaxErrorBodyBytes_truncatesAndCancels() throws Exception {
    byte[] exactError = new byte[HttpTransport.MAX_ERROR_BODY_BYTES];
    Arrays.fill(exactError, (byte) 'X');

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo info = responseInfo(500);

    urlRequest.callback.onResponseStarted(urlRequest, info);
    urlRequest.driveRead(exactError, info);

    assertThat(future.get().body()).isEqualTo(ByteString.copyFrom(exactError));
    assertThat(urlRequest.cancelled).isTrue();
  }

  @Test
  public void execute_non2xxThenOnFailedWithNullInfo_returnsCachedStatusAndBody() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo info =
        responseInfo(
            503, ImmutableList.of(new SimpleImmutableEntry<>("Content-Type", "text/plain")));
    CronetException error = new CronetException("read failed", null) {};

    urlRequest.callback.onResponseStarted(urlRequest, info);
    urlRequest.driveRead("partial".getBytes(UTF_8), info);
    urlRequest.callback.onFailed(urlRequest, /* info= */ null, error);

    assertThat(future.get())
        .isEqualTo(HttpResponse.create(503, "text/plain", ByteString.copyFromUtf8("partial")));
  }

  @Test
  public void execute_spontaneousOnCanceled_cancelsFuture() {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;

    urlRequest.callback.onCanceled(urlRequest, /* info= */ null);

    assertThat(future.isCancelled()).isTrue();
    assertThat(timeoutExecutor.lastFuture.cancelled).isTrue();
  }

  @Test
  public void execute_callbacksAfterFutureDone_cancelAndIgnore() throws Exception {
    ListenableFuture<HttpResponse> redirectFuture =
        transport.execute(get("https://example.com/test"));
    FakeUrlRequest redirectRequest = lastRequest;
    redirectFuture.cancel(false);
    redirectRequest.cancelled = false;
    redirectRequest.callback.onRedirectReceived(
        redirectRequest, responseInfo(302), "https://example.com/next");
    assertThat(redirectRequest.followRedirectCount).isEqualTo(0);
    assertThat(redirectRequest.cancelled).isTrue();

    ListenableFuture<HttpResponse> startFuture = transport.execute(get("https://example.com/test"));
    FakeUrlRequest startRequest = lastRequest;
    startFuture.cancel(false);
    startRequest.cancelled = false;
    startRequest.callback.onResponseStarted(startRequest, responseInfo(200));
    assertThat(startRequest.readCount).isEqualTo(0);
    assertThat(startRequest.cancelled).isTrue();

    ListenableFuture<HttpResponse> readFuture = transport.execute(get("https://example.com/test"));
    FakeUrlRequest readRequest = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    readRequest.callback.onResponseStarted(readRequest, info);
    readFuture.cancel(false);
    readRequest.cancelled = false;
    readRequest.driveRead("late".getBytes(UTF_8), info);
    assertThat(readRequest.readCount).isEqualTo(1);
    assertThat(readRequest.cancelled).isTrue();
  }

  @Test
  public void execute_timeoutScheduleThrows_cancelsRequestAndFailsFuture() {
    RejectedExecutionException rejected = new RejectedExecutionException("shut down");
    timeoutExecutor.scheduleException = rejected;

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isSameInstanceAs(rejected);
    assertThat(lastRequest.cancelled).isTrue();
  }

  @Test
  public void execute_timeoutScheduleThrowsIllegalArgumentException_doesNotRelabel() {
    IllegalArgumentException failure = new IllegalArgumentException("bad delay");
    timeoutExecutor.scheduleException = failure;

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isSameInstanceAs(failure);
    assertThat(lastRequest.cancelled).isTrue();
  }

  @Test
  public void execute_startCompletesSynchronously_skipsTimeoutScheduling() throws Exception {
    onStartAction =
        () -> {
          UrlResponseInfo info = responseInfo(200);
          try {
            lastRequest.callback.onResponseStarted(lastRequest, info);
          } catch (Exception e) {
            throw new AssertionError(e);
          }
          lastRequest.callback.onSucceeded(lastRequest, info);
        };

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));

    assertThat(future.get()).isEqualTo(HttpResponse.create(200, "", ByteString.EMPTY));
    assertThat(timeoutExecutor.scheduleCount).isEqualTo(0);
    assertThat(timeoutExecutor.lastCommand).isNull();
  }

  @Test
  public void execute_startThrowsError_failsFutureAndCancels() {
    Error error = new OutOfMemoryError("oom");
    startException = error;

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isSameInstanceAs(error);
    assertThat(lastRequest.cancelled).isTrue();
  }

  @Test
  public void execute_callbackThrowsError_failsFutureCancelsAndRethrows() {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    FakeUrlRequest urlRequest = lastRequest;
    UrlResponseInfo badInfo = mock(UrlResponseInfo.class);
    Error error = new OutOfMemoryError("callback oom");
    when(badInfo.getHttpStatusCode()).thenThrow(error);

    Error rethrown =
        assertThrows(
            OutOfMemoryError.class,
            () -> urlRequest.callback.onResponseStarted(urlRequest, badInfo));

    assertThat(rethrown).isSameInstanceAs(error);
    assertThat(urlRequest.cancelled).isTrue();
    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isSameInstanceAs(error);
  }

  @Test
  public void execute_post_uploadDataProviderReadsAcrossChunksAndRewinds() throws Exception {
    ByteString payload = ByteString.copyFromUtf8("01234").concat(ByteString.copyFromUtf8("56789"));
    HttpRequest request =
        HttpRequest.create(
            "POST",
            URI.create("https://example.com/upload"),
            ImmutableMap.of("Content-Type", "application/octet-stream"),
            payload,
            MAX_RESPONSE_BYTES);

    ListenableFuture<HttpResponse> future = transport.execute(request);
    UploadDataProvider provider = lastRequest.uploadDataProvider;
    assertThat(provider.getLength()).isEqualTo(payload.size());

    byte[] firstPass = readUploadBytes(provider, /* chunkSize= */ 4);
    boolean[] rewound = {false};
    provider.rewind(
        new UploadDataSink() {
          @Override
          public void onReadSucceeded(boolean finalChunk) {}

          @Override
          public void onReadError(Exception exception) {
            throw new AssertionError(exception);
          }

          @Override
          public void onRewindSucceeded() {
            rewound[0] = true;
          }

          @Override
          public void onRewindError(Exception exception) {
            throw new AssertionError(exception);
          }
        });
    byte[] secondPass = readUploadBytes(provider, /* chunkSize= */ 3);

    assertThat(rewound[0]).isTrue();
    assertThat(firstPass).isEqualTo(payload.toByteArray());
    assertThat(secondPass).isEqualTo(payload.toByteArray());

    UrlResponseInfo info = responseInfo(200);
    lastRequest.callback.onResponseStarted(lastRequest, info);
    lastRequest.callback.onSucceeded(lastRequest, info);
    var unused = future.get();
  }

  @Test
  public void execute_cachedResponse_reportsZeroReceivedByteCount() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/resource"));
    FakeUrlRequest request = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    when(info.wasCached()).thenReturn(true);
    when(info.getReceivedByteCount()).thenReturn(0L);
    request.callback.onResponseStarted(request, info);
    request.driveRead("cached".getBytes(UTF_8), info);
    request.callback.onSucceeded(request, info);

    HttpResponse response = future.get();
    assertThat(response.body()).isEqualTo(ByteString.copyFromUtf8("cached"));
    assertThat(response.receivedByteCount()).hasValue(0);
  }

  @Test
  public void execute_uncachedWithPositiveReceivedByteCount_reportsWireBytes() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/resource"));
    FakeUrlRequest request = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    when(info.wasCached()).thenReturn(false);
    when(info.getReceivedByteCount()).thenReturn(512L);
    request.callback.onResponseStarted(request, info);
    request.driveRead("wire".getBytes(UTF_8), info);
    request.callback.onSucceeded(request, info);

    HttpResponse response = future.get();
    assertThat(response.body()).isEqualTo(ByteString.copyFromUtf8("wire"));
    assertThat(response.receivedByteCount()).hasValue(512);
  }

  @Test
  public void execute_revalidatedCachedResponse_reportsWireBytesOverWasCached() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/resource"));
    FakeUrlRequest request = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    when(info.wasCached()).thenReturn(true);
    when(info.getReceivedByteCount()).thenReturn(128L);
    request.callback.onResponseStarted(request, info);
    request.driveRead("revalidated".getBytes(UTF_8), info);
    request.callback.onSucceeded(request, info);

    HttpResponse response = future.get();
    assertThat(response.receivedByteCount()).hasValue(128);
  }

  @Test
  public void execute_negativeReceivedByteCount_leavesReceivedByteCountEmpty() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/resource"));
    FakeUrlRequest request = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    when(info.wasCached()).thenReturn(false);
    when(info.getReceivedByteCount()).thenReturn(-1L);
    request.callback.onResponseStarted(request, info);
    request.driveRead("unknown".getBytes(UTF_8), info);
    request.callback.onSucceeded(request, info);

    assertThat(future.get().receivedByteCount()).isEmpty();
  }

  private static byte[] readUploadBytes(UploadDataProvider provider) throws IOException {
    return readUploadBytes(provider, (int) provider.getLength());
  }

  private static byte[] readUploadBytes(UploadDataProvider provider, int chunkSize)
      throws IOException {
    long totalLength = provider.getLength();
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    ByteBuffer buffer = ByteBuffer.allocateDirect(chunkSize);
    boolean[] done = {false};
    UploadDataSink sink =
        new UploadDataSink() {
          @Override
          public void onReadSucceeded(boolean finalChunk) {
            buffer.flip();
            byte[] chunk = new byte[buffer.remaining()];
            buffer.get(chunk);
            out.write(chunk, 0, chunk.length);
            buffer.clear();
            done[0] = finalChunk || out.size() >= totalLength;
          }

          @Override
          public void onReadError(Exception exception) {
            throw new AssertionError(exception);
          }

          @Override
          public void onRewindSucceeded() {}

          @Override
          public void onRewindError(Exception exception) {
            throw new AssertionError(exception);
          }
        };
    while (!done[0]) {
      provider.read(sink, buffer);
    }
    return out.toByteArray();
  }

  private final class FakeUrlRequestBuilder extends UrlRequest.Builder {
    private final String url;
    private final UrlRequest.Callback callback;
    private final Executor callbackExecutor;
    private final List<Map.Entry<String, String>> headers = new ArrayList<>();
    private String method;
    private UploadDataProvider uploadDataProvider;
    private Executor uploadExecutor;
    private boolean cacheDisabled;

    FakeUrlRequestBuilder(String url, UrlRequest.Callback callback, Executor callbackExecutor) {
      this.url = url;
      this.callback = callback;
      this.callbackExecutor = callbackExecutor;
    }

    @Override
    public UrlRequest.Builder setHttpMethod(String method) {
      this.method = method;
      return this;
    }

    @Override
    public UrlRequest.Builder addHeader(String header, String value) {
      headers.add(new SimpleImmutableEntry<>(header, value));
      return this;
    }

    @Override
    public UrlRequest.Builder disableCache() {
      cacheDisabled = true;
      return this;
    }

    @Override
    public UrlRequest.Builder setPriority(int priority) {
      return this;
    }

    @Override
    public UrlRequest.Builder setUploadDataProvider(
        UploadDataProvider uploadDataProvider, Executor executor) {
      this.uploadDataProvider = uploadDataProvider;
      this.uploadExecutor = executor;
      return this;
    }

    @Override
    public UrlRequest.Builder allowDirectExecutor() {
      return this;
    }

    @Override
    public UrlRequest build() {
      FakeUrlRequest request =
          new FakeUrlRequest(
              url,
              callback,
              callbackExecutor,
              method,
              ImmutableList.copyOf(headers),
              uploadDataProvider,
              uploadExecutor,
              cacheDisabled,
              startException,
              onStartAction);
      lastRequest = request;
      return request;
    }
  }

  private static final class FakeUrlRequest extends UrlRequest {
    final String url;
    final UrlRequest.Callback callback;
    final Executor callbackExecutor;
    final String method;
    final ImmutableList<Map.Entry<String, String>> headers;
    final UploadDataProvider uploadDataProvider;
    final Executor uploadExecutor;
    final boolean cacheDisabled;
    private final Throwable startException;
    private final Runnable onStartAction;

    boolean started;
    boolean cancelled;
    int followRedirectCount;
    int readCount;
    ByteBuffer pendingReadBuffer;

    FakeUrlRequest(
        String url,
        UrlRequest.Callback callback,
        Executor callbackExecutor,
        String method,
        ImmutableList<Map.Entry<String, String>> headers,
        UploadDataProvider uploadDataProvider,
        Executor uploadExecutor,
        boolean cacheDisabled,
        Throwable startException,
        Runnable onStartAction) {
      this.url = url;
      this.callback = callback;
      this.callbackExecutor = callbackExecutor;
      this.method = method;
      this.headers = headers;
      this.uploadDataProvider = uploadDataProvider;
      this.uploadExecutor = uploadExecutor;
      this.cacheDisabled = cacheDisabled;
      this.startException = startException;
      this.onStartAction = onStartAction;
    }

    @Override
    public void start() {
      if (startException instanceof RuntimeException runtimeException) {
        throw runtimeException;
      }
      if (startException instanceof Error error) {
        throw error;
      }
      started = true;
      if (onStartAction != null) {
        onStartAction.run();
      }
    }

    @Override
    public void followRedirect() {
      followRedirectCount++;
    }

    @Override
    public void read(ByteBuffer buffer) {
      assertThat(buffer.isDirect()).isTrue();
      readCount++;
      pendingReadBuffer = buffer;
    }

    @Override
    public void cancel() {
      cancelled = true;
    }

    @Override
    public boolean isDone() {
      return cancelled;
    }

    @Override
    public void getStatus(UrlRequest.StatusListener listener) {}

    void driveRead(byte[] chunk, UrlResponseInfo info) throws Exception {
      ByteBuffer buffer = pendingReadBuffer;
      pendingReadBuffer = null;
      buffer.put(chunk);
      callback.onReadCompleted(this, info, buffer);
    }
  }

  private static final class FakeScheduledExecutorService extends AbstractExecutorService
      implements ScheduledExecutorService {
    int scheduleCount;
    Runnable lastCommand;
    long lastDelayMillis;
    FakeScheduledFuture<?> lastFuture;
    RuntimeException scheduleException;

    @Override
    public ScheduledFuture<?> schedule(Runnable command, long delay, TimeUnit unit) {
      scheduleCount++;
      if (scheduleException != null) {
        throw scheduleException;
      }
      lastCommand = command;
      lastDelayMillis = unit.toMillis(delay);
      lastFuture = new FakeScheduledFuture<>();
      return lastFuture;
    }

    @Override
    public <V> ScheduledFuture<V> schedule(Callable<V> callable, long delay, TimeUnit unit) {
      throw new UnsupportedOperationException();
    }

    @Override
    public ScheduledFuture<?> scheduleAtFixedRate(
        Runnable command, long initialDelay, long period, TimeUnit unit) {
      throw new UnsupportedOperationException();
    }

    @Override
    public ScheduledFuture<?> scheduleWithFixedDelay(
        Runnable command, long initialDelay, long delay, TimeUnit unit) {
      throw new UnsupportedOperationException();
    }

    @Override
    public void shutdown() {}

    @Override
    public ImmutableList<Runnable> shutdownNow() {
      return ImmutableList.of();
    }

    @Override
    public boolean isShutdown() {
      return false;
    }

    @Override
    public boolean isTerminated() {
      return false;
    }

    @Override
    public boolean awaitTermination(long timeout, TimeUnit unit) {
      return false;
    }

    @Override
    public void execute(Runnable command) {
      command.run();
    }
  }

  private static final class FakeScheduledFuture<V> implements ScheduledFuture<V> {
    boolean cancelled;

    @Override
    public long getDelay(TimeUnit unit) {
      return 0;
    }

    @Override
    public int compareTo(Delayed other) {
      return 0;
    }

    @Override
    public boolean cancel(boolean mayInterruptIfRunning) {
      cancelled = true;
      return true;
    }

    @Override
    public boolean isCancelled() {
      return cancelled;
    }

    @Override
    public boolean isDone() {
      return cancelled;
    }

    @Override
    public V get() {
      throw new UnsupportedOperationException();
    }

    @Override
    public V get(long timeout, TimeUnit unit) {
      throw new UnsupportedOperationException();
    }
  }
}
