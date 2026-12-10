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
package com.google.fcp.client.confidentialcompute.http.httpengine;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyBoolean;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.inOrder;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.when;

import android.net.http.HeaderBlock;
import android.net.http.HttpEngine;
import android.net.http.HttpException;
import android.net.http.UploadDataProvider;
import android.net.http.UploadDataSink;
import android.net.http.UrlRequest;
import android.net.http.UrlResponseInfo;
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
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.mockito.InOrder;
import org.robolectric.RobolectricTestRunner;
import org.robolectric.annotation.Config;

@RunWith(RobolectricTestRunner.class)
@Config(sdk = 34)
public final class HttpEngineHttpTransportTest {

  private static final int MAX_RESPONSE_BYTES = 1024;
  private static final Duration TIMEOUT = Duration.ofSeconds(15);

  private final HttpEngine engine = mock(HttpEngine.class);
  private final FakeScheduledExecutorService timeoutExecutor = new FakeScheduledExecutorService();
  private final ExecutorService callbackExecutor = Executors.newSingleThreadExecutor();
  private final HttpEngineHttpTransport transport =
      new HttpEngineHttpTransport(
          HttpEngineHttpTransportDeps.builder()
              .setEngine(engine)
              .setCallbackExecutor(callbackExecutor)
              .setTimeoutExecutor(timeoutExecutor)
              .setRequestTimeout(TIMEOUT)
              .build());

  @After
  public void tearDown() {
    callbackExecutor.shutdownNow();
  }

  private RecordedUrlRequest lastRequest;
  private RuntimeException builderException;
  private Throwable startException;
  private Runnable onStartAction;

  @Before
  public void setUp() {
    when(engine.newUrlRequestBuilder(
            anyString(), any(Executor.class), any(UrlRequest.Callback.class)))
        .thenAnswer(invocation -> {
          if (builderException != null) {
            throw builderException;
          }
          String url = invocation.getArgument(0);
          Executor executor = invocation.getArgument(1);
          UrlRequest.Callback callback = invocation.getArgument(2);
          return mockUrlRequestBuilder(url, executor, callback);
        });
  }

  private UrlRequest.Builder mockUrlRequestBuilder(
      String url, Executor callbackExecutor, UrlRequest.Callback callback) {
    UrlRequest.Builder builder = mock(UrlRequest.Builder.class);
    UrlRequest urlRequest = mock(UrlRequest.class);
    RecordedUrlRequest recorded =
        new RecordedUrlRequest(url, callbackExecutor, callback, urlRequest);

    when(builder.setHttpMethod(anyString()))
        .thenAnswer(invocation -> {
          recorded.method = invocation.getArgument(0);
          return builder;
        });
    when(builder.addHeader(anyString(), anyString()))
        .thenAnswer(invocation -> {
          recorded.headers.add(
              new SimpleImmutableEntry<>(invocation.getArgument(0), invocation.getArgument(1)));
          return builder;
        });
    when(builder.setCacheDisabled(anyBoolean()))
        .thenAnswer(invocation -> {
          recorded.cacheDisabled = invocation.getArgument(0);
          return builder;
        });
    when(builder.setUploadDataProvider(any(UploadDataProvider.class), any(Executor.class)))
        .thenAnswer(invocation -> {
          recorded.uploadDataProvider = invocation.getArgument(0);
          recorded.uploadExecutor = invocation.getArgument(1);
          return builder;
        });
    when(builder.build())
        .thenAnswer(invocation -> {
          lastRequest = recorded;
          return urlRequest;
        });

    doAnswer(
            invocation -> {
              if (startException instanceof RuntimeException) {
                throw (RuntimeException) startException;
              }
              if (startException instanceof Error) {
                throw (Error) startException;
              }
              recorded.started = true;
              if (onStartAction != null) {
                onStartAction.run();
              }
              return null;
            })
        .when(urlRequest)
        .start();
    doAnswer(
            invocation -> {
              recorded.followRedirectCount++;
              return null;
            })
        .when(urlRequest)
        .followRedirect();
    doAnswer(
            invocation -> {
              ByteBuffer buffer = invocation.getArgument(0);
              assertThat(buffer.isDirect()).isTrue();
              recorded.readCount++;
              recorded.pendingReadBuffer = buffer;
              return null;
            })
        .when(urlRequest)
        .read(any(ByteBuffer.class));
    doAnswer(
            invocation -> {
              recorded.cancelled = true;
              return null;
            })
        .when(urlRequest)
        .cancel();
    when(urlRequest.isDone()).thenAnswer(invocation -> recorded.cancelled);

    return builder;
  }

  private static HttpRequest get(String url) {
    return HttpRequest.create(
        "GET", URI.create(url), ImmutableMap.of(), ByteString.EMPTY, MAX_RESPONSE_BYTES);
  }

  private static UrlResponseInfo responseInfo(
      int statusCode, List<Map.Entry<String, String>> headers) {
    UrlResponseInfo info = mock(UrlResponseInfo.class);
    HeaderBlock headerBlock = mock(HeaderBlock.class);
    when(headerBlock.getAsList()).thenReturn(headers);
    when(info.getHttpStatusCode()).thenReturn(statusCode);
    when(info.getHeaders()).thenReturn(headerBlock);
    return info;
  }

  private static UrlResponseInfo responseInfo(int statusCode) {
    return responseInfo(statusCode, ImmutableList.of());
  }

  @Test
  public void cachesResources_reflectsDeps() {
    HttpEngineHttpTransport defaultTransport =
        new HttpEngineHttpTransport(
            HttpEngineHttpTransportDeps.builder()
                .setEngine(engine)
                .setCallbackExecutor(callbackExecutor)
                .build());
    HttpEngineHttpTransport uncachedTransport =
        new HttpEngineHttpTransport(
            HttpEngineHttpTransportDeps.builder()
                .setEngine(engine)
                .setCallbackExecutor(callbackExecutor)
                .setCachesResources(false)
                .build());
    HttpEngineHttpTransport cachedTransport =
        new HttpEngineHttpTransport(
            HttpEngineHttpTransportDeps.builder()
                .setEngine(engine)
                .setCallbackExecutor(callbackExecutor)
                .setCachesResources(true)
                .build());
    HttpEngineHttpTransport cachedWithScheduler =
        new HttpEngineHttpTransport(
            HttpEngineHttpTransportDeps.builder()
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
    HttpEngineHttpTransport cachingTransport =
        new HttpEngineHttpTransport(
            HttpEngineHttpTransportDeps.builder()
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
    HttpEngineHttpTransport cachingTransport =
        new HttpEngineHttpTransport(
            HttpEngineHttpTransportDeps.builder()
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
  public void execute_defaultDeps_succeeds() throws Exception {
    HttpEngineHttpTransport defaultTimeoutTransport =
        new HttpEngineHttpTransport(
            HttpEngineHttpTransportDeps.builder()
                .setEngine(engine)
                .setCallbackExecutor(callbackExecutor)
                .build());

    ListenableFuture<HttpResponse> future =
        defaultTimeoutTransport.execute(get("https://example.com/test"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.callback.onSucceeded(recorded.urlRequest, info);

    assertThat(future.get()).isEqualTo(HttpResponse.create(200, "", ByteString.EMPTY));
    assertThat(recorded.callbackExecutor).isSameInstanceAs(callbackExecutor);
  }

  @Test
  public void execute_customRequestTimeoutWithDefaultScheduler_succeeds() throws Exception {
    HttpEngineHttpTransport customTimeoutTransport =
        new HttpEngineHttpTransport(
            HttpEngineHttpTransportDeps.builder()
                .setEngine(engine)
                .setCallbackExecutor(callbackExecutor)
                .setTimeoutExecutor(null)
                .setRequestTimeout(Duration.ofSeconds(30))
                .build());

    ListenableFuture<HttpResponse> future =
        customTimeoutTransport.execute(get("https://example.com/test"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.callback.onSucceeded(recorded.urlRequest, info);

    assertThat(future.get()).isEqualTo(HttpResponse.create(200, "", ByteString.EMPTY));
    assertThat(recorded.callbackExecutor).isSameInstanceAs(callbackExecutor);
  }

  @Test
  public void execute_withTimeoutExecutor_usesCallerScheduler() throws Exception {
    HttpEngineHttpTransport customSchedulerTransport =
        new HttpEngineHttpTransport(
            HttpEngineHttpTransportDeps.builder()
                .setEngine(engine)
                .setCallbackExecutor(callbackExecutor)
                .setTimeoutExecutor(timeoutExecutor)
                .build());

    ListenableFuture<HttpResponse> future =
        customSchedulerTransport.execute(get("https://example.com/test"));
    RecordedUrlRequest recorded = lastRequest;
    assertThat(recorded.callbackExecutor).isSameInstanceAs(callbackExecutor);
    assertThat(timeoutExecutor.lastDelayMillis).isEqualTo(Duration.ofSeconds(60).toMillis());
    timeoutExecutor.lastCommand.run();

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(SocketTimeoutException.class);
    assertThat(recorded.cancelled).isTrue();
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
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.callback.onSucceeded(recorded.urlRequest, info);
    var unused = future.get();

    assertThat(recorded.url).isEqualTo("https://example.com/test");
    assertThat(recorded.callbackExecutor).isSameInstanceAs(callbackExecutor);
    assertThat(recorded.method).isEqualTo("GET");
    assertThat(recorded.headers)
        .containsExactly(
            new SimpleImmutableEntry<>("x-first", "one"),
            new SimpleImmutableEntry<>("x-second", "two"))
        .inOrder();
    assertThat(recorded.cacheDisabled).isTrue();
    assertThat(recorded.uploadDataProvider).isNull();
    assertThat(recorded.started).isTrue();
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
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.callback.onSucceeded(recorded.urlRequest, info);
    var unused = future.get();

    assertThat(recorded.method).isEqualTo("POST");
    assertThat(recorded.headers)
        .containsExactly(
            new SimpleImmutableEntry<>("Content-Type", "application/x-protobuf"),
            new SimpleImmutableEntry<>("x-custom", "value"))
        .inOrder();
    assertThat(recorded.uploadExecutor).isSameInstanceAs(callbackExecutor);
    assertThat(readUploadBytes(recorded.uploadDataProvider, /* chunkSize= */ 5))
        .isEqualTo("hello".getBytes(UTF_8));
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

    UploadDataSink sink = mock(UploadDataSink.class);
    ByteArrayOutputStream firstPass = new ByteArrayOutputStream();
    ByteBuffer target = ByteBuffer.allocateDirect(4);

    provider.read(sink, target);
    assertThat(target.position()).isEqualTo(4);
    assertThat(target.limit()).isEqualTo(4);
    target.flip();
    byte[] chunk = new byte[target.remaining()];
    target.get(chunk);
    firstPass.write(chunk, 0, chunk.length);
    target.clear();

    provider.read(sink, target);
    assertThat(target.position()).isEqualTo(4);
    assertThat(target.limit()).isEqualTo(4);
    target.flip();
    chunk = new byte[target.remaining()];
    target.get(chunk);
    firstPass.write(chunk, 0, chunk.length);
    target.clear();

    provider.read(sink, target);
    assertThat(target.position()).isEqualTo(2);
    assertThat(target.limit()).isEqualTo(4);
    target.flip();
    chunk = new byte[target.remaining()];
    target.get(chunk);
    firstPass.write(chunk, 0, chunk.length);

    provider.rewind(sink);
    byte[] secondPass = readUploadBytes(provider, /* chunkSize= */ 3);

    InOrder order = inOrder(sink);
    order.verify(sink, times(3)).onReadSucceeded(false);
    order.verify(sink).onRewindSucceeded();
    assertThat(firstPass.toByteArray()).isEqualTo(payload.toByteArray());
    assertThat(secondPass).isEqualTo(payload.toByteArray());

    UrlResponseInfo info = responseInfo(200);
    lastRequest.callback.onResponseStarted(lastRequest.urlRequest, info);
    lastRequest.callback.onSucceeded(lastRequest.urlRequest, info);
    var unused = future.get();
  }

  @Test
  public void execute_2xx_returnsStatusContentTypeAndBody() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info =
        responseInfo(
            201,
            ImmutableList.of(
                new SimpleImmutableEntry<>("X-Other", "ignored"),
                new SimpleImmutableEntry<>("Content-Type", "application/x-protobuf+gzip")));

    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.driveRead("hello ".getBytes(UTF_8), info);
    recorded.driveRead("world".getBytes(UTF_8), info);
    recorded.callback.onSucceeded(recorded.urlRequest, info);

    assertThat(future.get())
        .isEqualTo(
            HttpResponse.create(
                201, "application/x-protobuf+gzip", ByteString.copyFromUtf8("hello world")));
    assertThat(recorded.readCount).isEqualTo(3);
    assertThat(recorded.cancelled).isFalse();
  }

  @Test
  public void execute_multipleContentTypeHeaders_returnsLastCaseInsensitively() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info =
        responseInfo(
            200,
            ImmutableList.of(
                new SimpleImmutableEntry<>("Content-Type", "text/plain"),
                new SimpleImmutableEntry<>("content-type", "application/octet-stream")));

    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.callback.onSucceeded(recorded.urlRequest, info);

    assertThat(future.get().contentType()).isEqualTo("application/octet-stream");
  }

  @Test
  public void execute_noContentType_returnsEmptyContentType() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info = responseInfo(204);

    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.callback.onSucceeded(recorded.urlRequest, info);

    assertThat(future.get().contentType()).isEmpty();
  }

  @Test
  public void execute_bodyAtCap_isReturned() throws Exception {
    byte[] payload = new byte[MAX_RESPONSE_BYTES];
    Arrays.fill(payload, (byte) 'X');

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info = responseInfo(200);

    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.driveRead(Arrays.copyOf(payload, 512), info);
    recorded.driveRead(Arrays.copyOfRange(payload, 512, MAX_RESPONSE_BYTES), info);
    recorded.callback.onSucceeded(recorded.urlRequest, info);

    assertThat(future.get().body()).isEqualTo(ByteString.copyFrom(payload));
    assertThat(recorded.cancelled).isFalse();
  }

  @Test
  public void execute_bodyOverCap_failsWithIOExceptionAndCancels() throws Exception {
    byte[] chunk1 = new byte[MAX_RESPONSE_BYTES];
    byte[] chunk2 = new byte[] {1};

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info = responseInfo(200);

    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.driveRead(chunk1, info);
    recorded.driveRead(chunk2, info);
    recorded.callback.onCanceled(recorded.urlRequest, info);

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(IOException.class);
    assertThat(thrown)
        .hasCauseThat()
        .hasMessageThat()
        .contains("Response body exceeded 1024 bytes");
    assertThat(recorded.cancelled).isTrue();
    assertThat(timeoutExecutor.lastFuture.cancelled).isTrue();
  }

  @Test
  public void execute_non2xxOverMaxErrorBodyBytes_truncatesAndCancels() throws Exception {
    byte[] largeError = new byte[HttpTransport.MAX_ERROR_BODY_BYTES + 256];
    Arrays.fill(largeError, (byte) 'E');

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info =
        responseInfo(
            500, ImmutableList.of(new SimpleImmutableEntry<>("Content-Type", "text/plain")));

    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.driveRead(Arrays.copyOf(largeError, 1000), info);
    recorded.driveRead(Arrays.copyOfRange(largeError, 1000, largeError.length), info);
    recorded.callback.onCanceled(recorded.urlRequest, info);

    assertThat(future.get())
        .isEqualTo(
            HttpResponse.create(
                500,
                "text/plain",
                ByteString.copyFrom(
                    Arrays.copyOf(largeError, HttpTransport.MAX_ERROR_BODY_BYTES))));
    assertThat(recorded.cancelled).isTrue();
    assertThat(recorded.readCount).isEqualTo(2);
    assertThat(timeoutExecutor.lastFuture.cancelled).isTrue();
  }

  @Test
  public void execute_non2xxShortBody_returnsBodyWithoutCancelling() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info =
        responseInfo(
            503, ImmutableList.of(new SimpleImmutableEntry<>("Content-Type", "text/plain")));

    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.driveRead("unavailable".getBytes(UTF_8), info);
    recorded.callback.onSucceeded(recorded.urlRequest, info);

    assertThat(future.get())
        .isEqualTo(HttpResponse.create(503, "text/plain", ByteString.copyFromUtf8("unavailable")));
    assertThat(recorded.cancelled).isFalse();
  }

  @Test
  public void execute_redirect_followsRedirect() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/start"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo redirectInfo = responseInfo(302);
    UrlResponseInfo finalInfo = responseInfo(200);

    recorded.callback.onRedirectReceived(
        recorded.urlRequest, redirectInfo, "https://example.com/next");
    recorded.callback.onResponseStarted(recorded.urlRequest, finalInfo);
    recorded.driveRead("ok".getBytes(UTF_8), finalInfo);
    recorded.callback.onSucceeded(recorded.urlRequest, finalInfo);

    assertThat(recorded.followRedirectCount).isEqualTo(1);
    assertThat(future.get()).isEqualTo(HttpResponse.create(200, "", ByteString.copyFromUtf8("ok")));
  }

  @Test
  public void execute_httpsToHttpRedirect_failsWithInvalidRequestExceptionAndCancels()
      throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/start"));
    RecordedUrlRequest recorded = lastRequest;

    recorded.callback.onRedirectReceived(
        recorded.urlRequest, responseInfo(302), "http://example.com/cleartext?token=secret");

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
    assertThat(thrown).hasCauseThat().hasMessageThat().doesNotContain("secret");
    assertThat(recorded.followRedirectCount).isEqualTo(0);
    assertThat(recorded.cancelled).isTrue();
  }

  @Test
  public void execute_httpsToLocalhostHttpRedirect_failsWithInvalidRequestExceptionAndCancels()
      throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/start"));
    RecordedUrlRequest recorded = lastRequest;

    recorded.callback.onRedirectReceived(
        recorded.urlRequest, responseInfo(302), "http://localhost:8080/next");

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
    assertThat(recorded.followRedirectCount).isEqualTo(0);
    assertThat(recorded.cancelled).isTrue();
  }

  @Test
  public void execute_crossOriginHttpsRedirectWithoutHeaders_followsRedirect() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/start"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo finalInfo = responseInfo(200);

    recorded.callback.onRedirectReceived(
        recorded.urlRequest, responseInfo(302), "https://cdn.other.example/next");
    recorded.callback.onResponseStarted(recorded.urlRequest, finalInfo);
    recorded.driveRead("ok".getBytes(UTF_8), finalInfo);
    recorded.callback.onSucceeded(recorded.urlRequest, finalInfo);

    assertThat(recorded.followRedirectCount).isEqualTo(1);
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
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo finalInfo = responseInfo(200);

    recorded.callback.onRedirectReceived(
        recorded.urlRequest, responseInfo(302), "https://EXAMPLE.COM:443/next");
    recorded.callback.onResponseStarted(recorded.urlRequest, finalInfo);
    recorded.callback.onSucceeded(recorded.urlRequest, finalInfo);

    assertThat(recorded.followRedirectCount).isEqualTo(1);
    assertThat(future.get().statusCode()).isEqualTo(200);

    HttpRequest customPortRequest =
        HttpRequest.create(
            "GET",
            URI.create("https://example.com:8443/start"),
            ImmutableMap.of("x-goog-api-key", "secret"),
            ByteString.EMPTY,
            MAX_RESPONSE_BYTES);
    ListenableFuture<HttpResponse> customPortFuture = transport.execute(customPortRequest);
    RecordedUrlRequest customPortRecorded = lastRequest;

    customPortRecorded.callback.onRedirectReceived(
        customPortRecorded.urlRequest, responseInfo(302), "https://example.com:8443/next");
    customPortRecorded.callback.onResponseStarted(customPortRecorded.urlRequest, finalInfo);
    customPortRecorded.callback.onSucceeded(customPortRecorded.urlRequest, finalInfo);

    assertThat(customPortRecorded.followRedirectCount).isEqualTo(1);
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
      RecordedUrlRequest recorded = lastRequest;

      recorded.callback.onRedirectReceived(
          recorded.urlRequest, responseInfo(302), crossOriginTarget);

      ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
      assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
      assertThat(thrown).hasCauseThat().hasMessageThat().doesNotContain("secret");
      assertThat(recorded.followRedirectCount).isEqualTo(0);
      assertThat(recorded.cancelled).isTrue();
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
    RecordedUrlRequest multiHopRecorded = lastRequest;

    multiHopRecorded.callback.onRedirectReceived(
        multiHopRecorded.urlRequest, responseInfo(302), "https://example.com/hop1");
    multiHopRecorded.callback.onRedirectReceived(
        multiHopRecorded.urlRequest, responseInfo(302), "https://other.example.com/hop2");

    ExecutionException thrown = assertThrows(ExecutionException.class, multiHopFuture::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
    assertThat(multiHopRecorded.followRedirectCount).isEqualTo(1);
    assertThat(multiHopRecorded.cancelled).isTrue();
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
    RecordedUrlRequest recorded = lastRequest;

    recorded.callback.onRedirectReceived(
        recorded.urlRequest, responseInfo(307), "https://other.example.com/upload");

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
    assertThat(recorded.followRedirectCount).isEqualTo(0);
    assertThat(recorded.cancelled).isTrue();
  }

  @Test
  public void execute_onFailed_failsFutureWithHttpException() {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    RecordedUrlRequest recorded = lastRequest;
    HttpException error = new HttpException("network failure", null);

    recorded.callback.onFailed(recorded.urlRequest, /* info= */ null, error);

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isSameInstanceAs(error);
    assertThat(timeoutExecutor.lastFuture.cancelled).isTrue();
  }

  @Test
  public void execute_non2xxThenOnFailed_returnsStatusAndBodyReadSoFar() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info =
        responseInfo(
            503, ImmutableList.of(new SimpleImmutableEntry<>("Content-Type", "text/plain")));
    HttpException error = new HttpException("read failed", null);

    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.driveRead("partial".getBytes(UTF_8), info);
    recorded.callback.onFailed(recorded.urlRequest, info, error);

    assertThat(future.get())
        .isEqualTo(HttpResponse.create(503, "text/plain", ByteString.copyFromUtf8("partial")));
    assertThat(timeoutExecutor.lastFuture.cancelled).isTrue();
  }

  @Test
  public void execute_2xxThenOnFailed_failsFutureWithHttpException() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    HttpException error = new HttpException("read failed", null);

    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.driveRead("partial".getBytes(UTF_8), info);
    recorded.callback.onFailed(recorded.urlRequest, info, error);

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isSameInstanceAs(error);
    assertThat(timeoutExecutor.lastFuture.cancelled).isTrue();
  }

  @Test
  public void execute_cancelledFuture_cancelsRequest() {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    RecordedUrlRequest recorded = lastRequest;

    assertThat(future.cancel(true)).isTrue();
    recorded.callback.onCanceled(recorded.urlRequest, /* info= */ null);

    assertThat(future.isCancelled()).isTrue();
    assertThat(recorded.cancelled).isTrue();
    assertThat(timeoutExecutor.lastFuture.cancelled).isTrue();
  }

  @Test
  public void execute_timeout_failsWithSocketTimeoutExceptionAndCancels() {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    RecordedUrlRequest recorded = lastRequest;

    assertThat(timeoutExecutor.lastDelayMillis).isEqualTo(TIMEOUT.toMillis());
    timeoutExecutor.lastCommand.run();
    recorded.callback.onCanceled(recorded.urlRequest, /* info= */ null);

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(SocketTimeoutException.class);
    assertThat(thrown).hasCauseThat().hasMessageThat().isEqualTo("Request timed out");
    assertThat(recorded.cancelled).isTrue();
  }

  @Test
  public void execute_builderThrowsRuntimeException_failsFuture() {
    RuntimeException failure = new IllegalStateException("builder failed");
    builderException = failure;

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isSameInstanceAs(failure);
    assertThat(timeoutExecutor.lastCommand).isNull();
  }

  @Test
  public void execute_builderThrowsIllegalArgumentException_failsWithSanitizedInvalidRequest() {
    builderException = new IllegalArgumentException("Invalid header x-goog-api-key=secret-key");

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
    assertThat(thrown).hasCauseThat().hasMessageThat().doesNotContain("secret-key");
    assertThat(thrown.getCause().getCause()).isNull();
    assertThat(timeoutExecutor.lastCommand).isNull();
  }

  @Test
  public void execute_startThrowsIllegalArgumentException_failsWithSanitizedInvalidRequest() {
    startException = new IllegalArgumentException("Invalid header x-goog-api-key=secret-key");

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));

    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
    assertThat(thrown).hasCauseThat().hasMessageThat().doesNotContain("secret-key");
    assertThat(thrown.getCause().getCause()).isNull();
    assertThat(lastRequest.cancelled).isTrue();
    assertThat(timeoutExecutor.lastCommand).isNull();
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
    assertThrows(NullPointerException.class, () -> new HttpEngineHttpTransport(null));
    HttpEngineHttpTransportDeps.Builder builder = HttpEngineHttpTransportDeps.builder();
    assertThrows(NullPointerException.class, () -> builder.setEngine(null));
    assertThrows(NullPointerException.class, () -> builder.setCallbackExecutor(null));
    assertThrows(NullPointerException.class, () -> builder.setRequestTimeout(null));
    HttpEngineHttpTransportDeps zeroTimeout =
        HttpEngineHttpTransportDeps.builder()
            .setEngine(engine)
            .setCallbackExecutor(callbackExecutor)
            .setTimeoutExecutor(timeoutExecutor)
            .setRequestTimeout(Duration.ZERO)
            .build();
    assertThrows(IllegalArgumentException.class, () -> new HttpEngineHttpTransport(zeroTimeout));
    HttpEngineHttpTransportDeps negativeTimeout =
        HttpEngineHttpTransportDeps.builder()
            .setEngine(engine)
            .setCallbackExecutor(callbackExecutor)
            .setTimeoutExecutor(timeoutExecutor)
            .setRequestTimeout(Duration.ofSeconds(-1))
            .build();
    assertThrows(
        IllegalArgumentException.class, () -> new HttpEngineHttpTransport(negativeTimeout));
    HttpEngineHttpTransportDeps subMillisecondTimeout =
        HttpEngineHttpTransportDeps.builder()
            .setEngine(engine)
            .setCallbackExecutor(callbackExecutor)
            .setTimeoutExecutor(timeoutExecutor)
            .setRequestTimeout(Duration.ofNanos(999_999))
            .build();
    assertThrows(
        IllegalArgumentException.class, () -> new HttpEngineHttpTransport(subMillisecondTimeout));
    HttpEngineHttpTransportDeps directCallback =
        HttpEngineHttpTransportDeps.builder()
            .setEngine(engine)
            .setCallbackExecutor(directExecutor())
            .build();
    assertThrows(IllegalArgumentException.class, () -> new HttpEngineHttpTransport(directCallback));
  }

  @Test
  public void execute_hugeTimeout_clampsToLongMaxMillis() throws Exception {
    HttpEngineHttpTransport hugeTimeoutTransport =
        new HttpEngineHttpTransport(
            HttpEngineHttpTransportDeps.builder()
                .setEngine(engine)
                .setCallbackExecutor(callbackExecutor)
                .setTimeoutExecutor(timeoutExecutor)
                .setRequestTimeout(Duration.ofSeconds(Long.MAX_VALUE))
                .build());

    ListenableFuture<HttpResponse> future =
        hugeTimeoutTransport.execute(get("https://example.com/test"));
    assertThat(timeoutExecutor.lastDelayMillis).isEqualTo(Long.MAX_VALUE);
    UrlResponseInfo info = responseInfo(200);
    lastRequest.callback.onResponseStarted(lastRequest.urlRequest, info);
    lastRequest.callback.onSucceeded(lastRequest.urlRequest, info);
    var unused = future.get();
  }

  @Test
  public void execute_nullRequest_throwsNullPointerException() {
    assertThrows(NullPointerException.class, () -> transport.execute(null));
  }

  @Test
  public void execute_nonHttpsInitialUrl_failsWithInvalidRequestExceptionWithoutStartingRequest() {
    for (String badUrl :
        ImmutableList.of(
            "http://example.com/cleartext",
            "http://localhost:8080/test",
            "HTTP://LOCALHOST:8080/test",
            "https://" + "/no-host")) {
      ListenableFuture<HttpResponse> future = transport.execute(get(badUrl));

      ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
      assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
      assertThat(lastRequest).isNull();
      assertThat(timeoutExecutor.lastCommand).isNull();
    }
  }

  @Test
  public void execute_caseInsensitiveSchemeAndHost_succeeds() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("HTTPS://EXAMPLE.COM/test"));
    UrlResponseInfo info = responseInfo(200);
    lastRequest.callback.onResponseStarted(lastRequest.urlRequest, info);
    lastRequest.callback.onSucceeded(lastRequest.urlRequest, info);
    assertThat(future.get().statusCode()).isEqualTo(200);
  }

  @Test
  public void execute_postWithoutContentType_failsWithInvalidRequestException() {
    for (ImmutableMap<String, String> headers :
        ImmutableList.of(
            ImmutableMap.<String, String>of(), ImmutableMap.of("Content-Type", "   "))) {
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
  }

  @Test
  public void execute_disallowedRedirects_failWithInvalidRequestExceptionAndCancel()
      throws Exception {
    for (String badRedirect :
        Arrays.asList(
            "http://example.com/next",
            "http://localhost:8080/next",
            "https://" + "/no-host",
            "https://bad url",
            "/relative/next",
            null)) {
      ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/start"));
      RecordedUrlRequest recorded = lastRequest;

      recorded.callback.onRedirectReceived(recorded.urlRequest, responseInfo(302), badRedirect);

      ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
      assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
      assertThat(recorded.followRedirectCount).isEqualTo(0);
      assertThat(recorded.cancelled).isTrue();
    }
  }

  @Test
  public void execute_invalidResponseCode_failsWithIOExceptionAndCancels() throws Exception {
    for (int invalidCode : new int[] {0, 99}) {
      ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
      RecordedUrlRequest recorded = lastRequest;

      recorded.callback.onResponseStarted(recorded.urlRequest, responseInfo(invalidCode));

      ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
      assertThat(thrown).hasCauseThat().isInstanceOf(IOException.class);
      assertThat(thrown)
          .hasCauseThat()
          .hasMessageThat()
          .contains("Invalid HTTP response code: " + invalidCode);
      assertThat(recorded.cancelled).isTrue();
      assertThat(timeoutExecutor.lastFuture.cancelled).isTrue();
    }
  }

  @Test
  public void execute_statusCodeBoundaries_respect2xxRange() throws Exception {
    byte[] overMaxError = new byte[HttpTransport.MAX_ERROR_BODY_BYTES + 10];
    Arrays.fill(overMaxError, (byte) 'E');
    for (int non2xx : new int[] {100, 199, 300}) {
      ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
      RecordedUrlRequest recorded = lastRequest;
      UrlResponseInfo info = responseInfo(non2xx);

      recorded.callback.onResponseStarted(recorded.urlRequest, info);
      recorded.driveRead(overMaxError, info);

      HttpResponse response = future.get();
      assertThat(response.statusCode()).isEqualTo(non2xx);
      assertThat(response.body().size()).isEqualTo(HttpTransport.MAX_ERROR_BODY_BYTES);
      assertThat(recorded.cancelled).isTrue();
    }

    ListenableFuture<HttpResponse> ok299 = transport.execute(get("https://example.com/test"));
    RecordedUrlRequest okRequest = lastRequest;
    UrlResponseInfo info299 = responseInfo(299);
    okRequest.callback.onResponseStarted(okRequest.urlRequest, info299);
    okRequest.driveRead(new byte[0], info299);
    okRequest.driveRead("ok".getBytes(UTF_8), info299);
    okRequest.callback.onSucceeded(okRequest.urlRequest, info299);
    assertThat(ok299.get()).isEqualTo(HttpResponse.create(299, "", ByteString.copyFromUtf8("ok")));
  }

  @Test
  public void execute_non2xxExactMaxErrorBodyBytes_truncatesAndCancels() throws Exception {
    byte[] exactError = new byte[HttpTransport.MAX_ERROR_BODY_BYTES];
    Arrays.fill(exactError, (byte) 'X');

    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info = responseInfo(500);

    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.driveRead(exactError, info);

    assertThat(future.get().body()).isEqualTo(ByteString.copyFrom(exactError));
    assertThat(recorded.cancelled).isTrue();
  }

  @Test
  public void execute_non2xxThenOnFailedWithNullInfo_returnsCachedStatusAndBody() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info =
        responseInfo(
            503, ImmutableList.of(new SimpleImmutableEntry<>("Content-Type", "text/plain")));
    HttpException error = new HttpException("read failed", null);

    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.driveRead("partial".getBytes(UTF_8), info);
    recorded.callback.onFailed(recorded.urlRequest, /* info= */ null, error);

    assertThat(future.get())
        .isEqualTo(HttpResponse.create(503, "text/plain", ByteString.copyFromUtf8("partial")));
  }

  @Test
  public void execute_spontaneousOnCanceled_cancelsFuture() {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    RecordedUrlRequest recorded = lastRequest;

    recorded.callback.onCanceled(recorded.urlRequest, /* info= */ null);

    assertThat(future.isCancelled()).isTrue();
    assertThat(timeoutExecutor.lastFuture.cancelled).isTrue();
  }

  @Test
  public void execute_callbacksAfterFutureDone_cancelAndIgnore() throws Exception {
    ListenableFuture<HttpResponse> redirectFuture =
        transport.execute(get("https://example.com/test"));
    RecordedUrlRequest redirectRequest = lastRequest;
    redirectFuture.cancel(false);
    redirectRequest.cancelled = false;
    redirectRequest.callback.onRedirectReceived(
        redirectRequest.urlRequest, responseInfo(302), "https://example.com/next");
    assertThat(redirectRequest.followRedirectCount).isEqualTo(0);
    assertThat(redirectRequest.cancelled).isTrue();

    ListenableFuture<HttpResponse> startFuture = transport.execute(get("https://example.com/test"));
    RecordedUrlRequest startRequest = lastRequest;
    startFuture.cancel(false);
    startRequest.cancelled = false;
    startRequest.callback.onResponseStarted(startRequest.urlRequest, responseInfo(200));
    assertThat(startRequest.readCount).isEqualTo(0);
    assertThat(startRequest.cancelled).isTrue();

    ListenableFuture<HttpResponse> readFuture = transport.execute(get("https://example.com/test"));
    RecordedUrlRequest readRequest = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    readRequest.callback.onResponseStarted(readRequest.urlRequest, info);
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
            lastRequest.callback.onResponseStarted(lastRequest.urlRequest, info);
          } catch (Exception e) {
            throw new AssertionError(e);
          }
          lastRequest.callback.onSucceeded(lastRequest.urlRequest, info);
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
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo badInfo = mock(UrlResponseInfo.class);
    Error error = new OutOfMemoryError("callback oom");
    when(badInfo.getHttpStatusCode()).thenThrow(error);

    Error rethrown =
        assertThrows(
            OutOfMemoryError.class,
            () -> recorded.callback.onResponseStarted(recorded.urlRequest, badInfo));

    assertThat(rethrown).isSameInstanceAs(error);
    assertThat(recorded.cancelled).isTrue();
    ExecutionException thrown = assertThrows(ExecutionException.class, future::get);
    assertThat(thrown).hasCauseThat().isSameInstanceAs(error);
  }

  @Test
  public void execute_cachedResponse_reportsZeroReceivedByteCount() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/resource"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    when(info.wasCached()).thenReturn(true);
    when(info.getReceivedByteCount()).thenReturn(0L);
    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.driveRead("cached".getBytes(UTF_8), info);
    recorded.callback.onSucceeded(recorded.urlRequest, info);

    HttpResponse response = future.get();
    assertThat(response.body()).isEqualTo(ByteString.copyFromUtf8("cached"));
    assertThat(response.receivedByteCount()).hasValue(0);
  }

  @Test
  public void execute_uncachedWithPositiveReceivedByteCount_reportsWireBytes() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/resource"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    when(info.wasCached()).thenReturn(false);
    when(info.getReceivedByteCount()).thenReturn(640L);
    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.driveRead("wire".getBytes(UTF_8), info);
    recorded.callback.onSucceeded(recorded.urlRequest, info);

    HttpResponse response = future.get();
    assertThat(response.body()).isEqualTo(ByteString.copyFromUtf8("wire"));
    assertThat(response.receivedByteCount()).hasValue(640);
  }

  @Test
  public void execute_revalidatedCachedResponse_reportsWireBytesOverWasCached() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/resource"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    when(info.wasCached()).thenReturn(true);
    when(info.getReceivedByteCount()).thenReturn(128L);
    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.driveRead("revalidated".getBytes(UTF_8), info);
    recorded.callback.onSucceeded(recorded.urlRequest, info);

    assertThat(future.get().receivedByteCount()).hasValue(128);
  }

  @Test
  public void execute_negativeReceivedByteCount_leavesReceivedByteCountEmpty() throws Exception {
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/resource"));
    RecordedUrlRequest recorded = lastRequest;
    UrlResponseInfo info = responseInfo(200);
    when(info.wasCached()).thenReturn(false);
    when(info.getReceivedByteCount()).thenReturn(-1L);
    recorded.callback.onResponseStarted(recorded.urlRequest, info);
    recorded.driveRead("unknown".getBytes(UTF_8), info);
    recorded.callback.onSucceeded(recorded.urlRequest, info);

    assertThat(future.get().receivedByteCount()).isEmpty();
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

  private static final class RecordedUrlRequest {
    final String url;
    final Executor callbackExecutor;
    final UrlRequest.Callback callback;
    final UrlRequest urlRequest;
    final List<Map.Entry<String, String>> headers = new ArrayList<>();
    String method;
    UploadDataProvider uploadDataProvider;
    Executor uploadExecutor;
    boolean cacheDisabled;
    boolean started;
    boolean cancelled;
    int followRedirectCount;
    int readCount;
    ByteBuffer pendingReadBuffer;

    RecordedUrlRequest(
        String url,
        Executor callbackExecutor,
        UrlRequest.Callback callback,
        UrlRequest urlRequest) {
      this.url = url;
      this.callbackExecutor = callbackExecutor;
      this.callback = callback;
      this.urlRequest = urlRequest;
    }

    void driveRead(byte[] chunk, UrlResponseInfo info) throws Exception {
      ByteBuffer buffer = pendingReadBuffer;
      pendingReadBuffer = null;
      buffer.put(chunk);
      callback.onReadCompleted(urlRequest, info, buffer);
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
