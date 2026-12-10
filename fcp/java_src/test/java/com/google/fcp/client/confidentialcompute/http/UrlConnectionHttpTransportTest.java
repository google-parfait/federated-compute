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

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static java.nio.charset.StandardCharsets.UTF_8;
import static java.util.concurrent.TimeUnit.SECONDS;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableMap;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.fcp.client.confidentialcompute.internal.http.FakeHttpUrlConnectionEngine;
import com.google.protobuf.ByteString;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.CookieHandler;
import java.net.CookieManager;
import java.net.HttpURLConnection;
import java.net.URI;
import java.net.URL;
import java.time.Duration;
import java.time.temporal.ChronoUnit;
import java.util.Arrays;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class UrlConnectionHttpTransportTest {

  private static final int MAX_RESPONSE_BYTES = 1024;

  private static HttpRequest get(String url) {
    return HttpRequest.create(
        "GET", URI.create(url), ImmutableMap.of(), ByteString.EMPTY, MAX_RESPONSE_BYTES);
  }

  @Test
  public void cachesResources_reflectsConstructorArg() {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();

    assertThat(
            new UrlConnectionHttpTransport(
                    UrlConnectionHttpTransportDeps.builder().setEngine(engine).build())
                .cachesResources())
        .isFalse();
    assertThat(
            new UrlConnectionHttpTransport(
                    UrlConnectionHttpTransportDeps.builder()
                        .setEngine(engine)
                        .setExecutor(directExecutor())
                        .build())
                .cachesResources())
        .isFalse();
    assertThat(
            new UrlConnectionHttpTransport(
                    UrlConnectionHttpTransportDeps.builder()
                        .setEngine(engine)
                        .setExecutor(directExecutor())
                        .setConnectTimeout(Duration.ofSeconds(1))
                        .setReadTimeout(Duration.ofSeconds(2))
                        .build())
                .cachesResources())
        .isFalse();
    assertThat(
            new UrlConnectionHttpTransport(
                    UrlConnectionHttpTransportDeps.builder()
                        .setEngine(engine)
                        .setExecutor(directExecutor())
                        .setConnectTimeout(Duration.ofSeconds(1))
                        .setReadTimeout(Duration.ofSeconds(2))
                        .setCachesResources(/* cachesResources= */ false)
                        .build())
                .cachesResources())
        .isFalse();
    assertThat(
            new UrlConnectionHttpTransport(
                    UrlConnectionHttpTransportDeps.builder()
                        .setEngine(engine)
                        .setExecutor(directExecutor())
                        .setConnectTimeout(Duration.ofSeconds(1))
                        .setReadTimeout(Duration.ofSeconds(2))
                        .setCachesResources(/* cachesResources= */ true)
                        .build())
                .cachesResources())
        .isTrue();
    assertThat(
            new UrlConnectionHttpTransport(
                    UrlConnectionHttpTransportDeps.builder()
                        .setEngine(engine)
                        .setExecutor(directExecutor())
                        .setCachesResources(/* cachesResources= */ false)
                        .build())
                .cachesResources())
        .isFalse();
    assertThat(
            new UrlConnectionHttpTransport(
                    UrlConnectionHttpTransportDeps.builder()
                        .setEngine(engine)
                        .setExecutor(directExecutor())
                        .setCachesResources(/* cachesResources= */ true)
                        .build())
                .cachesResources())
        .isTrue();
  }

  @Test
  public void execute_useCaches_enabledOnlyWhenTransportCachesAndRequestIsCacheable()
      throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 200, new byte[0]);
    UrlConnectionHttpTransport cachingTransport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .setCachesResources(/* cachesResources= */ true)
                .build());
    UrlConnectionHttpTransport nonCachingTransport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .setCachesResources(/* cachesResources= */ false)
                .build());
    HttpRequest cacheableGet =
        HttpRequest.create(
            "GET",
            URI.create("https://example.com/test"),
            ImmutableMap.of(),
            ByteString.EMPTY,
            MAX_RESPONSE_BYTES,
            /* cacheable= */ true);
    HttpRequest nonCacheableGet = get("https://example.com/test");

    var unused1 = cachingTransport.execute(cacheableGet).get();
    assertThat(engine.lastRequest().connection().getUseCaches()).isTrue();

    var unused2 = cachingTransport.execute(nonCacheableGet).get();
    assertThat(engine.lastRequest().connection().getUseCaches()).isFalse();

    var unused3 = nonCachingTransport.execute(cacheableGet).get();
    assertThat(engine.lastRequest().connection().getUseCaches()).isFalse();
  }

  @Test
  public void httpResponse_receivedByteCount_supportsEmptyAndNonNegativeWireCounts()
      throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 200, "abc".getBytes(UTF_8));
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder().setEngine(engine).build());

    HttpResponse fromUrlConnection = transport.execute(get("https://example.com/test")).get();

    assertThat(fromUrlConnection.receivedByteCount()).isEmpty();
    assertThat(HttpResponse.create(200, "", ByteString.EMPTY, 0).receivedByteCount()).hasValue(0);
    assertThat(HttpResponse.create(200, "", ByteString.EMPTY, 42).receivedByteCount()).hasValue(42);
    assertThrows(
        IllegalArgumentException.class, () -> HttpResponse.create(200, "", ByteString.EMPTY, -1));
  }

  @Test
  public void execute_get_setsTimeoutsNoCachingAndFollowRedirects() throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 200, new byte[0]);
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    var unused = transport.execute(get("https://example.com/test")).get();

    assertThat(engine.lastRequest().method()).isEqualTo("GET");
    assertThat(engine.lastRequest().connection().getConnectTimeout()).isEqualTo(10_000);
    assertThat(engine.lastRequest().connection().getReadTimeout()).isEqualTo(30_000);
    assertThat(engine.lastRequest().connection().getUseCaches()).isFalse();
    assertThat(engine.lastRequest().connection().getInstanceFollowRedirects()).isTrue();
    assertThat(engine.lastRequest().connection().getDoOutput()).isFalse();
    assertThat(engine.lastRequest().headers()).isEmpty();
    assertThat(engine.lastRequest().body()).isEmpty();
  }

  @Test
  public void execute_setsConfiguredTimeouts() throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 200, new byte[0]);
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .setConnectTimeout(Duration.ofMillis(1234))
                .setReadTimeout(Duration.ofMillis(5678))
                .build());

    var unused = transport.execute(get("https://example.com/test")).get();

    assertThat(engine.lastRequest().connection().getConnectTimeout()).isEqualTo(1234);
    assertThat(engine.lastRequest().connection().getReadTimeout()).isEqualTo(5678);
  }

  @Test
  public void constructor_negativeTimeout_throwsIllegalArgumentException() {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    assertThrows(
        IllegalArgumentException.class,
        () ->
            new UrlConnectionHttpTransport(
                UrlConnectionHttpTransportDeps.builder()
                    .setEngine(engine)
                    .setExecutor(directExecutor())
                    .setConnectTimeout(Duration.ofMillis(-1))
                    .setReadTimeout(Duration.ofSeconds(30))
                    .build()));
    assertThrows(
        IllegalArgumentException.class,
        () ->
            new UrlConnectionHttpTransport(
                UrlConnectionHttpTransportDeps.builder()
                    .setEngine(engine)
                    .setExecutor(directExecutor())
                    .setConnectTimeout(Duration.ofSeconds(10))
                    .setReadTimeout(Duration.ofMillis(-1))
                    .build()));
  }

  @Test
  public void constructor_timeoutUnderOneMillisecond_throwsIllegalArgumentException() {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    assertThrows(
        IllegalArgumentException.class,
        () ->
            new UrlConnectionHttpTransport(
                UrlConnectionHttpTransportDeps.builder()
                    .setEngine(engine)
                    .setExecutor(directExecutor())
                    .setConnectTimeout(Duration.ZERO)
                    .setReadTimeout(Duration.ofSeconds(30))
                    .build()));
    assertThrows(
        IllegalArgumentException.class,
        () ->
            new UrlConnectionHttpTransport(
                UrlConnectionHttpTransportDeps.builder()
                    .setEngine(engine)
                    .setExecutor(directExecutor())
                    .setConnectTimeout(Duration.ofSeconds(10))
                    .setReadTimeout(Duration.ofNanos(1))
                    .build()));
  }

  @Test
  public void execute_timeoutExceedingMaxInt_saturatesToMaxIntMillis() throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 200, new byte[0]);
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .setConnectTimeout(Duration.ofDays(365))
                .setReadTimeout(ChronoUnit.FOREVER.getDuration())
                .build());

    var unused = transport.execute(get("https://example.com/test")).get();

    assertThat(engine.lastRequest().connection().getConnectTimeout()).isEqualTo(Integer.MAX_VALUE);
    assertThat(engine.lastRequest().connection().getReadTimeout()).isEqualTo(Integer.MAX_VALUE);
  }

  @Test
  public void execute_post_sendsHeadersAndBody() throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 200, new byte[0]);
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    var unused =
        transport
            .execute(
                HttpRequest.create(
                    "POST",
                    URI.create("https://example.com/test"),
                    ImmutableMap.of("Content-Type", "application/x-protobuf", "x-custom", "value"),
                    ByteString.copyFromUtf8("hello"),
                    MAX_RESPONSE_BYTES))
            .get();

    assertThat(engine.lastRequest().url()).isEqualTo("https://example.com/test");
    assertThat(engine.lastRequest().method()).isEqualTo("POST");
    assertThat(engine.lastRequest().connection().getUseCaches()).isFalse();
    assertThat(engine.lastRequest().connection().getInstanceFollowRedirects()).isTrue();
    assertThat(engine.lastRequest().connection().getDoOutput()).isTrue();
    assertThat(engine.lastRequest().body()).isEqualTo("hello".getBytes(UTF_8));
    assertThat(engine.lastRequest().headers())
        .containsExactly("Content-Type", "application/x-protobuf", "x-custom", "value");
  }

  @Test
  public void execute_2xx_returnsResponseAndDoesNotDisconnect() throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 200, "response".getBytes(UTF_8), "application/x-protobuf+gzip");
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    HttpResponse response = transport.execute(get("https://example.com/test")).get();

    assertThat(response)
        .isEqualTo(
            HttpResponse.create(
                200, "application/x-protobuf+gzip", ByteString.copyFromUtf8("response")));
    assertThat(engine.lastRequest().connection().wasDisconnected()).isFalse();
  }

  @Test
  public void execute_noContentType_returnsEmptyContentType() throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 200, new byte[0]);
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    HttpResponse response = transport.execute(get("https://example.com/test")).get();

    assertThat(response.contentType()).isEmpty();
  }

  @Test
  public void execute_non2xx_returnsResponseAndDisconnects() throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 503, "unavailable".getBytes(UTF_8), "text/plain");
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    HttpResponse response = transport.execute(get("https://example.com/test")).get();

    assertThat(response)
        .isEqualTo(HttpResponse.create(503, "text/plain", ByteString.copyFromUtf8("unavailable")));
    assertThat(engine.lastRequest().connection().wasDisconnected()).isTrue();
  }

  @Test
  public void execute_longErrorBody_cutAtMaxErrorBodyBytes() throws Exception {
    byte[] largeError = new byte[100 * 1024];
    Arrays.fill(largeError, (byte) 'A');
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 500, largeError);
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    HttpResponse response = transport.execute(get("https://example.com/test")).get();

    assertThat(response.body())
        .isEqualTo(
            ByteString.copyFrom(Arrays.copyOf(largeError, HttpTransport.MAX_ERROR_BODY_BYTES)));
  }

  @Test
  public void execute_nullErrorStream_returnsEmptyBody() throws Exception {
    HttpUrlConnectionEngine engine = url -> new ErrorConnection(url, /* errorStream= */ null);
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    HttpResponse response = transport.execute(get("https://example.com/test")).get();

    assertThat(response).isEqualTo(HttpResponse.create(500, "", ByteString.EMPTY));
  }

  @Test
  public void execute_errorStreamThrowsOnRead_returnsEmptyBody() throws Exception {
    InputStream throwingStream =
        new InputStream() {
          @Override
          public int read() throws IOException {
            throw new IOException("Stream read failed");
          }

          @Override
          public int read(byte[] b, int off, int len) throws IOException {
            throw new IOException("Stream read failed");
          }
        };
    HttpUrlConnectionEngine engine = url -> new ErrorConnection(url, throwingStream);
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    HttpResponse response = transport.execute(get("https://example.com/test")).get();

    assertThat(response).isEqualTo(HttpResponse.create(500, "", ByteString.EMPTY));
  }

  @Test
  public void execute_bodyAtCap_isReturned() throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 200, new byte[MAX_RESPONSE_BYTES]);
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    HttpResponse response = transport.execute(get("https://example.com/test")).get();

    assertThat(response.body().size()).isEqualTo(MAX_RESPONSE_BYTES);
  }

  @Test
  public void execute_bodyLongerThanContentLength_readsWholeBody() throws Exception {
    byte[] body = "decoded response body".getBytes(UTF_8);
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo(
        "/test",
        req ->
            FakeHttpUrlConnectionEngine.FakeResponse.of(200, body)
                .withHeader("Content-Length", "4"));
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    HttpResponse response = transport.execute(get("https://example.com/test")).get();

    assertThat(response.body()).isEqualTo(ByteString.copyFrom(body));
  }

  @Test
  public void execute_bodyShorterThanContentLength_returnsBody() throws Exception {
    byte[] body = "short".getBytes(UTF_8);
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo(
        "/test",
        req ->
            FakeHttpUrlConnectionEngine.FakeResponse.of(200, body)
                .withHeader("Content-Length", "100"));
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    HttpResponse response = transport.execute(get("https://example.com/test")).get();

    assertThat(response.body()).isEqualTo(ByteString.copyFrom(body));
  }

  @Test
  public void execute_bodyMatchesContentLength_returnsBody() throws Exception {
    byte[] body = "exact".getBytes(UTF_8);
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo(
        "/test",
        req ->
            FakeHttpUrlConnectionEngine.FakeResponse.of(200, body)
                .withHeader("Content-Length", Integer.toString(body.length)));
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    HttpResponse response = transport.execute(get("https://example.com/test")).get();

    assertThat(response.body()).isEqualTo(ByteString.copyFrom(body));
  }

  @Test
  public void execute_bodyLargerThanFirstBuffer_sizesFromContentLength() throws Exception {
    byte[] body = new byte[20_000];
    for (int i = 0; i < body.length; i++) {
      body[i] = (byte) (i * 31);
    }
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo(
        "/test",
        req ->
            FakeHttpUrlConnectionEngine.FakeResponse.of(200, body)
                .withHeader("Content-Length", Integer.toString(body.length)));
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    HttpResponse response =
        transport
            .execute(
                HttpRequest.create(
                    "GET",
                    URI.create("https://example.com/test"),
                    ImmutableMap.of(),
                    ByteString.EMPTY,
                    /* maxResponseBytes= */ 64 * 1024))
            .get();

    assertThat(response.body()).isEqualTo(ByteString.copyFrom(body));
  }

  @Test
  public void execute_contentLengthExceedingCap_throwsIOExceptionAndDisconnects() {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo(
        "/test",
        req ->
            FakeHttpUrlConnectionEngine.FakeResponse.of(200, new byte[0])
                .withHeader("Content-Length", Integer.toString(MAX_RESPONSE_BYTES + 1)));
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    ExecutionException thrown =
        assertThrows(
            ExecutionException.class,
            () -> transport.execute(get("https://example.com/test")).get());

    assertThat(thrown).hasCauseThat().isInstanceOf(IOException.class);
    assertThat(thrown)
        .hasCauseThat()
        .hasMessageThat()
        .contains("Response body exceeded 1024 bytes");
    assertThat(engine.lastRequest().connection().wasDisconnected()).isTrue();
  }

  @Test
  public void execute_contentLengthWithinCapButBodyExceedsCap_throwsIOExceptionAndDisconnects() {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo(
        "/test",
        req ->
            FakeHttpUrlConnectionEngine.FakeResponse.of(200, new byte[MAX_RESPONSE_BYTES + 1])
                .withHeader("Content-Length", "4"));
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    ExecutionException thrown =
        assertThrows(
            ExecutionException.class,
            () -> transport.execute(get("https://example.com/test")).get());

    assertThat(thrown).hasCauseThat().isInstanceOf(IOException.class);
    assertThat(thrown)
        .hasCauseThat()
        .hasMessageThat()
        .contains("Response body exceeded 1024 bytes");
    assertThat(engine.lastRequest().connection().wasDisconnected()).isTrue();
  }

  @Test
  public void execute_postLargeBody_sendsIntactBody() throws Exception {
    byte[] largeBody = new byte[20_000];
    for (int i = 0; i < largeBody.length; i++) {
      largeBody[i] = (byte) (i * 31);
    }
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 200, new byte[0]);
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    var unused =
        transport
            .execute(
                HttpRequest.create(
                    "POST",
                    URI.create("https://example.com/test"),
                    ImmutableMap.of(),
                    ByteString.copyFrom(largeBody),
                    MAX_RESPONSE_BYTES))
            .get();

    assertThat(engine.lastRequest().body()).isEqualTo(largeBody);
  }

  @Test
  public void execute_bodyExceedingCap_throwsIOExceptionAndDisconnects() {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 200, new byte[MAX_RESPONSE_BYTES + 1]);
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    ExecutionException thrown =
        assertThrows(
            ExecutionException.class,
            () -> transport.execute(get("https://example.com/test")).get());

    assertThat(thrown).hasCauseThat().isInstanceOf(IOException.class);
    assertThat(thrown)
        .hasCauseThat()
        .hasMessageThat()
        .contains("Response body exceeded 1024 bytes");
    assertThat(engine.lastRequest().connection().wasDisconnected()).isTrue();
  }

  @Test
  public void execute_withGlobalCookieHandler_throwsWithoutOpeningConnection() {
    CookieHandler previous = CookieHandler.getDefault();
    CookieHandler.setDefault(new CookieManager());
    try {
      UrlConnectionHttpTransport transport =
          new UrlConnectionHttpTransport(
              UrlConnectionHttpTransportDeps.builder()
                  .setEngine(url -> {
                    throw new AssertionError("openConnection must not be called");
                  })
                  .setExecutor(directExecutor())
                  .build());

      ExecutionException thrown =
          assertThrows(
              ExecutionException.class,
              () -> transport.execute(get("https://example.com/v1/test")).get());

      assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
      assertThat(thrown).hasCauseThat().hasMessageThat().contains("CookieHandler");
    } finally {
      CookieHandler.setDefault(previous);
    }
  }

  @Test
  public void execute_cancelledFuture_disconnectsConnection() throws Exception {
    CountDownLatch connectionCreated = new CountDownLatch(1);
    CountDownLatch allowRead = new CountDownLatch(1);
    AtomicBoolean disconnected = new AtomicBoolean();

    HttpUrlConnectionEngine engine =
        url ->
            new HttpURLConnection(url) {
              @Override
              public void connect() {}

              @Override
              public void disconnect() {
                disconnected.set(true);
                allowRead.countDown();
              }

              @Override
              public boolean usingProxy() {
                return false;
              }

              @Override
              public int getResponseCode() throws IOException {
                connectionCreated.countDown();
                try {
                  allowRead.await();
                } catch (InterruptedException e) {
                  throw new IOException("interrupted", e);
                }
                return 200;
              }

              @Override
              public InputStream getInputStream() {
                return InputStream.nullInputStream();
              }
            };

    ExecutorService executor = Executors.newSingleThreadExecutor();
    try {
      UrlConnectionHttpTransport transport =
          new UrlConnectionHttpTransport(
              UrlConnectionHttpTransportDeps.builder()
                  .setEngine(engine)
                  .setExecutor(executor)
                  .build());
      ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));

      assertThat(connectionCreated.await(10, SECONDS)).isTrue();
      future.cancel(false);
      assertThat(allowRead.await(10, SECONDS)).isTrue();

      assertThat(future.isCancelled()).isTrue();
      assertThat(disconnected.get()).isTrue();
    } finally {
      executor.shutdown();
    }
  }

  @Test
  public void execute_cancelledBeforeConnectionIsUsed_disconnectsAndSendsNothing() {
    AtomicReference<Runnable> task = new AtomicReference<>();
    AtomicReference<ListenableFuture<HttpResponse>> future = new AtomicReference<>();
    AtomicBoolean disconnected = new AtomicBoolean();
    AtomicBoolean used = new AtomicBoolean();
    HttpUrlConnectionEngine engine =
        url -> {
          future.get().cancel(true);
          return new HttpURLConnection(url) {
            @Override
            public void connect() {
              used.set(true);
            }

            @Override
            public void disconnect() {
              disconnected.set(true);
            }

            @Override
            public boolean usingProxy() {
              return false;
            }

            @Override
            public int getResponseCode() {
              used.set(true);
              return 200;
            }
          };
        };
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(task::set)
                .build());
    future.set(transport.execute(get("https://example.com/test")));

    task.get().run();

    assertThat(disconnected.get()).isTrue();
    assertThat(used.get()).isFalse();
  }

  @Test
  public void execute_cancelledBeforeTaskRuns_neverOpensConnection() {
    AtomicReference<Runnable> task = new AtomicReference<>();
    AtomicBoolean opened = new AtomicBoolean();
    HttpUrlConnectionEngine engine =
        url -> {
          opened.set(true);
          throw new AssertionError("openConnection must not be called");
        };
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(task::set)
                .build());
    ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));
    assertThat(future.cancel(false)).isTrue();

    task.get().run();

    assertThat(opened.get()).isFalse();
  }

  @Test
  public void execute_post_setsFixedLengthStreamingMode() throws Exception {
    AtomicInteger fixedLength = new AtomicInteger(-1);
    ByteArrayOutputStream written = new ByteArrayOutputStream();
    HttpUrlConnectionEngine engine =
        url ->
            new HttpURLConnection(url) {
              @Override
              public void setFixedLengthStreamingMode(int contentLength) {
                fixedLength.set(contentLength);
                super.setFixedLengthStreamingMode(contentLength);
              }

              @Override
              public OutputStream getOutputStream() {
                return written;
              }

              @Override
              public int getResponseCode() {
                return 200;
              }

              @Override
              public InputStream getInputStream() {
                return InputStream.nullInputStream();
              }

              @Override
              public void connect() {}

              @Override
              public void disconnect() {}

              @Override
              public boolean usingProxy() {
                return false;
              }
            };
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    var unused =
        transport
            .execute(
                HttpRequest.create(
                    "POST",
                    URI.create("https://example.com/test"),
                    ImmutableMap.of(),
                    ByteString.copyFromUtf8("hello"),
                    MAX_RESPONSE_BYTES))
            .get();

    assertThat(fixedLength.get()).isEqualTo(5);
    assertThat(written.toByteArray()).isEqualTo("hello".getBytes(UTF_8));
  }

  @Test
  public void execute_invalidResponseCode_failsWithIOExceptionAndDisconnects() {
    AtomicBoolean disconnected = new AtomicBoolean();
    HttpUrlConnectionEngine engine =
        url ->
            new HttpURLConnection(url) {
              @Override
              public int getResponseCode() {
                return -1;
              }

              @Override
              public void connect() {}

              @Override
              public void disconnect() {
                disconnected.set(true);
              }

              @Override
              public boolean usingProxy() {
                return false;
              }
            };
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    ExecutionException thrown =
        assertThrows(
            ExecutionException.class,
            () -> transport.execute(get("https://example.com/test")).get());

    assertThat(thrown).hasCauseThat().isInstanceOf(IOException.class);
    assertThat(thrown).hasCauseThat().hasMessageThat().contains("-1");
    assertThat(disconnected.get()).isTrue();
  }

  @Test
  public void httpRequest_toString_redactsUriHeadersAndBody() {
    HttpRequest request =
        HttpRequest.create(
            "POST",
            URI.create("https://example.com/clients/SECRET_TOKEN?sig=SECRET_SIG"),
            ImmutableMap.of("x-goog-api-key", "SECRET_KEY"),
            ByteString.copyFromUtf8("SECRET_BODY"),
            MAX_RESPONSE_BYTES);

    String rendered = request.toString();

    assertThat(rendered).contains("POST");
    assertThat(rendered).contains("bodyBytes=11");
    assertThat(rendered).contains("maxResponseBytes=" + MAX_RESPONSE_BYTES);
    assertThat(rendered).contains("cacheable=false");
    assertThat(rendered).doesNotContain("SECRET_TOKEN");
    assertThat(rendered).doesNotContain("SECRET_SIG");
    assertThat(rendered).doesNotContain("SECRET_KEY");
    assertThat(rendered).doesNotContain("SECRET_BODY");
    assertThat(rendered).doesNotContain("example.com");

    HttpRequest cacheableGet =
        HttpRequest.create(
            "GET",
            URI.create("https://example.com/clients/SECRET_TOKEN"),
            ImmutableMap.of("x-goog-api-key", "SECRET_KEY"),
            ByteString.EMPTY,
            MAX_RESPONSE_BYTES,
            /* cacheable= */ true);
    String renderedCacheable = cacheableGet.toString();
    assertThat(renderedCacheable).contains("cacheable=true");
    assertThat(renderedCacheable).doesNotContain("SECRET_TOKEN");
    assertThat(renderedCacheable).doesNotContain("SECRET_KEY");
  }

  @Test
  public void httpRequest_cacheableNonGetOrWithBody_throwsIllegalArgumentException() {
    URI uri = URI.create("https://example.com/resource");
    ImmutableMap<String, String> headers = ImmutableMap.of();
    ByteString body = ByteString.copyFromUtf8("body");
    assertThrows(
        IllegalArgumentException.class,
        () ->
            HttpRequest.create(
                "POST", uri, headers, ByteString.EMPTY, MAX_RESPONSE_BYTES, /* cacheable= */ true));
    assertThrows(
        IllegalArgumentException.class,
        () ->
            HttpRequest.create(
                "GET", uri, headers, body, MAX_RESPONSE_BYTES, /* cacheable= */ true));
  }

  @Test
  public void execute_errorOnDirectExecutor_failsFutureWithError() {
    AssertionError error = new AssertionError("boom");
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(url -> {
                  throw error;
                })
                .setExecutor(directExecutor())
                .build());

    ExecutionException thrown =
        assertThrows(
            ExecutionException.class,
            () -> transport.execute(get("https://example.com/test")).get());

    assertThat(thrown).hasCauseThat().isSameInstanceAs(error);
  }

  @Test
  public void httpRequest_nonPositiveMaxResponseBytes_throwsIllegalArgumentException() {
    URI uri = URI.create("https://example.com");
    ImmutableMap<String, String> headers = ImmutableMap.of();

    assertThrows(
        IllegalArgumentException.class,
        () -> HttpRequest.create("GET", uri, headers, ByteString.EMPTY, 0));
    assertThrows(
        IllegalArgumentException.class,
        () -> HttpRequest.create("GET", uri, headers, ByteString.EMPTY, -1));
  }

  @Test
  public void execute_nonHttpsUrl_failsWithInvalidRequestExceptionWithoutOpening() {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    for (String url :
        new String[] {
          "http://example.com/SECRET",
          "http://127.0.0.1/SECRET",
          "file:///SECRET",
          "ftp://h/SECRET",
          "unknown://example.com/SECRET",
          "https:/SECRET",
          "https:SECRET",
        }) {
      ExecutionException thrown =
          assertThrows(ExecutionException.class, () -> transport.execute(get(url)).get());

      assertThat(thrown).hasCauseThat().isInstanceOf(InvalidRequestException.class);
      assertThat(thrown).hasCauseThat().hasMessageThat().doesNotContain("SECRET");
      assertThat(thrown).hasCauseThat().hasCauseThat().isNull();
    }
    assertThat(engine.requests()).isEmpty();
  }

  @Test
  public void execute_errorOnExecutor_failsFutureWithError() {
    AssertionError error = new AssertionError("boom");
    HttpUrlConnectionEngine engine =
        url -> {
          throw error;
        };
    ExecutorService executor = Executors.newSingleThreadExecutor();
    try {
      UrlConnectionHttpTransport transport =
          new UrlConnectionHttpTransport(
              UrlConnectionHttpTransportDeps.builder()
                  .setEngine(engine)
                  .setExecutor(executor)
                  .build());
      ListenableFuture<HttpResponse> future = transport.execute(get("https://example.com/test"));

      ExecutionException thrown =
          assertThrows(ExecutionException.class, () -> future.get(10, SECONDS));

      assertThat(thrown).hasCauseThat().isSameInstanceAs(error);
    } finally {
      executor.shutdown();
    }
  }

  @Test
  public void execute_httpLocalhost_isSent() throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 200, new byte[0]);
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    HttpResponse response = transport.execute(get("http://localhost:8080/test")).get();

    assertThat(response.statusCode()).isEqualTo(200);
  }

  @Test
  public void httpResponse_toString_redactsBody() {
    HttpResponse response =
        HttpResponse.create(200, "application/x-protobuf", ByteString.copyFromUtf8("SECRET_TOKEN"));

    String rendered = response.toString();

    assertThat(rendered).contains("statusCode=200");
    assertThat(rendered).contains("contentType=application/x-protobuf");
    assertThat(rendered).contains("bodyBytes=12");
    assertThat(rendered).doesNotContain("SECRET_TOKEN");
  }

  @Test
  public void execute_onAsyncExecutor_returnsResponse() throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 200, "ok".getBytes(UTF_8));
    ExecutorService executor = Executors.newSingleThreadExecutor();
    try {
      UrlConnectionHttpTransport transport =
          new UrlConnectionHttpTransport(
              UrlConnectionHttpTransportDeps.builder()
                  .setEngine(engine)
                  .setExecutor(executor)
                  .build());

      HttpResponse response = transport.execute(get("https://example.com/test")).get(10, SECONDS);

      assertThat(response.statusCode()).isEqualTo(200);
      assertThat(response.body().toStringUtf8()).isEqualTo("ok");
    } finally {
      executor.shutdown();
    }
  }

  @Test
  public void execute_chunkedBodyLargerThanFirstBuffer_readsWholeBody() throws Exception {
    byte[] payload = new byte[20_000];
    for (int i = 0; i < payload.length; i++) {
      payload[i] = (byte) (i * 31 + 7);
    }
    HttpUrlConnectionEngine engine =
        url ->
            new HttpURLConnection(url) {
              @Override
              public int getResponseCode() {
                return 200;
              }

              @Override
              public int getContentLength() {
                return -1;
              }

              @Override
              public InputStream getInputStream() {
                return new ByteArrayInputStream(payload);
              }

              @Override
              public void connect() {}

              @Override
              public void disconnect() {}

              @Override
              public boolean usingProxy() {
                return false;
              }
            };
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder().setEngine(engine).build());

    HttpResponse response =
        transport
            .execute(
                HttpRequest.create(
                    "GET",
                    URI.create("https://example.com/chunked"),
                    ImmutableMap.of(),
                    ByteString.EMPTY,
                    64 * 1024))
            .get();

    assertThat(response.body().toByteArray()).isEqualTo(payload);
  }

  @Test
  public void execute_smallContentLength_boundsReadBufferAndReadsOncePastEof() throws Exception {
    byte[] payload = "hello".getBytes(UTF_8);
    AtomicInteger maxReadLen = new AtomicInteger();
    HttpUrlConnectionEngine engine =
        url ->
            new HttpURLConnection(url) {
              @Override
              public int getResponseCode() {
                return 200;
              }

              @Override
              public int getContentLength() {
                return payload.length;
              }

              @Override
              public InputStream getInputStream() {
                return new ByteArrayInputStream(payload) {
                  @Override
                  public synchronized int read(byte[] b, int off, int len) {
                    maxReadLen.accumulateAndGet(len, Math::max);
                    return super.read(b, off, len);
                  }
                };
              }

              @Override
              public void connect() {}

              @Override
              public void disconnect() {}

              @Override
              public boolean usingProxy() {
                return false;
              }
            };
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .setConnectTimeout(Duration.ofMillis(1))
                .setReadTimeout(Duration.ofMillis(1))
                .build());

    HttpResponse response = transport.execute(get("https://example.com/small")).get();

    assertThat(response.body().toStringUtf8()).isEqualTo("hello");
    assertThat(maxReadLen.get()).isEqualTo(payload.length + 1);
  }

  @Test
  public void execute_chunkedBodyExceedingCap_stopsReadingNearCap() {
    byte[] payload = new byte[20_000];
    AtomicInteger bytesRead = new AtomicInteger();
    HttpUrlConnectionEngine engine =
        url ->
            new HttpURLConnection(url) {
              @Override
              public int getResponseCode() {
                return 200;
              }

              @Override
              public int getContentLength() {
                return -1;
              }

              @Override
              public InputStream getInputStream() {
                return new ByteArrayInputStream(payload) {
                  @Override
                  public synchronized int read(byte[] b, int off, int len) {
                    int n = super.read(b, off, len);
                    if (n > 0) {
                      bytesRead.addAndGet(n);
                    }
                    return n;
                  }
                };
              }

              @Override
              public void connect() {}

              @Override
              public void disconnect() {}

              @Override
              public boolean usingProxy() {
                return false;
              }
            };
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    ExecutionException thrown =
        assertThrows(
            ExecutionException.class,
            () -> transport.execute(get("https://example.com/huge")).get());

    assertThat(thrown).hasCauseThat().isInstanceOf(IOException.class);
    assertThat(bytesRead.get()).isAtMost(MAX_RESPONSE_BYTES + 1);
  }

  @Test
  public void execute_rejectedByExecutor_failsFutureWithRejectedExecutionException() {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(command -> {
                  throw new RejectedExecutionException("full");
                })
                .build());

    ExecutionException thrown =
        assertThrows(
            ExecutionException.class,
            () -> transport.execute(get("https://example.com/test")).get());

    assertThat(thrown).hasCauseThat().isInstanceOf(RejectedExecutionException.class);
    assertThat(engine.requests()).isEmpty();
  }

  @Test
  public void execute_configureFailure_disconnectsConnection() {
    AtomicBoolean disconnected = new AtomicBoolean();
    HttpUrlConnectionEngine engine =
        url ->
            new HttpURLConnection(url) {
              @Override
              public void connect() {}

              @Override
              public void disconnect() {
                disconnected.set(true);
              }

              @Override
              public boolean usingProxy() {
                return false;
              }
            };
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());
    HttpRequest badMethod =
        HttpRequest.create(
            "BAD METHOD",
            URI.create("https://example.com/test"),
            ImmutableMap.of(),
            ByteString.EMPTY,
            MAX_RESPONSE_BYTES);

    ExecutionException thrown =
        assertThrows(ExecutionException.class, () -> transport.execute(badMethod).get());

    assertThat(thrown).hasCauseThat().isInstanceOf(IOException.class);
    assertThat(disconnected.get()).isTrue();
  }

  @Test
  public void execute_responseCode99_failsWithIOException() {
    HttpUrlConnectionEngine engine =
        url ->
            new HttpURLConnection(url) {
              @Override
              public int getResponseCode() {
                return 99;
              }

              @Override
              public void connect() {}

              @Override
              public void disconnect() {}

              @Override
              public boolean usingProxy() {
                return false;
              }
            };
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    ExecutionException thrown =
        assertThrows(
            ExecutionException.class,
            () -> transport.execute(get("https://example.com/test")).get());

    assertThat(thrown).hasCauseThat().isInstanceOf(IOException.class);
    assertThat(thrown).hasCauseThat().hasMessageThat().contains("99");
  }

  @Test
  public void execute_enablesInstanceFollowRedirects() throws Exception {
    AtomicBoolean followRedirectsEnabled = new AtomicBoolean();
    HttpUrlConnectionEngine engine =
        url ->
            new HttpURLConnection(url) {
              @Override
              public void setInstanceFollowRedirects(boolean followRedirects) {
                super.setInstanceFollowRedirects(followRedirects);
                followRedirectsEnabled.set(followRedirects);
              }

              @Override
              public int getResponseCode() {
                return 200;
              }

              @Override
              public InputStream getInputStream() {
                return new ByteArrayInputStream(new byte[0]);
              }

              @Override
              public void connect() {}

              @Override
              public void disconnect() {}

              @Override
              public boolean usingProxy() {
                return false;
              }
            };
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    HttpResponse response = transport.execute(get("https://example.com/test")).get();

    assertThat(response.statusCode()).isEqualTo(200);
    assertThat(followRedirectsEnabled.get()).isTrue();
  }

  @Test
  public void execute_largeKnownContentLength_sizesOutputForSingleChunk() throws Exception {
    byte[] payload = new byte[20_000];
    for (int i = 0; i < payload.length; i++) {
      payload[i] = (byte) (i * 13 + 3);
    }
    HttpUrlConnectionEngine engine =
        url ->
            new HttpURLConnection(url) {
              @Override
              public int getResponseCode() {
                return 200;
              }

              @Override
              public int getContentLength() {
                return payload.length;
              }

              @Override
              public InputStream getInputStream() {
                return new ByteArrayInputStream(payload);
              }

              @Override
              public void connect() {}

              @Override
              public void disconnect() {}

              @Override
              public boolean usingProxy() {
                return false;
              }
            };
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    HttpResponse response =
        transport
            .execute(
                HttpRequest.create(
                    "GET",
                    URI.create("https://example.com/large"),
                    ImmutableMap.of(),
                    ByteString.EMPTY,
                    64 * 1024))
            .get();

    assertThat(response.body().toByteArray()).isEqualTo(payload);
    assertThat(response.body().asReadOnlyByteBufferList()).hasSize(1);
  }

  @Test
  public void execute_underReportedContentLength_spillsAndGrowsReadBuffer() throws Exception {
    byte[] payload = new byte[20_000];
    for (int i = 0; i < payload.length; i++) {
      payload[i] = (byte) (i * 17 + 5);
    }
    AtomicInteger maxReadLen = new AtomicInteger();
    HttpUrlConnectionEngine engine =
        url ->
            new HttpURLConnection(url) {
              @Override
              public int getResponseCode() {
                return 200;
              }

              @Override
              public int getContentLength() {
                return 5;
              }

              @Override
              public InputStream getInputStream() {
                return new ByteArrayInputStream(payload) {
                  @Override
                  public synchronized int read(byte[] b, int off, int len) {
                    maxReadLen.accumulateAndGet(len, Math::max);
                    return super.read(b, off, len);
                  }
                };
              }

              @Override
              public void connect() {}

              @Override
              public void disconnect() {}

              @Override
              public boolean usingProxy() {
                return false;
              }
            };
    UrlConnectionHttpTransport transport =
        new UrlConnectionHttpTransport(
            UrlConnectionHttpTransportDeps.builder()
                .setEngine(engine)
                .setExecutor(directExecutor())
                .build());

    HttpResponse response =
        transport
            .execute(
                HttpRequest.create(
                    "GET",
                    URI.create("https://example.com/decoded"),
                    ImmutableMap.of(),
                    ByteString.EMPTY,
                    64 * 1024))
            .get();

    assertThat(response.body().toByteArray()).isEqualTo(payload);
    assertThat(maxReadLen.get()).isEqualTo(8192);
  }

  /** A connection that answers 500 with the given error stream. */
  private static final class ErrorConnection extends HttpURLConnection {
    private final InputStream errorStream;

    ErrorConnection(URL url, InputStream errorStream) {
      super(url);
      this.errorStream = errorStream;
    }

    @Override
    public void connect() {}

    @Override
    public void disconnect() {}

    @Override
    public boolean usingProxy() {
      return false;
    }

    @Override
    public int getResponseCode() {
      return 500;
    }

    @Override
    public InputStream getErrorStream() {
      return errorStream;
    }
  }
}
