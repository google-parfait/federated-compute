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

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.util.concurrent.Futures.immediateCancelledFuture;
import static com.google.common.util.concurrent.Futures.immediateFailedFuture;
import static com.google.common.util.concurrent.Futures.immediateFuture;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;

import androidx.annotation.Nullable;
import com.google.common.collect.ImmutableMap;
import com.google.common.util.concurrent.SettableFuture;
import com.google.fcp.client.confidentialcompute.http.HttpRequest;
import com.google.fcp.client.confidentialcompute.http.HttpResponse;
import com.google.fcp.client.confidentialcompute.http.HttpTransport;
import com.google.fcp.client.confidentialcompute.http.InvalidRequestException;
import com.google.fcp.client.confidentialcompute.http.UrlConnectionHttpTransport;
import com.google.fcp.client.confidentialcompute.internal.cache.ResourceCache;
import com.google.protobuf.ByteString;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.net.SocketTimeoutException;
import java.net.URI;
import java.net.URISyntaxException;
import java.time.Duration;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import java.util.zip.GZIPOutputStream;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class FcpHttpClientTest {

  private static final HttpTransport NEVER_CALLED =
      request -> {
        throw new AssertionError("the transport must not be called");
      };

  @Test
  public void post_passesRequestToTransport() throws Exception {
    AtomicReference<HttpRequest> sent = new AtomicReference<>();
    FcpHttpClient client =
        new FcpHttpClient(
            request -> {
              sent.set(request);
              return immediateFuture(
                  HttpResponse.create(200, "", ByteString.copyFromUtf8("response")));
            },
            /* maxResponseBytes= */ 100);

    ByteString response =
        client.post(
            "https://example.com/v1/test?k=v",
            ByteString.copyFromUtf8("hello"),
            ImmutableMap.of("x-goog-api-key", "key"));

    assertThat(response).isEqualTo(ByteString.copyFromUtf8("response"));
    assertThat(sent.get().method()).isEqualTo("POST");
    assertThat(sent.get().uri()).isEqualTo(URI.create("https://example.com/v1/test?k=v"));
    assertThat(sent.get().headers())
        .containsExactly("Content-Type", "application/x-protobuf", "x-goog-api-key", "key")
        .inOrder();
    assertThat(sent.get().body()).isEqualTo(ByteString.copyFromUtf8("hello"));
    assertThat(sent.get().maxResponseBytes()).isEqualTo(100);
  }

  @Test
  public void get_passesRequestWithoutBodyOrContentType() throws Exception {
    AtomicReference<HttpRequest> sent = new AtomicReference<>();
    FcpHttpClient client =
        new FcpHttpClient(request -> {
          sent.set(request);
          return immediateFuture(HttpResponse.create(200, "", ByteString.EMPTY));
        });

    var unused = client.get("http://localhost:8080/v1/test", ImmutableMap.of());

    assertThat(sent.get().method()).isEqualTo("GET");
    assertThat(sent.get().headers()).isEmpty();
    assertThat(sent.get().body()).isEqualTo(ByteString.EMPTY);
  }

  @Test
  public void post_extraContentType_replacesDefault() throws Exception {
    AtomicReference<HttpRequest> sent = new AtomicReference<>();
    FcpHttpClient client =
        new FcpHttpClient(request -> {
          sent.set(request);
          return immediateFuture(HttpResponse.create(200, "", ByteString.EMPTY));
        });

    var unused =
        client.post(
            "https://example.com/upload",
            ByteString.copyFromUtf8("hello"),
            ImmutableMap.of("Content-Type", "application/octet-stream"));

    assertThat(sent.get().headers()).containsExactly("Content-Type", "application/octet-stream");
  }

  @Test
  public void post_lowercaseContentType_replacesDefault() throws Exception {
    AtomicReference<HttpRequest> sent = new AtomicReference<>();
    FcpHttpClient client =
        new FcpHttpClient(request -> {
          sent.set(request);
          return immediateFuture(HttpResponse.create(200, "", ByteString.EMPTY));
        });

    var unused =
        client.post(
            "https://example.com/upload",
            ByteString.copyFromUtf8("hello"),
            ImmutableMap.of("content-type", "application/octet-stream"));

    assertThat(sent.get().headers()).containsExactly("content-type", "application/octet-stream");
  }

  @Test
  public void execute_non2xxWithEmptyBody_exceptionMessageContainsErrorNone() {
    FcpHttpClient client =
        new FcpHttpClient(
            request -> immediateFuture(HttpResponse.create(503, "", ByteString.EMPTY)));

    FcpHttpException thrown =
        assertThrows(
            FcpHttpException.class,
            () -> client.get("https://example.com/v1/test", ImmutableMap.of()));

    assertThat(thrown.responseCode()).isEqualTo(503);
    assertThat(thrown).hasMessageThat().contains("Error: none");
  }

  @Test
  public void execute_transportThrows_countsNoBytes() {
    FcpHttpClient client =
        new FcpHttpClient(
            request -> immediateFailedFuture(new SocketTimeoutException("timed out")));

    assertThrows(
        SocketTimeoutException.class,
        () ->
            client.post(
                "https://example.com/v1/test",
                ByteString.copyFromUtf8("hello"),
                ImmutableMap.of()));

    assertThat(client.bytesUploaded()).isEqualTo(0);
    assertThat(client.bytesDownloaded()).isEqualTo(0);
  }

  @Test
  public void execute_countsRequestAndResponseBodyBytes() throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/ok", 200, "response".getBytes(UTF_8));
    engine.respondTo("/error", 500, "err".getBytes(UTF_8));
    FcpHttpClient client = new FcpHttpClient(new UrlConnectionHttpTransport(engine));

    var unused =
        client.post("https://example.com/ok", ByteString.copyFromUtf8("hello"), ImmutableMap.of());
    assertThrows(
        FcpHttpException.class,
        () ->
            client.post(
                "https://example.com/error", ByteString.copyFromUtf8("ab"), ImmutableMap.of()));

    assertThat(client.bytesUploaded()).isEqualTo("hello".length() + "ab".length());
    assertThat(client.bytesDownloaded()).isEqualTo("response".length() + "err".length());
  }

  @Test
  public void execute_longErrorBody_truncatedTo512CharsInExceptionMessage() {
    // 100 KiB error body consisting of repeating 'A's
    byte[] largeError = new byte[100 * 1024];
    Arrays.fill(largeError, (byte) 'A');
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 500, largeError);
    FcpHttpClient client = new FcpHttpClient(new UrlConnectionHttpTransport(engine));

    FcpHttpException thrown =
        assertThrows(
            FcpHttpException.class,
            () -> client.get("https://example.com/test", ImmutableMap.of()));

    String expectedPrefix = new String(new char[512]).replace('\0', 'A');
    assertThat(thrown).hasMessageThat().contains("Error: " + expectedPrefix + "...");
    assertThat(thrown).hasMessageThat().doesNotContain("none");
  }

  @Test
  public void execute_nonHttpsUrl_throwsIOExceptionWithRedactedUrl() {
    FcpHttpClient client = new FcpHttpClient(NEVER_CALLED);
    String url = "http://example.com/v1/x/clients/SECRET:abort?k=v";

    IOException thrown = assertThrows(IOException.class, () -> client.get(url, ImmutableMap.of()));

    assertThat(thrown).isInstanceOf(InvalidRequestException.class);
    assertThat(thrown).hasMessageThat().contains("Non-HTTPS URL rejected");
    assertThat(thrown).hasMessageThat().doesNotContain("SECRET");
    assertThat(thrown).hasMessageThat().doesNotContain("k=v");
  }

  @Test
  public void execute_httpLoopbackIp_isRejected() {
    FcpHttpClient client = new FcpHttpClient(NEVER_CALLED);

    IOException thrown =
        assertThrows(
            IOException.class,
            () -> client.get("http://127.0.0.1:8080/v1/test", ImmutableMap.of()));

    assertThat(thrown).isInstanceOf(InvalidRequestException.class);
    assertThat(thrown).hasMessageThat().contains("Non-HTTPS URL rejected");
  }

  @Test
  public void execute_httpsWithoutHost_isRejected() {
    FcpHttpClient client = new FcpHttpClient(NEVER_CALLED);

    for (String url : new String[] {"https:/clients/SECRET", "https:opaque?k=SECRET"}) {
      InvalidRequestException thrown =
          assertThrows(InvalidRequestException.class, () -> client.get(url, ImmutableMap.of()));
      assertThat(thrown).hasMessageThat().doesNotContain("SECRET");
    }
  }

  @Test
  public void execute_malformedUrlWithToken_chainsRedactedCause() {
    FcpHttpClient client = new FcpHttpClient(NEVER_CALLED);
    String url = "https://exa mple.com/clients/SECRET";

    IOException thrown = assertThrows(IOException.class, () -> client.get(url, ImmutableMap.of()));

    assertThat(thrown).isInstanceOf(InvalidRequestException.class);
    assertThat(thrown).hasMessageThat().contains("Malformed request URL");
    assertThat(thrown).hasMessageThat().doesNotContain("SECRET");
    assertThat(thrown).hasCauseThat().isInstanceOf(URISyntaxException.class);
    assertThat(thrown).hasCauseThat().hasMessageThat().contains("Illegal character");
    assertThat(thrown).hasCauseThat().hasMessageThat().doesNotContain("SECRET");
    assertThat(thrown.getCause().getStackTrace()).isNotEmpty();
    assertThat(thrown.getCause().getStackTrace()[0].getClassName()).startsWith("java.net.URI");
  }

  @Test
  public void execute_responseExceedingCap_throwsIOException() {
    byte[] data = new byte[20];
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 200, data);
    FcpHttpClient client =
        new FcpHttpClient(new UrlConnectionHttpTransport(engine), /* maxResponseBytes= */ 10);

    IOException thrown =
        assertThrows(
            IOException.class, () -> client.get("https://example.com/test", ImmutableMap.of()));

    assertThat(thrown).hasMessageThat().contains("Response body exceeded 10 bytes");
  }

  @Test
  public void execute_extraHeaders_areSent() throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 200, new byte[0]);
    FcpHttpClient client = new FcpHttpClient(new UrlConnectionHttpTransport(engine));

    var unused =
        client.get(
            "https://example.com/test",
            ImmutableMap.of("x-goog-api-key", "key", "x-custom", "value"));

    assertThat(engine.lastRequest().headers()).containsEntry("x-goog-api-key", "key");
    assertThat(engine.lastRequest().headers()).containsEntry("x-custom", "value");
    assertThat(engine.lastRequest().headers()).doesNotContainKey("Accept");
  }

  @Test
  public void post_emptyBody_sendsNoBodyAndNoContentType() throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("/test", 200, new byte[0]);
    FcpHttpClient client = new FcpHttpClient(new UrlConnectionHttpTransport(engine));

    ByteString response =
        client.post("https://example.com/test", ByteString.EMPTY, ImmutableMap.of());

    assertThat(response).isEmpty();
    assertThat(engine.lastRequest().headers()).doesNotContainKey("Content-Type");
    assertThat(engine.lastRequest().body()).isEmpty();
  }

  @Test
  public void getResource_gzipContentType_returnsGunzippedBody() throws Exception {
    byte[] plain = "resource".getBytes(UTF_8);
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("resource", 200, gzip(plain), "application/octet-stream+gzip");
    FcpHttpClient client = new FcpHttpClient(new UrlConnectionHttpTransport(engine));

    ByteString response = client.getResource("https://example.com/resource");

    assertThat(response).isEqualTo(ByteString.copyFrom(plain));
  }

  @Test
  public void getResource_gzipBodyLargerThanReadBuffer_returnsGunzippedBody() throws Exception {
    byte[] plain = new byte[20_000];
    for (int i = 0; i < plain.length; i++) {
      plain[i] = (byte) (i * 31);
    }
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("resource", 200, gzip(plain), "application/octet-stream+gzip");
    FcpHttpClient client = new FcpHttpClient(new UrlConnectionHttpTransport(engine));

    ByteString response = client.getResource("https://example.com/resource");

    assertThat(response).isEqualTo(ByteString.copyFrom(plain));
  }

  @Test
  public void getResource_gzipBodyDecompressesPastCap_throwsIOException() throws Exception {
    byte[] plain = new byte[1000];
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("resource", 200, gzip(plain), "application/x-protobuf+gzip");
    FcpHttpClient client =
        new FcpHttpClient(new UrlConnectionHttpTransport(engine), /* maxResponseBytes= */ 64);

    IOException thrown =
        assertThrows(IOException.class, () -> client.getResource("https://example.com/resource"));

    assertThat(thrown).hasMessageThat().contains("exceeded");
  }

  @Test
  public void get_gzipContentType_returnsGunzippedBody() throws Exception {
    byte[] plain = "resource".getBytes(UTF_8);
    byte[] compressed = gzip(plain);
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("resource", 200, compressed, "application/octet-stream+gzip");
    FcpHttpClient client = new FcpHttpClient(new UrlConnectionHttpTransport(engine));

    ByteString response = client.get("https://example.com/resource", ImmutableMap.of());

    assertThat(response).isEqualTo(ByteString.copyFrom(plain));
  }

  @Test
  public void constructor_nullTransport_throwsNullPointerException() {
    assertThrows(NullPointerException.class, () -> new FcpHttpClient(null));
  }

  @Test
  public void constructor_nonPositiveMaxResponseBytes_throwsIllegalArgumentException() {
    assertThrows(IllegalArgumentException.class, () -> new FcpHttpClient(NEVER_CALLED, 0));
    assertThrows(IllegalArgumentException.class, () -> new FcpHttpClient(NEVER_CALLED, -1));
  }

  @Test
  public void execute_customTransportOversizedErrorBody_truncatesWithoutFullDecode() {
    byte[] largeError = new byte[HttpTransport.MAX_ERROR_BODY_BYTES + 10_000];
    Arrays.fill(largeError, (byte) 'B');
    FcpHttpClient client =
        new FcpHttpClient(request ->
            immediateFuture(HttpResponse.create(500, "", ByteString.copyFrom(largeError))));

    FcpHttpException thrown =
        assertThrows(
            FcpHttpException.class,
            () -> client.get("https://example.com/test", ImmutableMap.of()));

    String expectedPrefix = new String(new char[512]).replace('\0', 'B');
    assertThat(thrown).hasMessageThat().contains("Error: " + expectedPrefix + "...");
  }

  @Test
  public void execute_customTransportOversized2xxBody_throwsIOException() {
    FcpHttpClient client =
        new FcpHttpClient(
            request ->
                immediateFuture(HttpResponse.create(200, "", ByteString.copyFrom(new byte[11]))),
            /* maxResponseBytes= */ 10);

    IOException thrown =
        assertThrows(
            IOException.class, () -> client.get("https://example.com/test", ImmutableMap.of()));

    assertThat(thrown).hasMessageThat().contains("Response body exceeded 10 bytes");
  }

  @Test
  public void execute_interrupted_cancelsRequestAndThrowsInterruptedException() {
    SettableFuture<HttpResponse> pending = SettableFuture.create();
    FcpHttpClient client =
        new FcpHttpClient(request -> {
          Thread.currentThread().interrupt();
          return pending;
        });

    try {
      assertThrows(
          InterruptedException.class,
          () -> client.get("https://example.com/v1/test", ImmutableMap.of()));
    } finally {
      // InterruptedException clears the interrupt flag before throwing.
      assertThat(Thread.interrupted()).isFalse();
    }

    assertThat(pending.isCancelled()).isTrue();
  }

  @Test
  public void execute_alreadyInterrupted_throwsWithoutCallingTransport() {
    FcpHttpClient client = new FcpHttpClient(NEVER_CALLED);

    Thread.currentThread().interrupt();
    try {
      assertThrows(
          InterruptedException.class,
          () -> client.get("https://example.com/v1/test", ImmutableMap.of()));
    } finally {
      assertThat(Thread.interrupted()).isFalse();
    }
  }

  @Test
  public void execute_transportCancelsFuture_throwsIOException() {
    FcpHttpClient client = new FcpHttpClient(request -> immediateCancelledFuture());

    IOException thrown =
        assertThrows(
            IOException.class, () -> client.get("https://example.com/v1/test", ImmutableMap.of()));

    assertThat(thrown).hasMessageThat().contains("cancelled");
  }

  @Test
  public void execute_transportReturnsNullFutureOrNullResponse_throwsNpeWithoutCountingBytes() {
    ByteString body = ByteString.copyFromUtf8("body");
    ImmutableMap<String, String> headers = ImmutableMap.of();
    FcpHttpClient nullFutureClient = new FcpHttpClient(request -> null);
    assertThrows(
        NullPointerException.class,
        () -> nullFutureClient.post("https://example.com/v1/test", body, headers));
    assertThat(nullFutureClient.bytesUploaded()).isEqualTo(0);

    FcpHttpClient nullResponseClient = new FcpHttpClient(request -> immediateFuture(null));
    assertThrows(
        NullPointerException.class,
        () -> nullResponseClient.post("https://example.com/v1/test", body, headers));
    assertThat(nullResponseClient.bytesUploaded()).isEqualTo(0);
  }

  @Test
  public void execute_customTransportOversizedRawGzipBody_throwsIOException() throws Exception {
    byte[] compressed = gzip("small".getBytes(UTF_8));
    byte[] padded = Arrays.copyOf(compressed, 200);
    FcpHttpClient client =
        new FcpHttpClient(
            request ->
                immediateFuture(
                    HttpResponse.create(
                        200, "application/octet-stream+gzip", ByteString.copyFrom(padded))),
            /* maxResponseBytes= */ 100);

    IOException thrown =
        assertThrows(
            IOException.class, () -> client.get("https://example.com/v1/test", ImmutableMap.of()));

    assertThat(thrown).hasMessageThat().contains("Response body exceeded 100 bytes");
  }

  @Test
  public void execute_exactMaxResponseBytes_succeedsForPlainAndGzip() throws Exception {
    byte[] exactPlain = new byte[10];
    Arrays.fill(exactPlain, (byte) 'a');
    FcpHttpClient plainClient =
        new FcpHttpClient(
            request ->
                immediateFuture(HttpResponse.create(200, "", ByteString.copyFrom(exactPlain))),
            /* maxResponseBytes= */ 10);
    assertThat(plainClient.get("https://example.com/plain", ImmutableMap.of()))
        .isEqualTo(ByteString.copyFrom(exactPlain));

    byte[] largeExact = new byte[10_000];
    Arrays.fill(largeExact, (byte) 'b');
    byte[] largeGzip = gzip(largeExact);
    FcpHttpClient gzipClient =
        new FcpHttpClient(
            request ->
                immediateFuture(
                    HttpResponse.create(
                        200, "application/octet-stream+gzip", ByteString.copyFrom(largeGzip))),
            /* maxResponseBytes= */ 10_000);
    assertThat(gzipClient.get("https://example.com/gzip", ImmutableMap.of()))
        .isEqualTo(ByteString.copyFrom(largeExact));
  }

  @Test
  public void execute_gzipLargePayloadExceedingCap_throwsIOException() throws Exception {
    byte[] tooBig = new byte[10_001];
    Arrays.fill(tooBig, (byte) 'c');
    byte[] compressed = gzip(tooBig);
    FcpHttpClient client =
        new FcpHttpClient(
            request ->
                immediateFuture(
                    HttpResponse.create(
                        200, "application/octet-stream+gzip", ByteString.copyFrom(compressed))),
            /* maxResponseBytes= */ 10_000);

    IOException thrown =
        assertThrows(
            IOException.class, () -> client.get("https://example.com/gzip", ImmutableMap.of()));

    assertThat(thrown).hasMessageThat().contains("Response body exceeded 10000 bytes");
  }

  @Test
  public void execute_emptyAndCorruptGzipBody_handledCleanly() throws Exception {
    byte[] emptyGzip = gzip(new byte[0]);
    FcpHttpClient emptyClient =
        new FcpHttpClient(request ->
            immediateFuture(
                HttpResponse.create(
                    200, "application/octet-stream+gzip", ByteString.copyFrom(emptyGzip))));
    assertThat(emptyClient.get("https://example.com/empty", ImmutableMap.of()))
        .isEqualTo(ByteString.EMPTY);

    FcpHttpClient corruptClient =
        new FcpHttpClient(request ->
            immediateFuture(
                HttpResponse.create(
                    200,
                    "application/octet-stream+gzip",
                    ByteString.copyFromUtf8("not-gzip-bytes"))));
    assertThrows(
        IOException.class,
        () -> corruptClient.get("https://example.com/corrupt", ImmutableMap.of()));
  }

  @Test
  public void execute_awaitUnwrapsRuntimeErrorAndCheckedExceptions() {
    IllegalStateException runtime = new IllegalStateException("bug");
    FcpHttpClient runtimeClient = new FcpHttpClient(request -> immediateFailedFuture(runtime));
    assertThat(
            assertThrows(
                IllegalStateException.class,
                () -> runtimeClient.get("https://example.com/r", ImmutableMap.of())))
        .isSameInstanceAs(runtime);

    AssertionError error = new AssertionError("boom");
    FcpHttpClient errorClient = new FcpHttpClient(request -> immediateFailedFuture(error));
    assertThat(
            assertThrows(
                AssertionError.class,
                () -> errorClient.get("https://example.com/e", ImmutableMap.of())))
        .isSameInstanceAs(error);

    Exception checked = new Exception("checked");
    FcpHttpClient checkedClient = new FcpHttpClient(request -> immediateFailedFuture(checked));
    IOException wrapped =
        assertThrows(
            IOException.class, () -> checkedClient.get("https://example.com/c", ImmutableMap.of()));
    assertThat(wrapped).hasCauseThat().isSameInstanceAs(checked);
  }

  @Test
  public void putHeader_replacesCaseInsensitively() {
    LinkedHashMap<String, String> headers = new LinkedHashMap<>();
    headers.put("X-Goog-Api-Key", "old");
    headers.put("content-type", "text/plain");
    FcpHttpClient.putHeader(headers, "x-goog-api-key", "new");
    FcpHttpClient.putAllHeaders(
        headers, ImmutableMap.of("Content-Type", "application/octet-stream"));

    assertThat(headers)
        .containsExactly("x-goog-api-key", "new", "Content-Type", "application/octet-stream");
  }

  @Test
  public void getResource_cacheMiss_downloadsAndStoresDecodedBody() throws Exception {
    byte[] plain = "resource".getBytes(UTF_8);
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("resource", 200, gzip(plain), "application/octet-stream+gzip");
    FakeResourceCache cache = new FakeResourceCache();
    FcpHttpClient client = new FcpHttpClient(new UrlConnectionHttpTransport(engine), cache);

    ByteString response =
        client.getResource("https://example.com/resource", "cache_id", Duration.ofDays(14));

    assertThat(response).isEqualTo(ByteString.copyFrom(plain));
    assertThat(cache.entries.get("cache_id")).isEqualTo(ByteString.copyFrom(plain));
    assertThat(cache.maxAges).containsExactly("cache_id", Duration.ofDays(14));
  }

  @Test
  public void getResource_cacheHit_sendsNoRequest() throws Exception {
    FakeResourceCache cache = new FakeResourceCache();
    cache.entries.put("cache_id", ByteString.copyFromUtf8("cached"));
    FcpHttpClient client = new FcpHttpClient(NEVER_CALLED, cache);

    ByteString response =
        client.getResource("https://example.com/resource", "cache_id", Duration.ofDays(14));

    assertThat(response).isEqualTo(ByteString.copyFromUtf8("cached"));
    assertThat(client.bytesDownloaded()).isEqualTo(0);
  }

  @Test
  public void getResource_emptyCacheId_downloadsAndStoresNothing() throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("resource", 200, "resource".getBytes(UTF_8));
    FakeResourceCache cache = new FakeResourceCache();
    cache.entries.put("", ByteString.copyFromUtf8("cached"));
    FcpHttpClient client = new FcpHttpClient(new UrlConnectionHttpTransport(engine), cache);

    ByteString response =
        client.getResource("https://example.com/resource", "", Duration.ofDays(14));

    assertThat(response).isEqualTo(ByteString.copyFromUtf8("resource"));
    assertThat(cache.maxAges).isEmpty();
  }

  @Test
  public void getResource_downloadFails_storesNothing() {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("resource", 503, new byte[0]);
    FakeResourceCache cache = new FakeResourceCache();
    FcpHttpClient client = new FcpHttpClient(new UrlConnectionHttpTransport(engine), cache);

    assertThrows(
        FcpHttpException.class,
        () -> client.getResource("https://example.com/resource", "cache_id", Duration.ofDays(14)));

    assertThat(cache.entries).isEmpty();
  }

  @Test
  public void getResource_withoutCache_downloadsEveryTime() throws Exception {
    FakeHttpUrlConnectionEngine engine = new FakeHttpUrlConnectionEngine();
    engine.respondTo("resource", 200, "resource".getBytes(UTF_8));
    FcpHttpClient client = new FcpHttpClient(new UrlConnectionHttpTransport(engine));

    var unused1 =
        client.getResource("https://example.com/resource", "cache_id", Duration.ofDays(14));
    var unused2 =
        client.getResource("https://example.com/resource", "cache_id", Duration.ofDays(14));

    assertThat(engine.requestsContaining("resource")).hasSize(2);
  }

  @Test
  public void getResource_nullCacheIdOrMaxAge_throwsNullPointerException() {
    FcpHttpClient client = new FcpHttpClient(NEVER_CALLED);
    assertThrows(
        NullPointerException.class,
        () -> client.getResource("https://example.com/r", null, Duration.ofDays(1)));
    assertThrows(
        NullPointerException.class, () -> client.getResource("https://example.com/r", "id", null));
  }

  @Test
  public void getResource_interruptedWithCachedEntry_throwsWithoutReadingCache() {
    FakeResourceCache cache = new FakeResourceCache();
    cache.put("cache_id", ByteString.copyFromUtf8("cached"), Duration.ofDays(14));
    FcpHttpClient client = new FcpHttpClient(NEVER_CALLED, cache);

    Thread.currentThread().interrupt();
    try {
      assertThrows(
          InterruptedException.class,
          () ->
              client.getResource("https://example.com/resource", "cache_id", Duration.ofDays(14)));
    } finally {
      assertThat(Thread.interrupted()).isFalse();
    }
  }

  @Test
  public void getResource_oversizedCachedEntry_downloadsFreshAndReplaces() throws Exception {
    FakeResourceCache cache = new FakeResourceCache();
    cache.put("cache_id", ByteString.copyFrom(new byte[20]), Duration.ofDays(14));
    FcpHttpClient client =
        new FcpHttpClient(
            request -> immediateFuture(HttpResponse.create(200, "", ByteString.copyFromUtf8("ok"))),
            cache,
            /* maxResponseBytes= */ 10);

    ByteString response =
        client.getResource("https://example.com/resource", "cache_id", Duration.ofDays(14));

    assertThat(response.toStringUtf8()).isEqualTo("ok");
    assertThat(cache.entries.get("cache_id")).isEqualTo(ByteString.copyFromUtf8("ok"));
  }

  @Test
  public void getResource_oversizedDownload_doesNotStoreInCache() throws Exception {
    FakeResourceCache cache = new FakeResourceCache();
    byte[] compressed = gzip(new byte[20]);
    FcpHttpClient client =
        new FcpHttpClient(
            request ->
                immediateFuture(
                    HttpResponse.create(
                        200, "application/octet-stream+gzip", ByteString.copyFrom(compressed))),
            cache,
            /* maxResponseBytes= */ 10);

    assertThrows(
        IOException.class,
        () -> client.getResource("https://example.com/resource", "cache_id", Duration.ofDays(14)));
    assertThat(cache.entries).isEmpty();
  }

  /** A cache that never expires or evicts, and records the max age of each put. */
  private static final class FakeResourceCache implements ResourceCache {
    final Map<String, ByteString> entries = new HashMap<>();
    final Map<String, Duration> maxAges = new HashMap<>();

    @Override
    @Nullable
    public ByteString get(String cacheId) {
      return entries.get(cacheId);
    }

    @Override
    public void put(String cacheId, ByteString data, Duration maxAge) {
      entries.put(cacheId, data);
      maxAges.put(cacheId, maxAge);
    }
  }

  private static byte[] gzip(byte[] data) throws IOException {
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    try (GZIPOutputStream gzipOut = new GZIPOutputStream(out)) {
      gzipOut.write(data);
    }
    return out.toByteArray();
  }
}
