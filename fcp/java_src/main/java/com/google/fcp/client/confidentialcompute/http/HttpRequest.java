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

import com.google.auto.value.AutoValue;
import com.google.common.collect.ImmutableMap;
import com.google.protobuf.ByteString;
import java.net.URI;
import java.util.Map;
import java.util.Objects;

/** One HTTP request for an {@link HttpTransport} to send. */
@AutoValue
public abstract class HttpRequest {

  /** The HTTP method: {@code GET} or {@code POST}. */
  public abstract String method();

  /** The absolute URI. The client only passes HTTPS URIs, or {@code http://localhost} in tests. */
  public abstract URI uri();

  /** The headers to send, in order. */
  public abstract ImmutableMap<String, String> headers();

  /** The request body. Empty means the request has no body. */
  public abstract ByteString body();

  /**
   * The largest 2xx response body the client accepts. The transport fails the request instead of
   * returning a larger one, so that it never buffers more than this.
   */
  public abstract int maxResponseBytes();

  /**
   * Whether the transport may cache the response within its {@code Cache-Control} lifetime. Only
   * bodyless {@code GET} requests may be cacheable; the client sets this only for unauthenticated
   * downloads of immutable resources, never for protocol POSTs, polls, or uploads.
   */
  public abstract boolean cacheable();

  /**
   * Omits the URI, headers, and body: URIs carry bearer tokens and signed query strings, and
   * headers carry API keys and forwarding credentials.
   */
  @Override
  public final String toString() {
    return "HttpRequest{method="
        + method()
        + ", bodyBytes="
        + body().size()
        + ", maxResponseBytes="
        + maxResponseBytes()
        + ", cacheable="
        + cacheable()
        + ", <redacted>}";
  }

  /** Creates a non-cacheable request. */
  public static HttpRequest create(
      String method, URI uri, Map<String, String> headers, ByteString body, int maxResponseBytes) {
    return create(method, uri, headers, body, maxResponseBytes, /* cacheable= */ false);
  }

  /**
   * Creates a request.
   *
   * @throws IllegalArgumentException if {@code maxResponseBytes} is not positive, or if {@code
   *     cacheable} is true for a non-{@code GET} request or a request with a body
   */
  public static HttpRequest create(
      String method,
      URI uri,
      Map<String, String> headers,
      ByteString body,
      int maxResponseBytes,
      boolean cacheable) {
    checkArgument(maxResponseBytes > 0, "maxResponseBytes (%s) must be positive", maxResponseBytes);
    checkArgument(
        !cacheable || (Objects.equals(method, "GET") && body.isEmpty()),
        "only bodyless GET requests may be cacheable (method=%s, bodyBytes=%s)",
        method,
        body.size());
    return new AutoValue_HttpRequest(
        method, uri, ImmutableMap.copyOf(headers), body, maxResponseBytes, cacheable);
  }
}
