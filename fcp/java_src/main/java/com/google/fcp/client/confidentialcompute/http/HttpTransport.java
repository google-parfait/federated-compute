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

import com.google.common.util.concurrent.ListenableFuture;
import java.io.IOException;

/**
 * Sends one HTTP request and returns a future for the full response. All network traffic from the
 * confidential compute client goes through this interface, so a host can plug in its own HTTP
 * stack. The default is {@code HttpEngineHttpTransport} on API 34+, and {@link
 * UrlConnectionHttpTransport} on older API levels or when {@code HttpEngine} is unavailable.
 *
 * <p>An implementation satisfies the following contract:
 *
 * <ul>
 *   <li>It neither sends nor stores cookies.
 *   <li>When {@link HttpRequest#cacheable()} is false, it neither reads from nor writes to any
 *       cache. When true, it may cache and reuse the response within its {@code Cache-Control}
 *       lifetime.
 *   <li>It sends only HTTPS requests (plus {@code http://localhost} in tests) and follows redirects
 *       without downgrading from HTTPS to HTTP.
 *   <li>It sends the request's headers and body as given and adds no {@code Accept} header.
 *   <li>It returns the body as received. HTTP-level {@code Content-Encoding} is the
 *       implementation's to undo, but a body whose {@code Content-Type} ends with {@code +gzip} is
 *       left compressed.
 *   <li>It applies its own timeouts.
 * </ul>
 *
 * <p>{@link #execute} returns a {@link ListenableFuture} so that an implementation on a
 * callback-based HTTP stack does not hold a thread per request, and so that a request can be
 * cancelled. An implementation completes the future on a thread of its own choosing and stops the
 * request when the future is cancelled.
 */
public interface HttpTransport {

  /**
   * How much of the body of a response whose status is not 2xx the client uses. An implementation
   * may stop reading such a body after this many bytes.
   */
  int MAX_ERROR_BODY_BYTES = 2048;

  /**
   * Sends {@code request} and returns a future for the response, whatever its status.
   *
   * <p>If the request fails (e.g. timeout, DNS resolution failure, network error, or body larger
   * than {@link HttpRequest#maxResponseBytes}), the returned future fails with an {@link
   * IOException}. If the request cannot be sent as configured, the future fails with an {@link
   * InvalidRequestException}.
   */
  ListenableFuture<HttpResponse> execute(HttpRequest request);

  /**
   * Whether this transport caches {@link HttpRequest#cacheable()} responses. When true, the client
   * skips its built-in SQLite cache so resources are not stored twice. Defaults to false.
   */
  default boolean cachesResources() {
    return false;
  }
}
