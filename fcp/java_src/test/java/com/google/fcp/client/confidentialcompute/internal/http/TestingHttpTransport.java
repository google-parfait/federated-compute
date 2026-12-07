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

import static java.util.concurrent.TimeUnit.SECONDS;

import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.SettableFuture;
import com.google.fcp.client.confidentialcompute.http.HttpRequest;
import com.google.fcp.client.confidentialcompute.http.HttpResponse;
import com.google.fcp.client.confidentialcompute.http.HttpTransport;
import com.google.protobuf.ByteString;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.LinkedBlockingQueue;

/**
 * A test {@link HttpTransport} whose requests stay in flight until the test answers them, like a
 * callback-based HTTP stack. {@link #execute} returns right away.
 */
public final class TestingHttpTransport implements HttpTransport {

  private final BlockingQueue<PendingRequest> requests = new LinkedBlockingQueue<>();

  @Override
  public ListenableFuture<HttpResponse> execute(HttpRequest request) {
    PendingRequest pending = new PendingRequest(request);
    requests.add(pending);
    return pending.response;
  }

  /** Waits for the next request that has not been returned yet and returns it. */
  public PendingRequest awaitRequest() throws InterruptedException {
    PendingRequest pending = requests.poll(10, SECONDS);
    if (pending == null) {
      throw new AssertionError("No request was sent");
    }
    return pending;
  }

  /** Whether a request was sent that {@link #awaitRequest} has not returned yet. */
  public boolean hasUnreturnedRequest() {
    return !requests.isEmpty();
  }

  /** A request in flight. */
  public static final class PendingRequest {
    private final HttpRequest request;
    private final SettableFuture<HttpResponse> response = SettableFuture.create();

    private PendingRequest(HttpRequest request) {
      this.request = request;
    }

    public HttpRequest request() {
      return request;
    }

    /** The future the transport returned for this request. */
    public ListenableFuture<HttpResponse> response() {
      return response;
    }

    /** Completes the request with a 200 response, on the calling thread. */
    public void respondOk(byte[] body) {
      respond(200, body);
    }

    /** Completes the request with {@code statusCode} and {@code body}, on the calling thread. */
    public void respond(int statusCode, byte[] body) {
      response.set(HttpResponse.create(statusCode, "", ByteString.copyFrom(body)));
    }
  }
}
