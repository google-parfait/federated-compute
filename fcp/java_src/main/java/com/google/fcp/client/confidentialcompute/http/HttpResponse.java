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
import com.google.protobuf.ByteString;
import java.util.OptionalLong;

/** The response an {@link HttpTransport} received. */
@AutoValue
public abstract class HttpResponse {

  /** The HTTP status code of the final response, after redirects. */
  public abstract int statusCode();

  /** The {@code Content-Type} header value, or the empty string if the response has none. */
  public abstract String contentType();

  /**
   * The response body. For a status that is not 2xx it may be cut off after {@link
   * HttpTransport#MAX_ERROR_BODY_BYTES} bytes, and is empty if it could not be read.
   */
  public abstract ByteString body();

  /**
   * Network bytes received for this response, or empty if the transport does not report a count. A
   * local cache hit with no network traffic reports 0.
   */
  public abstract OptionalLong receivedByteCount();

  /** Creates a response with an empty {@link #receivedByteCount()}. */
  public static HttpResponse create(int statusCode, String contentType, ByteString body) {
    return new AutoValue_HttpResponse(statusCode, contentType, body, OptionalLong.empty());
  }

  /**
   * Creates a response with {@code receivedByteCount} network bytes received.
   *
   * @throws IllegalArgumentException if {@code receivedByteCount} is negative
   */
  public static HttpResponse create(
      int statusCode, String contentType, ByteString body, long receivedByteCount) {
    checkArgument(
        receivedByteCount >= 0, "receivedByteCount (%s) must not be negative", receivedByteCount);
    return new AutoValue_HttpResponse(
        statusCode, contentType, body, OptionalLong.of(receivedByteCount));
  }

  /** Omits the body, which can carry credentials or raw error payloads. */
  @Override
  public final String toString() {
    return "HttpResponse{statusCode="
        + statusCode()
        + ", contentType="
        + contentType()
        + ", bodyBytes="
        + body().size()
        + ", receivedByteCount="
        + receivedByteCount()
        + "}";
  }
}
