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

import com.google.auto.value.AutoValue;
import com.google.protobuf.ByteString;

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

  /** Creates a response. */
  public static HttpResponse create(int statusCode, String contentType, ByteString body) {
    return new AutoValue_HttpResponse(statusCode, contentType, body);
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
        + "}";
  }
}
