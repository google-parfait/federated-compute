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

import static com.google.common.util.concurrent.MoreExecutors.directExecutor;

import com.google.auto.value.AutoValue;
import java.time.Duration;
import java.util.concurrent.Executor;

/** Dependencies required to construct a {@link UrlConnectionHttpTransport}. */
@AutoValue
public abstract class UrlConnectionHttpTransportDeps {

  static final Duration DEFAULT_CONNECT_TIMEOUT = Duration.ofSeconds(10);
  static final Duration DEFAULT_READ_TIMEOUT = Duration.ofSeconds(30);

  /** Opens each {@link java.net.HttpURLConnection}. Required. */
  public abstract HttpUrlConnectionEngine engine();

  /**
   * Runs blocking connection calls. Defaults to {@code MoreExecutors.directExecutor()}, which runs
   * requests on the caller's thread with no cancellation support.
   */
  public abstract Executor executor();

  /** Connection establishment timeout (at least 1 ms). Defaults to 10 seconds. */
  public abstract Duration connectTimeout();

  /** Per-read timeout (at least 1 ms). Defaults to 30 seconds. */
  public abstract Duration readTimeout();

  /**
   * Whether {@link #engine()} maintains an HTTP cache. Defaults to false. Set true only when {@link
   * #engine()} has a cache; caching is then enabled only for {@link HttpRequest#cacheable()}
   * requests.
   */
  public abstract boolean cachesResources();

  /** Returns a builder populated with default timeouts, direct execution, and caching disabled. */
  public static Builder builder() {
    return new AutoValue_UrlConnectionHttpTransportDeps.Builder()
        .setExecutor(directExecutor())
        .setConnectTimeout(DEFAULT_CONNECT_TIMEOUT)
        .setReadTimeout(DEFAULT_READ_TIMEOUT)
        .setCachesResources(false);
  }

  /** Builder for {@link UrlConnectionHttpTransportDeps}. */
  @AutoValue.Builder
  public abstract static class Builder {
    public abstract Builder setEngine(HttpUrlConnectionEngine engine);

    public abstract Builder setExecutor(Executor executor);

    public abstract Builder setConnectTimeout(Duration connectTimeout);

    public abstract Builder setReadTimeout(Duration readTimeout);

    public abstract Builder setCachesResources(boolean cachesResources);

    public abstract UrlConnectionHttpTransportDeps build();
  }
}
