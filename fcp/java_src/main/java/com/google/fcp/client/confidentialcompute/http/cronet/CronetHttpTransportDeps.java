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

import androidx.annotation.Nullable;
import com.google.auto.value.AutoValue;
import java.time.Duration;
import java.util.concurrent.Executor;
import java.util.concurrent.ScheduledExecutorService;
import org.chromium.net.CronetEngine;

/** Dependencies required to construct a {@link CronetHttpTransport}. */
@AutoValue
public abstract class CronetHttpTransportDeps {

  static final Duration DEFAULT_REQUEST_TIMEOUT = Duration.ofSeconds(60);

  /** Native {@link CronetEngine} backing requests ({@code JavaCronetEngine} is rejected). */
  public abstract CronetEngine engine();

  /** Runs Cronet callbacks and must not be {@code MoreExecutors.directExecutor()}. Required. */
  public abstract Executor callbackExecutor();

  /**
   * Whether {@link #engine()} maintains an HTTP cache. Defaults to false. Set true only when {@link
   * #engine()} has a cache; caching is then enabled only for {@link
   * com.google.fcp.client.confidentialcompute.http.HttpRequest#cacheable()} requests.
   */
  public abstract boolean cachesResources();

  /**
   * Schedules request timeouts and remains owned by the caller. If null (the default), a shared
   * single-thread daemon timer exiting after one minute of idleness is created on first use.
   */
  @Nullable
  public abstract ScheduledExecutorService timeoutExecutor();

  /** Whole-request timeout (at least 1 ms). Defaults to 60 seconds. */
  public abstract Duration requestTimeout();

  /** Returns a builder with caching disabled, a 60-second timeout, and the shared timer thread. */
  public static Builder builder() {
    return new AutoValue_CronetHttpTransportDeps.Builder()
        .setCachesResources(false)
        .setRequestTimeout(DEFAULT_REQUEST_TIMEOUT);
  }

  /** Builder for {@link CronetHttpTransportDeps}. */
  @AutoValue.Builder
  public abstract static class Builder {
    public abstract Builder setEngine(CronetEngine engine);

    public abstract Builder setCallbackExecutor(Executor callbackExecutor);

    public abstract Builder setCachesResources(boolean cachesResources);

    public abstract Builder setTimeoutExecutor(@Nullable ScheduledExecutorService timeoutExecutor);

    public abstract Builder setRequestTimeout(Duration requestTimeout);

    public abstract CronetHttpTransportDeps build();
  }
}
