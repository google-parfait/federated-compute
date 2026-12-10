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

import android.net.http.HttpEngine;
import android.os.Build;
import androidx.annotation.Nullable;
import androidx.annotation.RequiresApi;
import com.google.auto.value.AutoValue;
import java.time.Duration;
import java.util.concurrent.Executor;
import java.util.concurrent.ScheduledExecutorService;

/** Dependencies required to construct an {@link HttpEngineHttpTransport}. */
@RequiresApi(Build.VERSION_CODES.UPSIDE_DOWN_CAKE)
@AutoValue
@AutoValue.CopyAnnotations
public abstract class HttpEngineHttpTransportDeps {

  static final Duration DEFAULT_REQUEST_TIMEOUT = Duration.ofSeconds(60);

  /** Platform {@link HttpEngine} backing requests. Required. */
  public abstract HttpEngine engine();

  /** Runs engine callbacks and must not be {@code MoreExecutors.directExecutor()}. Required. */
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
    return new AutoValue_HttpEngineHttpTransportDeps.Builder()
        .setCachesResources(false)
        .setRequestTimeout(DEFAULT_REQUEST_TIMEOUT);
  }

  /** Builder for {@link HttpEngineHttpTransportDeps}. */
  @AutoValue.Builder
  public abstract static class Builder {
    public abstract Builder setEngine(HttpEngine engine);

    public abstract Builder setCallbackExecutor(Executor callbackExecutor);

    public abstract Builder setCachesResources(boolean cachesResources);

    public abstract Builder setTimeoutExecutor(@Nullable ScheduledExecutorService timeoutExecutor);

    public abstract Builder setRequestTimeout(Duration requestTimeout);

    public abstract HttpEngineHttpTransportDeps build();
  }
}
