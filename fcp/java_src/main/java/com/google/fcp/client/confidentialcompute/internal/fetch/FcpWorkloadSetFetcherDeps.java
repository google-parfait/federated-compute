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
package com.google.fcp.client.confidentialcompute.internal.fetch;

import androidx.annotation.Nullable;
import com.google.auto.value.AutoValue;
import com.google.common.base.Ticker;
import com.google.common.collect.ImmutableMap;
import com.google.fcp.client.TimeSource;
import com.google.fcp.client.confidentialcompute.DeviceAttestationProvider;
import com.google.fcp.client.confidentialcompute.http.HttpTransport;
import com.google.fcp.client.confidentialcompute.http.HttpUrlConnectionEngine;
import com.google.fcp.client.confidentialcompute.http.UrlConnectionHttpTransport;
import com.google.fcp.client.confidentialcompute.http.UrlConnectionHttpTransportDeps;
import com.google.fcp.client.confidentialcompute.internal.cache.ResourceCache;
import com.google.fcp.client.confidentialcompute.internal.http.ElapsedRealtimeTicker;
import com.google.fcp.client.confidentialcompute.internal.swor.SworTracker;
import com.google.fcp.client.stabilitymonitor.StabilityMonitor;
import java.time.Duration;
import java.util.Map;
import java.util.concurrent.Executor;
import java.util.concurrent.ScheduledExecutorService;

/** Dependencies required to construct an {@link FcpWorkloadSetFetcher}. */
@AutoValue
public abstract class FcpWorkloadSetFetcherDeps {

  /**
   * Base URL of the FCP server, e.g. {@code https://federatedcompute-pa.googleapis.com}; a trailing
   * slash is ignored.
   */
  public abstract String serverUrl();

  /** API key sent as the {@code x-goog-api-key} header on every request. */
  public abstract String apiKey();

  /**
   * Sends the HTTP requests; defaults to a {@link UrlConnectionHttpTransport} on {@link
   * HttpUrlConnectionEngine#DEFAULT}.
   */
  public abstract HttpTransport httpTransport();

  /**
   * Caches resources that have a {@code client_cache_id}. If null, the default, every fetch
   * downloads every resource.
   */
  @Nullable
  public abstract ResourceCache resourceCache();

  /** Extra headers added to every request. Server-provided forwarding headers override these. */
  public abstract ImmutableMap<String, String> requestHeaders();

  /**
   * Executor that the steps of a fetch run on. No thread is held while a request is in flight or
   * between operation polls.
   */
  public abstract Executor executor();

  /**
   * Schedules delays between long-running operation polls. If null, the default, a shared
   * single-thread daemon timer is created on first use.
   */
  @Nullable
  public abstract ScheduledExecutorService scheduledExecutor();

  /**
   * Delay between long-running operation polls; defaults to 500 ms (matching {@code
   * kDefaultLroPollingInterval} in {@code fcp/client/http/protocol_request_helper.cc}).
   */
  public abstract Duration pollingInterval();

  /**
   * Skips workload sets uploaded to within their SWOR period before task assignment. Required; pass
   * {@link SworTracker#DISABLED} to turn SWOR off.
   */
  public abstract SworTracker sworTracker();


  /**
   * Receives the check-in and assignment diagnostic events. Defaults to {@link
   * StabilityMonitor#DEFAULT_STABILITY_MONITOR}, which ignores them.
   */
  public abstract StabilityMonitor stabilityMonitor();

  /** Clock that diagnostic event durations are measured with. */
  public abstract Ticker ticker();

  /** Wall-clock time source used to timestamp diagnostic events. */
  public abstract TimeSource timeSource();

  /**
   * Supplies the device attestation measurement sent with the task assignment request. Defaults to
   * {@link DeviceAttestationProvider#NONE}.
   */
  public abstract DeviceAttestationProvider deviceAttestationProvider();

  /**
   * Returns a builder with defaults (a {@link UrlConnectionHttpTransport} on {@link
   * HttpUrlConnectionEngine#DEFAULT}, empty {@code requestHeaders}, a 500 ms {@code
   * pollingInterval}, {@link StabilityMonitor#DEFAULT_STABILITY_MONITOR}, and {@link
   * DeviceAttestationProvider#NONE}).
   */
  public static Builder builder() {
    return new AutoValue_FcpWorkloadSetFetcherDeps.Builder()
        .setHttpTransport(
            new UrlConnectionHttpTransport(
                UrlConnectionHttpTransportDeps.builder()
                    .setEngine(HttpUrlConnectionEngine.DEFAULT)
                    .build()))
        .setRequestHeaders(ImmutableMap.of())
        .setPollingInterval(Duration.ofMillis(500))
        .setStabilityMonitor(StabilityMonitor.DEFAULT_STABILITY_MONITOR)
        .setTicker(ElapsedRealtimeTicker.INSTANCE)
        .setTimeSource(TimeSource.REAL_TIME_SOURCE)
        .setDeviceAttestationProvider(DeviceAttestationProvider.NONE);
  }

  /** Builder for {@link FcpWorkloadSetFetcherDeps}. */
  @AutoValue.Builder
  public abstract static class Builder {
    public abstract Builder setServerUrl(String serverUrl);

    public abstract Builder setApiKey(String apiKey);

    public abstract Builder setHttpTransport(HttpTransport httpTransport);

    public abstract Builder setResourceCache(@Nullable ResourceCache resourceCache);

    public abstract Builder setRequestHeaders(Map<String, String> requestHeaders);

    public abstract Builder setExecutor(Executor executor);

    public abstract Builder setScheduledExecutor(
        @Nullable ScheduledExecutorService scheduledExecutor);

    public abstract Builder setPollingInterval(Duration pollingInterval);

    public abstract Builder setSworTracker(SworTracker sworTracker);

    public abstract Builder setStabilityMonitor(StabilityMonitor stabilityMonitor);

    public abstract Builder setTicker(Ticker ticker);

    public abstract Builder setTimeSource(TimeSource timeSource);

    public abstract Builder setDeviceAttestationProvider(
        DeviceAttestationProvider deviceAttestationProvider);

    public abstract FcpWorkloadSetFetcherDeps build();
  }
}
