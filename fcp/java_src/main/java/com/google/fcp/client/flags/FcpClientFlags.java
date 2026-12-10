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
package com.google.fcp.client.flags;

import java.time.Duration;

/**
 * Runtime flags read by the default confidential compute stages. Hosts back it with their own flag
 * system and override the methods whose defaults they change. Flags are read once when {@code
 * ConfidentialCompute} is built; a later change to the host's flag values is not seen by an
 * instance that is already built.
 */
public interface FcpClientFlags {

  /** The flags with their default values. */
  FcpClientFlags DEFAULT = new FcpClientFlags() {};

  /** Default for {@link #httpConnectTimeout()}. */
  Duration DEFAULT_HTTP_CONNECT_TIMEOUT = Duration.ofSeconds(10);

  /** Default for {@link #httpReadTimeout()}. */
  Duration DEFAULT_HTTP_READ_TIMEOUT = Duration.ofSeconds(30);

  /** Default for {@link #httpRequestTimeout()}. */
  Duration DEFAULT_HTTP_REQUEST_TIMEOUT = Duration.ofSeconds(60);

  /**
   * Default for {@link #maxResourceCacheSizeBytes()}: 16 MiB. Every check-in fetches the resources
   * of all the device's workload sets, so the cache needs room for all of them. If it is smaller,
   * entries are evicted before the next check-in can use them.
   */
  long DEFAULT_MAX_RESOURCE_CACHE_SIZE_BYTES = 16L * 1024 * 1024;

  /** Federated compute server URL. */
  default String serverUrl() {
    return "https://federatedcompute-pa.googleapis.com";
  }

  /**
   * HTTP connect timeout for the default {@code UrlConnectionHttpTransport}. Custom transports
   * manage their own timeouts.
   */
  default Duration httpConnectTimeout() {
    return DEFAULT_HTTP_CONNECT_TIMEOUT;
  }

  /**
   * HTTP read timeout for the default {@code UrlConnectionHttpTransport}. Custom transports manage
   * their own timeouts.
   */
  default Duration httpReadTimeout() {
    return DEFAULT_HTTP_READ_TIMEOUT;
  }

  /**
   * Per-request HTTP timeout for the default {@code HttpEngineHttpTransport} on API 34+. Custom
   * transports manage their own timeouts.
   */
  default Duration httpRequestTimeout() {
    return DEFAULT_HTTP_REQUEST_TIMEOUT;
  }

  /**
   * Maximum size in bytes of the SQLite resource cache. A resource larger than half of this is
   * never cached. Caching is disabled when this is less than or equal to zero.
   */
  default long maxResourceCacheSizeBytes() {
    return DEFAULT_MAX_RESOURCE_CACHE_SIZE_BYTES;
  }
}
