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
package com.google.fcp.client.confidentialcompute.internal.cache;

import androidx.annotation.Nullable;
import com.google.protobuf.ByteString;
import java.time.Duration;

/**
 * Caches fetched resources across fetches, keyed by {@code Resource.client_cache_id}.
 *
 * <p>Both methods block, so callers run them on the fetch executor. If the cache fails, {@link
 * #get} returns null and {@link #put} does nothing.
 */
public interface ResourceCache {

  /** Returns the data stored under {@code cacheId}, or null if there is none or it has expired. */
  @Nullable
  ByteString get(String cacheId);

  /**
   * Stores {@code data} under {@code cacheId} for {@code maxAge}, replacing any existing entry.
   * Does nothing if {@code maxAge} is not positive or the data is too large for the cache.
   */
  void put(String cacheId, ByteString data, Duration maxAge);
}
