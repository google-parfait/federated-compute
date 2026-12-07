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

import androidx.annotation.NonNull;
import androidx.room.Entity;
import androidx.room.PrimaryKey;

/** A cached resource. Its data is held in {@link CachedResourceChunk} rows. */
@Entity
class CachedResource {
  /** The resource's {@code client_cache_id}. */
  @PrimaryKey @NonNull public String cacheId = "";

  /** Total size of the data in bytes. */
  public long sizeBytes;

  // Room stores primitive columns, so times are epoch millis.
  /** Time after which the entry is expired, in epoch millis. */
  @SuppressWarnings("GoodTime-ApiWithNumericTimeUnit")
  public long expiryTimeMillis;

  /** Time of the last put or hit, in epoch millis. The oldest entry is evicted first. */
  @SuppressWarnings("GoodTime-ApiWithNumericTimeUnit")
  public long lastAccessTimeMillis;
}
