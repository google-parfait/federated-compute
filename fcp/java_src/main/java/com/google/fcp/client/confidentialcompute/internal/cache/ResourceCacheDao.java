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
import androidx.room.Dao;
import androidx.room.Insert;
import androidx.room.Query;
import androidx.room.Transaction;
import com.google.protobuf.ByteString;
import java.util.List;

/** Reads and writes {@link CachedResource} and {@link CachedResourceChunk} rows. */
@Dao
@SuppressWarnings("GoodTime-ApiWithNumericTimeUnit") // Room binds primitive epoch millis.
abstract class ResourceCacheDao {

  /**
   * Returns the data stored under {@code cacheId}, or null if there is none.
   *
   * <p>Deletes expired entries first. If the chunks don't add up to {@code sizeBytes}, the entry is
   * corrupt: it is deleted and null is returned. A hit sets the last access time to {@code
   * nowMillis}.
   */
  @Transaction
  @Nullable
  ByteString get(String cacheId, long nowMillis) {
    deleteExpired(nowMillis);
    CachedResource resource = getResource(cacheId);
    if (resource == null) {
      return null;
    }
    ByteString.Output data = ByteString.newOutput();
    for (byte[] chunk : getChunks(cacheId)) {
      data.write(chunk, 0, chunk.length);
    }
    if (data.size() != resource.sizeBytes) {
      delete(cacheId);
      return null;
    }
    updateLastAccessTime(cacheId, nowMillis);
    return data.toByteString();
  }

  /**
   * Stores {@code resource} and its {@code chunks}, replacing any entry with the same id.
   *
   * <p>Deletes expired entries first. Then evicts the least recently used entries until the new one
   * fits in {@code maxSizeBytes}.
   */
  @Transaction
  void put(
      CachedResource resource,
      List<CachedResourceChunk> chunks,
      long nowMillis,
      long maxSizeBytes) {
    delete(resource.cacheId);
    deleteExpired(nowMillis);
    long maxRemainingBytes = maxSizeBytes - resource.sizeBytes;
    long totalSizeBytes = totalSizeBytes();
    if (totalSizeBytes > maxRemainingBytes) {
      for (CachedResource leastRecent : getAllByLastAccessTime()) {
        delete(leastRecent.cacheId);
        totalSizeBytes -= leastRecent.sizeBytes;
        if (totalSizeBytes <= maxRemainingBytes) {
          break;
        }
      }
    }
    insertResource(resource);
    insertChunks(chunks);
  }

  @Query("SELECT * FROM CachedResource WHERE cacheId = :cacheId")
  @Nullable
  abstract CachedResource getResource(String cacheId);

  @Query("SELECT data FROM CachedResourceChunk WHERE cacheId = :cacheId ORDER BY chunkIndex")
  abstract List<byte[]> getChunks(String cacheId);

  @Query("SELECT * FROM CachedResource ORDER BY lastAccessTimeMillis")
  abstract List<CachedResource> getAllByLastAccessTime();

  @Query("SELECT COALESCE(SUM(sizeBytes), 0) FROM CachedResource")
  abstract long totalSizeBytes();

  @Query("UPDATE CachedResource SET lastAccessTimeMillis = :nowMillis WHERE cacheId = :cacheId")
  abstract void updateLastAccessTime(String cacheId, long nowMillis);

  @Query("DELETE FROM CachedResource WHERE cacheId = :cacheId")
  abstract void delete(String cacheId);

  @Query("DELETE FROM CachedResource WHERE expiryTimeMillis < :nowMillis")
  abstract void deleteExpired(long nowMillis);

  @Insert
  abstract void insertResource(CachedResource resource);

  @Insert
  abstract void insertChunks(List<CachedResourceChunk> chunks);
}
