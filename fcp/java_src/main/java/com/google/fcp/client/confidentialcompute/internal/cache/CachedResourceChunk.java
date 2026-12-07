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
import androidx.room.ForeignKey;

/**
 * One chunk of a {@link CachedResource}'s data. Deleting the resource row deletes its chunks.
 *
 * <p>Each chunk holds at most {@link RoomResourceCache#CHUNK_SIZE_BYTES}. Android can't read a row
 * that doesn't fit in its 2 MiB {@code CursorWindow}, so a large resource can't be a single row.
 */
@Entity(
    primaryKeys = {"cacheId", "chunkIndex"},
    foreignKeys =
        @ForeignKey(
            entity = CachedResource.class,
            parentColumns = "cacheId",
            childColumns = "cacheId",
            onDelete = ForeignKey.CASCADE))
class CachedResourceChunk {
  /** The {@link CachedResource#cacheId} this chunk belongs to. */
  @NonNull public String cacheId = "";

  /** Position of this chunk in the data, from 0. */
  public int chunkIndex;

  /** The chunk's bytes. */
  @NonNull public byte[] data = new byte[0];
}
