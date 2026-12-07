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

import androidx.room.Database;
import androidx.room.RoomDatabase;

/** The Room database behind {@link RoomResourceCache}. */
@Database(
    entities = {CachedResource.class, CachedResourceChunk.class},
    version = 1,
    exportSchema = true)
abstract class ResourceCacheDatabase extends RoomDatabase {

  /** Returns the DAO for the cached resources and their chunks. */
  abstract ResourceCacheDao resourceCacheDao();
}
