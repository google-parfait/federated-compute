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

import static java.util.Objects.requireNonNull;
import static java.util.concurrent.TimeUnit.SECONDS;

import android.content.Context;
import android.database.SQLException;
import android.database.sqlite.SQLiteDatabase;
import androidx.annotation.Nullable;
import androidx.annotation.VisibleForTesting;
import androidx.room.Room;
import com.google.common.flogger.GoogleLogger;
import com.google.errorprone.annotations.concurrent.GuardedBy;
import com.google.fcp.client.TimeSource;
import com.google.protobuf.ByteString;
import java.io.File;
import java.io.IOException;
import java.lang.ref.WeakReference;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;

/**
 * A {@link ResourceCache} backed by a SQLite database through Room.
 *
 * <p>An entry expires {@code maxAge} after it is put. A hit does not extend it. Entries with a
 * non-positive {@code maxAge}, or larger than half the max size, are not stored.
 *
 * <p>Every get and put first deletes expired entries. A put then evicts the least recently used
 * entries until the new one fits. A storage error or a corrupt entry counts as a miss.
 *
 * <p>The database is opened on the first get or put, which run on the fetcher's executor. It is
 * not opened in {@code ConfidentialCompute.Builder.build()}, because that can run on the main
 * thread.
 *
 * <p>All entries live in one database in the app's cache directory. An entry and its bookkeeping
 * are written in one transaction, so there are no orphaned files to clean up. The data is split
 * into rows of {@link #CHUNK_SIZE_BYTES} (see {@link CachedResourceChunk}).
 */
public final class RoomResourceCache implements ResourceCache {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  /** File name of the process-wide database under {@link Context#getCacheDir()}. */
  @VisibleForTesting static final String DATABASE_NAME = "fcp_resource_cache.db";

  /** Size of each {@link CachedResourceChunk}, except the last one. */
  static final int CHUNK_SIZE_BYTES = 512 * 1024;

  private static final long AUTO_CLOSE_TIMEOUT_SECONDS = 60;

  private static final Object lock = new Object();

  // Room expects one database instance per process, so all caches share this one. It is only
  // reopened for a different application context, which only happens in Robolectric tests.
  @SuppressWarnings("NonFinalStaticField")
  @GuardedBy("lock")
  @Nullable
  private static ResourceCacheDatabase sharedDatabase;

  @SuppressWarnings("NonFinalStaticField")
  @GuardedBy("lock")
  @Nullable
  private static WeakReference<Context> sharedDatabaseContext;

  private final Supplier<ResourceCacheDatabase> database;
  private final TimeSource timeSource;
  private final long maxSizeBytes;

  /**
   * Returns a cache of at most {@code maxSizeBytes} that uses the shared database in the app's
   * cache directory.
   */
  public static RoomResourceCache forContext(
      Context applicationContext, TimeSource timeSource, long maxSizeBytes) {
    requireNonNull(applicationContext, "applicationContext must not be null");
    return new RoomResourceCache(
        () -> sharedDatabase(applicationContext), timeSource, maxSizeBytes);
  }

  /**
   * Closes the process-wide cache database if open for {@code applicationContext} and deletes
   * {@link #DATABASE_NAME} and its SQLite sidecar files from {@link Context#getCacheDir()}.
   *
   * <p>No-ops without opening Room or scanning the cache directory if the database is neither open
   * nor present on disk. Subsequent {@link #get} or {@link #put} calls reopen a fresh, empty
   * database lazily. Blocks on disk I/O and should run on a background executor.
   */
  public static void clearForContext(Context applicationContext) throws IOException {
    requireNonNull(applicationContext, "applicationContext must not be null");
    synchronized (lock) {
      boolean hasOpenDatabase =
          sharedDatabase != null
              && sharedDatabaseContext != null
              && applicationContext.equals(sharedDatabaseContext.get());
      if (hasOpenDatabase) {
        sharedDatabase.close();
        sharedDatabase = null;
        sharedDatabaseContext = null;
      }
      File cacheDir = applicationContext.getCacheDir();
      if (cacheDir == null) {
        return;
      }
      File dbFile = new File(cacheDir, DATABASE_NAME);
      if (!hasOpenDatabase && !hasDatabaseFiles(dbFile)) {
        return;
      }
      boolean deleted = SQLiteDatabase.deleteDatabase(dbFile);
      for (String suffix : databaseFileSuffixes) {
        File remaining = new File(dbFile.getPath() + suffix);
        if (remaining.exists()) {
          throw new IOException(
              "Failed to delete resource cache file "
                  + remaining.getName()
                  + " (deleteDatabase returned "
                  + deleted
                  + ")");
        }
      }
    }
  }

  private static final String[] databaseFileSuffixes = {"", "-journal", "-shm", "-wal"};

  private static boolean hasDatabaseFiles(File dbFile) {
    for (String suffix : databaseFileSuffixes) {
      if (new File(dbFile.getPath() + suffix).exists()) {
        return true;
      }
    }
    return false;
  }

  @VisibleForTesting
  RoomResourceCache(ResourceCacheDatabase database, TimeSource timeSource, long maxSizeBytes) {
    this(() -> database, timeSource, maxSizeBytes);
  }

  private RoomResourceCache(
      Supplier<ResourceCacheDatabase> database, TimeSource timeSource, long maxSizeBytes) {
    this.database = database;
    this.timeSource = requireNonNull(timeSource, "timeSource must not be null");
    if (maxSizeBytes <= 0) {
      throw new IllegalArgumentException("maxSizeBytes (" + maxSizeBytes + ") must be positive");
    }
    this.maxSizeBytes = maxSizeBytes;
  }

  private static ResourceCacheDatabase sharedDatabase(Context applicationContext) {
    synchronized (lock) {
      if (sharedDatabase == null
          || sharedDatabaseContext == null
          || !applicationContext.equals(sharedDatabaseContext.get())) {
        File cacheDir = applicationContext.getCacheDir();
        if (cacheDir == null) {
          throw new IllegalStateException("Context has no cache directory");
        }
        if (sharedDatabase != null) {
          sharedDatabase.close();
        }
        sharedDatabase =
            Room.databaseBuilder(
                    applicationContext,
                    ResourceCacheDatabase.class,
                    new File(cacheDir, DATABASE_NAME).getAbsolutePath())
                // The cache is disposable. Recreate it on a schema change or downgrade instead of
                // failing fetches.
                .fallbackToDestructiveMigration(/* dropAllTables= */ true)
                .setAutoCloseTimeout(AUTO_CLOSE_TIMEOUT_SECONDS, SECONDS)
                // In production the cache runs on the fetcher's executor. Tests run it on the main
                // thread.
                .allowMainThreadQueries()
                .build();
        sharedDatabaseContext = new WeakReference<>(applicationContext);
      }
      return sharedDatabase;
    }
  }

  @Override
  @Nullable
  public ByteString get(String cacheId) {
    long nowMillis = timeSource.now().toEpochMilli();
    try {
      return database.get().resourceCacheDao().get(cacheId, nowMillis);
    } catch (RuntimeException e) {
      if (!isCacheStorageError(e)) {
        throw e;
      }
      logger.atWarning().withCause(e).log("Failed to read cached resource");
      return null;
    }
  }

  @Override
  public void put(String cacheId, ByteString data, Duration maxAge) {
    int dataSize = data.size();
    if (maxAge.isNegative() || maxAge.isZero() || dataSize > maxSizeBytes / 2) {
      return;
    }
    long nowMillis = timeSource.now().toEpochMilli();
    long expiryTimeMillis;
    try {
      expiryTimeMillis = Math.addExact(nowMillis, maxAge.toMillis());
    } catch (ArithmeticException e) {
      expiryTimeMillis = Long.MAX_VALUE;
    }
    CachedResource resource = new CachedResource();
    resource.cacheId = cacheId;
    resource.sizeBytes = dataSize;
    resource.expiryTimeMillis = expiryTimeMillis;
    resource.lastAccessTimeMillis = nowMillis;
    List<CachedResourceChunk> chunks = new ArrayList<>();
    int offset = 0;
    while (offset < dataSize) {
      int end = offset + Math.min(CHUNK_SIZE_BYTES, dataSize - offset);
      CachedResourceChunk chunk = new CachedResourceChunk();
      chunk.cacheId = cacheId;
      chunk.chunkIndex = chunks.size();
      chunk.data = data.substring(offset, end).toByteArray();
      chunks.add(chunk);
      offset = end;
    }
    try {
      database.get().resourceCacheDao().put(resource, chunks, nowMillis, maxSizeBytes);
    } catch (RuntimeException e) {
      if (!isCacheStorageError(e)) {
        throw e;
      }
      logger.atWarning().withCause(e).log("Failed to cache resource");
    }
  }

  private static boolean isCacheStorageError(RuntimeException e) {
    // CursorWindowAllocationException is public API only from Android 13 (API 33), but older
    // versions throw it too.
    return e instanceof SQLException
        || e instanceof IllegalStateException
        || e.getClass().getName().equals("android.database.CursorWindowAllocationException");
  }
}
