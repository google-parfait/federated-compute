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

import static com.google.common.truth.Truth.assertThat;
import static java.util.concurrent.TimeUnit.SECONDS;
import static org.junit.Assert.assertThrows;

import android.content.Context;
import android.content.ContextWrapper;
import android.database.Cursor;
import androidx.room.Room;
import androidx.test.core.app.ApplicationProvider;
import com.google.fcp.client.FakeTimeSource;
import com.google.protobuf.ByteString;
import java.io.File;
import java.io.FileFilter;
import java.io.FilenameFilter;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.After;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.robolectric.RobolectricTestRunner;

@RunWith(RobolectricTestRunner.class)
public final class RoomResourceCacheTest {

  private static final Duration MAX_AGE = Duration.ofDays(14);
  private static final long MAX_SIZE_BYTES = 1000;
  private static final long LARGE_MAX_SIZE_BYTES = 16L * 1024 * 1024;

  @Rule public final TemporaryFolder temporaryFolder = new TemporaryFolder();

  private final FakeTimeSource timeSource = new FakeTimeSource();
  private ResourceCacheDatabase database;
  private RoomResourceCache cache;

  @Before
  public void setUp() {
    database =
        Room.inMemoryDatabaseBuilder(
                ApplicationProvider.getApplicationContext(), ResourceCacheDatabase.class)
            .allowMainThreadQueries()
            .build();
    cache = new RoomResourceCache(database, timeSource, MAX_SIZE_BYTES);
  }

  @After
  public void tearDown() {
    database.close();
  }

  @Test
  public void get_unknownId_returnsNull() {
    assertThat(cache.get("unknown")).isNull();
  }

  @Test
  public void put_thenGet_returnsData() {
    cache.put("a", bytes(10, 'a'), MAX_AGE);

    assertThat(cache.get("a")).isEqualTo(bytes(10, 'a'));
  }

  @Test
  public void put_emptyData_roundTrips() {
    cache.put("a", ByteString.EMPTY, MAX_AGE);

    assertThat(cache.get("a")).isEmpty();
  }

  @Test
  public void put_sameId_replacesData() {
    cache.put("a", bytes(10, 'a'), MAX_AGE);
    cache.put("a", bytes(20, 'b'), MAX_AGE);

    assertThat(cache.get("a")).isEqualTo(bytes(20, 'b'));
    assertThat(count("CachedResource")).isEqualTo(1);
    assertThat(count("CachedResourceChunk")).isEqualTo(1);
  }

  @Test
  public void get_untilMaxAge_returnsData() {
    cache.put("a", bytes(10, 'a'), MAX_AGE);
    timeSource.advance(MAX_AGE);

    assertThat(cache.get("a")).isEqualTo(bytes(10, 'a'));
  }

  @Test
  public void get_afterMaxAge_returnsNullAndDeletesEntry() {
    cache.put("a", bytes(10, 'a'), MAX_AGE);
    timeSource.advance(MAX_AGE.plusMillis(1));

    assertThat(cache.get("a")).isNull();
    assertThat(count("CachedResource")).isEqualTo(0);
    assertThat(count("CachedResourceChunk")).isEqualTo(0);
  }

  @Test
  public void get_hit_doesNotExtendExpiry() {
    cache.put("a", bytes(10, 'a'), MAX_AGE);
    timeSource.advance(MAX_AGE);
    assertThat(cache.get("a")).isNotNull();
    timeSource.advance(Duration.ofMillis(1));

    assertThat(cache.get("a")).isNull();
  }

  @Test
  public void put_nonPositiveMaxAge_isNotStored() {
    cache.put("zero", bytes(10, 'a'), Duration.ZERO);
    cache.put("negative", bytes(10, 'a'), Duration.ofSeconds(-1));

    assertThat(cache.get("zero")).isNull();
    assertThat(cache.get("negative")).isNull();
  }

  @Test
  public void put_hugeMaxAge_saturatesExpiryWithoutThrowing() {
    timeSource.advance(Duration.ofSeconds(10));
    cache.put("overflow_millis", bytes(10, 'a'), Duration.ofSeconds(Long.MAX_VALUE));
    cache.put("overflow_sum", bytes(10, 'b'), Duration.ofMillis(Long.MAX_VALUE));

    assertThat(cache.get("overflow_millis")).isEqualTo(bytes(10, 'a'));
    assertThat(cache.get("overflow_sum")).isEqualTo(bytes(10, 'b'));
  }

  @Test
  public void put_dataOfHalfMaxSize_isStored() {
    cache.put("a", bytes((int) (MAX_SIZE_BYTES / 2), 'a'), MAX_AGE);

    assertThat(cache.get("a")).isNotNull();
  }

  @Test
  public void put_dataLargerThanHalfMaxSize_isNotStored() {
    cache.put("a", bytes((int) (MAX_SIZE_BYTES / 2 + 1), 'a'), MAX_AGE);

    assertThat(cache.get("a")).isNull();
  }

  @Test
  public void put_overMaxSize_evictsLeastRecentlyUsedEntry() {
    cache.put("a", bytes(400, 'a'), MAX_AGE);
    timeSource.advance(Duration.ofSeconds(1));
    cache.put("b", bytes(400, 'b'), MAX_AGE);
    timeSource.advance(Duration.ofSeconds(1));
    // The hit makes "b" the least recently used entry.
    assertThat(cache.get("a")).isNotNull();
    timeSource.advance(Duration.ofSeconds(1));

    cache.put("c", bytes(400, 'c'), MAX_AGE);

    assertThat(cache.get("a")).isEqualTo(bytes(400, 'a'));
    assertThat(cache.get("b")).isNull();
    assertThat(cache.get("c")).isEqualTo(bytes(400, 'c'));
    assertThat(count("CachedResourceChunk")).isEqualTo(2);
  }

  @Test
  public void put_overMaxSize_countsPutAsUse() {
    cache.put("a", bytes(400, 'a'), MAX_AGE);
    timeSource.advance(Duration.ofSeconds(1));
    assertThat(cache.get("a")).isNotNull();
    timeSource.advance(Duration.ofSeconds(1));
    // "b" was put after the hit on "a", so "a" is the least recently used entry.
    cache.put("b", bytes(400, 'b'), MAX_AGE);
    timeSource.advance(Duration.ofSeconds(1));

    cache.put("c", bytes(400, 'c'), MAX_AGE);

    assertThat(cache.get("a")).isNull();
    assertThat(cache.get("b")).isEqualTo(bytes(400, 'b'));
    assertThat(cache.get("c")).isEqualTo(bytes(400, 'c'));
  }

  @Test
  public void put_overMaxSize_deletesExpiredEntriesBeforeLiveOnes() {
    cache.put("expiring", bytes(400, 'a'), Duration.ofMinutes(1));
    timeSource.advance(Duration.ofSeconds(1));
    cache.put("live", bytes(400, 'b'), MAX_AGE);
    timeSource.advance(Duration.ofSeconds(1));
    // "expiring" was used last, but it has expired by the time "c" is put.
    assertThat(cache.get("expiring")).isNotNull();
    timeSource.advance(Duration.ofMinutes(2));

    cache.put("c", bytes(400, 'c'), MAX_AGE);

    assertThat(cache.get("live")).isEqualTo(bytes(400, 'b'));
    assertThat(cache.get("c")).isEqualTo(bytes(400, 'c'));
    assertThat(count("CachedResource")).isEqualTo(2);
  }

  @Test
  public void put_dataLargerThanOneChunk_roundTrips() {
    RoomResourceCache largeCache =
        new RoomResourceCache(database, timeSource, LARGE_MAX_SIZE_BYTES);
    byte[] raw = new byte[5 * RoomResourceCache.CHUNK_SIZE_BYTES + 7];
    new Random(1).nextBytes(raw);
    ByteString data = ByteString.copyFrom(raw);

    largeCache.put("large", data, MAX_AGE);

    assertThat(largeCache.get("large")).isEqualTo(data);
    assertThat(count("CachedResourceChunk")).isEqualTo(6);

    byte[] exactMultiple = new byte[2 * RoomResourceCache.CHUNK_SIZE_BYTES];
    new Random(2).nextBytes(exactMultiple);
    ByteString exactData = ByteString.copyFrom(exactMultiple);
    largeCache.put("exact", exactData, MAX_AGE);

    assertThat(largeCache.get("exact")).isEqualTo(exactData);
    assertThat(count("CachedResourceChunk")).isEqualTo(8);
  }

  @Test
  public void get_deletesExpiredEntriesOfOtherIds() {
    cache.put("expired", bytes(10, 'a'), Duration.ofHours(1));
    cache.put("live", bytes(10, 'b'), MAX_AGE);
    timeSource.advance(Duration.ofHours(1).plusMillis(1));

    assertThat(cache.get("live")).isEqualTo(bytes(10, 'b'));
    assertThat(count("CachedResource")).isEqualTo(1);
    assertThat(count("CachedResourceChunk")).isEqualTo(1);
  }
  @Test
  public void get_missingChunk_deletesEntryAndReturnsNull() {
    cache.put("a", bytes(10, 'a'), MAX_AGE);
    database
        .getOpenHelper()
        .getWritableDatabase()
        .execSQL("DELETE FROM CachedResourceChunk WHERE cacheId = 'a'");

    assertThat(cache.get("a")).isNull();
    assertThat(count("CachedResource")).isEqualTo(0);
  }

  @Test
  public void get_sizeNotMatchingChunks_deletesEntryAndReturnsNull() {
    cache.put("a", bytes(10, 'a'), MAX_AGE);
    database
        .getOpenHelper()
        .getWritableDatabase()
        .execSQL("UPDATE CachedResource SET sizeBytes = -1 WHERE cacheId = 'a'");

    assertThat(cache.get("a")).isNull();
    assertThat(count("CachedResource")).isEqualTo(0);
    assertThat(count("CachedResourceChunk")).isEqualTo(0);
  }
  @Test
  public void storageFailure_getReturnsNullAndPutDoesNotThrow() {
    cache.put("a", bytes(10, 'a'), MAX_AGE);
    database.getOpenHelper().getWritableDatabase().execSQL("DROP TABLE CachedResourceChunk");
    database.getOpenHelper().getWritableDatabase().execSQL("DROP TABLE CachedResource");

    cache.put("b", bytes(10, 'b'), MAX_AGE);

    assertThat(cache.get("a")).isNull();
    assertThat(cache.get("b")).isNull();
  }

  @Test
  public void constructorAndForContext_invalidArgs_throw() {
    Context context = ApplicationProvider.getApplicationContext();
    assertThrows(
        NullPointerException.class,
        () -> RoomResourceCache.forContext(null, timeSource, MAX_SIZE_BYTES));
    assertThrows(
        NullPointerException.class,
        () -> RoomResourceCache.forContext(context, null, MAX_SIZE_BYTES));
    assertThrows(
        IllegalArgumentException.class, () -> RoomResourceCache.forContext(context, timeSource, 0));
    assertThrows(
        IllegalArgumentException.class,
        () -> RoomResourceCache.forContext(context, timeSource, -1));
    assertThrows(
        IllegalArgumentException.class, () -> new RoomResourceCache(database, timeSource, 0));
  }

  @Test
  public void put_exactFit_evictsNothing() {
    cache.put("a", bytes(500, 'a'), MAX_AGE);
    timeSource.advance(Duration.ofSeconds(1));
    cache.put("b", bytes(500, 'b'), MAX_AGE);

    assertThat(cache.get("a")).isEqualTo(bytes(500, 'a'));
    assertThat(cache.get("b")).isEqualTo(bytes(500, 'b'));
  }

  @Test
  public void put_sameIdAtCapacity_doesNotEvictOtherEntries() {
    cache.put("a", bytes(500, 'a'), MAX_AGE);
    timeSource.advance(Duration.ofSeconds(1));
    cache.put("b", bytes(500, 'b'), MAX_AGE);

    cache.put("a", bytes(500, 'x'), MAX_AGE);

    assertThat(cache.get("a")).isEqualTo(bytes(500, 'x'));
    assertThat(cache.get("b")).isEqualTo(bytes(500, 'b'));
  }

  @Test
  public void put_overMaxSize_stopsEvictingOnceNewEntryFits() {
    cache.put("e1", bytes(400, '1'), MAX_AGE);
    timeSource.advance(Duration.ofSeconds(1));
    cache.put("e2", bytes(300, '2'), MAX_AGE);
    timeSource.advance(Duration.ofSeconds(1));
    cache.put("e3", bytes(300, '3'), MAX_AGE);
    timeSource.advance(Duration.ofSeconds(1));

    cache.put("e4", bytes(400, '4'), MAX_AGE);

    assertThat(cache.get("e1")).isNull();
    assertThat(cache.get("e2")).isEqualTo(bytes(300, '2'));
    assertThat(cache.get("e3")).isEqualTo(bytes(300, '3'));
    assertThat(cache.get("e4")).isEqualTo(bytes(400, '4'));
  }

  @Test
  public void put_overMaxSize_evictsSeveralEntriesIfNeeded() {
    cache.put("m1", bytes(300, '1'), MAX_AGE);
    timeSource.advance(Duration.ofSeconds(1));
    cache.put("m2", bytes(300, '2'), MAX_AGE);
    timeSource.advance(Duration.ofSeconds(1));
    cache.put("m3", bytes(300, '3'), MAX_AGE);
    timeSource.advance(Duration.ofSeconds(1));

    cache.put("m4", bytes(500, '4'), MAX_AGE);

    assertThat(cache.get("m1")).isNull();
    assertThat(cache.get("m2")).isNull();
    assertThat(cache.get("m3")).isEqualTo(bytes(300, '3'));
    assertThat(cache.get("m4")).isEqualTo(bytes(500, '4'));
  }
  @Test
  public void closedDatabase_illegalStateExceptionFailsOpen() {
    cache.put("a", bytes(10, 'a'), MAX_AGE);
    database.close();

    cache.put("b", bytes(10, 'b'), MAX_AGE);
    assertThat(cache.get("a")).isNull();
  }

  @Test
  public void forContext_storesInCacheDirAndSwitchesOnDistinctCacheDir() throws Exception {
    File dir1 = temporaryFolder.newFolder("cache1");
    File dir2 = temporaryFolder.newFolder("cache2");
    Context ctx1 = contextWithCacheDir(dir1);
    Context ctx2 = contextWithCacheDir(dir2);

    RoomResourceCache c1a = RoomResourceCache.forContext(ctx1, timeSource, MAX_SIZE_BYTES);
    RoomResourceCache c1b = RoomResourceCache.forContext(ctx1, timeSource, MAX_SIZE_BYTES);
    c1a.put("k", bytes(10, 'a'), MAX_AGE);

    assertThat(c1b.get("k")).isEqualTo(bytes(10, 'a'));
    assertThat(new File(dir1, RoomResourceCache.DATABASE_NAME).exists()).isTrue();

    RoomResourceCache c2 = RoomResourceCache.forContext(ctx2, timeSource, MAX_SIZE_BYTES);
    assertThat(c2.get("k")).isNull();
  }

  @Test
  public void forContext_doesNotResolveCacheDirUntilFirstUse() throws Exception {
    File dir = temporaryFolder.newFolder("lazy");
    AtomicInteger cacheDirCalls = new AtomicInteger();
    Context context =
        new ContextWrapper(ApplicationProvider.getApplicationContext()) {
          @Override
          public File getCacheDir() {
            cacheDirCalls.incrementAndGet();
            return dir;
          }
        };

    RoomResourceCache lazyCache = RoomResourceCache.forContext(context, timeSource, MAX_SIZE_BYTES);
    assertThat(cacheDirCalls.get()).isEqualTo(0);

    assertThat(lazyCache.get("k")).isNull();
    assertThat(cacheDirCalls.get()).isGreaterThan(0);
  }

  @Test
  public void clearForContext_deletesOpenedDatabaseAndSidecars_andAllowsSubsequentWrites()
      throws Exception {
    File cacheDir = temporaryFolder.newFolder("clear_open");
    Context ctx = contextWithCacheDir(cacheDir);
    RoomResourceCache contextCache = RoomResourceCache.forContext(ctx, timeSource, MAX_SIZE_BYTES);
    contextCache.put("k", bytes(10, 'a'), MAX_AGE);
    File dbFile = new File(cacheDir, RoomResourceCache.DATABASE_NAME);
    assertThat(dbFile.exists()).isTrue();

    RoomResourceCache.clearForContext(ctx);

    assertThat(dbFile.exists()).isFalse();
    assertThat(new File(dbFile.getPath() + "-wal").exists()).isFalse();
    assertThat(new File(dbFile.getPath() + "-shm").exists()).isFalse();
    assertThat(new File(dbFile.getPath() + "-journal").exists()).isFalse();
    assertThat(contextCache.get("k")).isNull();

    contextCache.put("k2", bytes(10, 'b'), MAX_AGE);
    assertThat(contextCache.get("k2")).isEqualTo(bytes(10, 'b'));
  }

  @Test
  public void clearForContext_unopenedPreexistingDatabase_deletesWithoutOpening() throws Exception {
    File cacheDir = temporaryFolder.newFolder("clear_preexisting");
    Context ctx = contextWithCacheDir(cacheDir);
    File dbFile = new File(cacheDir, RoomResourceCache.DATABASE_NAME);
    File walFile = new File(dbFile.getPath() + "-wal");
    File shmFile = new File(dbFile.getPath() + "-shm");
    File journalFile = new File(dbFile.getPath() + "-journal");
    assertThat(dbFile.createNewFile()).isTrue();
    assertThat(walFile.createNewFile()).isTrue();
    assertThat(shmFile.createNewFile()).isTrue();
    assertThat(journalFile.createNewFile()).isTrue();

    RoomResourceCache.clearForContext(ctx);

    assertThat(dbFile.exists()).isFalse();
    assertThat(walFile.exists()).isFalse();
    assertThat(shmFile.exists()).isFalse();
    assertThat(journalFile.exists()).isFalse();
  }

  @Test
  public void clearForContext_missingDatabase_succeedsWithoutScanningCacheDirOrCreatingFile()
      throws Exception {
    File rawDir = temporaryFolder.newFolder("clear_empty");
    File noScanDir =
        new File(rawDir.getAbsolutePath()) {
          @Override
          public File[] listFiles() {
            throw new AssertionError("Should not scan cache directory when no cache files exist");
          }

          @Override
          public File[] listFiles(FileFilter filter) {
            throw new AssertionError("Should not scan cache directory when no cache files exist");
          }

          @Override
          public File[] listFiles(FilenameFilter filter) {
            throw new AssertionError("Should not scan cache directory when no cache files exist");
          }
        };
    Context ctx = contextWithCacheDir(noScanDir);

    RoomResourceCache.clearForContext(ctx);
    RoomResourceCache.clearForContext(ctx);

    assertThat(new File(rawDir, RoomResourceCache.DATABASE_NAME).exists()).isFalse();
  }

  @Test
  public void clearForContext_repeatedAfterClear_isNoOp() throws Exception {
    File cacheDir = temporaryFolder.newFolder("clear_repeated");
    Context ctx = contextWithCacheDir(cacheDir);
    RoomResourceCache contextCache = RoomResourceCache.forContext(ctx, timeSource, MAX_SIZE_BYTES);
    contextCache.put("k", bytes(10, 'a'), MAX_AGE);
    File dbFile = new File(cacheDir, RoomResourceCache.DATABASE_NAME);
    assertThat(dbFile.exists()).isTrue();

    RoomResourceCache.clearForContext(ctx);
    assertThat(dbFile.exists()).isFalse();

    RoomResourceCache.clearForContext(ctx);
    assertThat(dbFile.exists()).isFalse();
  }

  @Test
  public void clearForContext_nullContext_throws() {
    assertThrows(NullPointerException.class, () -> RoomResourceCache.clearForContext(null));
  }

  @Test
  public void clearForContext_nullCacheDir_isNoOp() throws Exception {
    Context ctx = contextWithCacheDir(null);

    RoomResourceCache.clearForContext(ctx);
  }

  @Test
  public void concurrentPuts_allEntriesReadBack() throws Exception {
    // 4 workers x 5 keys x 100 bytes fits without eviction.
    RoomResourceCache largeCache = new RoomResourceCache(database, timeSource, 4096);
    ExecutorService pool = Executors.newFixedThreadPool(4);
    try {
      List<Future<?>> futures = new ArrayList<>();
      for (int t = 0; t < 4; t++) {
        int workerId = t;
        futures.add(
            pool.submit(
                () -> {
                  for (int i = 0; i < 20; i++) {
                    String key = "k-" + workerId + "-" + (i % 5);
                    largeCache.put(key, bytes(100, (char) ('a' + workerId)), MAX_AGE);
                    var unused = largeCache.get(key);
                  }
                }));
      }
      for (Future<?> f : futures) {
        f.get(10, SECONDS);
      }
    } finally {
      pool.shutdownNow();
    }

    for (int t = 0; t < 4; t++) {
      for (int k = 0; k < 5; k++) {
        assertThat(largeCache.get("k-" + t + "-" + k)).isEqualTo(bytes(100, (char) ('a' + t)));
      }
    }
  }

  private static Context contextWithCacheDir(File cacheDir) {
    Context base = ApplicationProvider.getApplicationContext();
    return new ContextWrapper(base) {
      @Override
      public Context getApplicationContext() {
        return this;
      }

      @Override
      public File getCacheDir() {
        return cacheDir;
      }
    };
  }

  private static ByteString bytes(int size, char value) {
    byte[] data = new byte[size];
    Arrays.fill(data, (byte) value);
    return ByteString.copyFrom(data);
  }

  private int count(String table) {
    try (Cursor cursor = database.query("SELECT COUNT(*) FROM " + table, null)) {
      cursor.moveToFirst();
      return cursor.getInt(0);
    }
  }
}
