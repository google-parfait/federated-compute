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
package com.google.fcp.client.privatelogger.impl;

import android.content.Context;
import android.database.Cursor;
import android.database.sqlite.SQLiteDatabase;
import android.database.sqlite.SQLiteException;
import androidx.annotation.VisibleForTesting;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.fcp.client.stabilitymonitor.StabilityMonitor;
import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Executor;
import java.util.function.Supplier;

/**
 * Utility for performing a one-time migration of contribution records from the legacy shared
 * TaskContributionTracker database ("task-contribution-database") into a logger's local Room
 * database.
 *
 * <p>TODO: b/558175230 - Once this migration has been live in production across active clients for
 * 270 days, this migration code will be removed and replaced with a cleanup migration that deletes
 * the legacy database file.
 */
final class LegacyContributionMigration {

  @VisibleForTesting static final String MIGRATION_KEY_SHARED_TRACKER = "shared_tracker_migrated";
  private static final String LEGACY_DB_NAME = "task-contribution-database";
  private static final int BATCH_SIZE = 1000;
  // Serializes reads in migrate() against row/file deletions in clearForLogSource() across
  // loggers in the same process that share the legacy database.
  private static final Object LEGACY_DB_LOCK = new Object();

  /** Returns whether the legacy shared contribution database (or any sidecar) exists on disk. */
  static boolean hasLegacyDatabase(Context context) {
    // Use caller context (not getApplicationContext()) to match TaskContributionTracker, e.g. for
    // device-protected-storage contexts.
    File oldDbFile = context.getDatabasePath(LEGACY_DB_NAME);
    return PrivateLoggerImpl.hasDatabaseFiles(oldDbFile);
  }

  /**
   * Removes legacy contribution and task rows for {@code logSourceName} from the shared {@value
   * #LEGACY_DB_NAME} database, deleting the database files entirely if no task rows remain. No-ops
   * cheaply if the legacy database does not exist.
   */
  static void clearForLogSource(Context context, String logSourceName) throws IOException {
    // Use caller context (not getApplicationContext()) to match TaskContributionTracker.
    File oldDbFile = context.getDatabasePath(LEGACY_DB_NAME);
    synchronized (LEGACY_DB_LOCK) {
      if (!oldDbFile.exists()) {
        if (PrivateLoggerImpl.hasDatabaseFiles(oldDbFile)) {
          PrivateLoggerImpl.deleteDatabaseFiles(context, LEGACY_DB_NAME, oldDbFile);
        }
        return;
      }
      boolean hasRowsForLogSource;
      boolean anyRemainingTasks;
      try (SQLiteDatabase readOnlyDb =
          SQLiteDatabase.openDatabase(
              oldDbFile.getAbsolutePath(), null, SQLiteDatabase.OPEN_READONLY)) {
        hasRowsForLogSource =
            queryExists(
                readOnlyDb,
                "SELECT EXISTS(SELECT 1 FROM Task WHERE logSource = ?)",
                new String[] {logSourceName});
        anyRemainingTasks =
            hasRowsForLogSource
                || queryExists(readOnlyDb, "SELECT EXISTS(SELECT 1 FROM Task)", null);
      } catch (SQLiteException e) {
        throw new IOException("Failed to inspect legacy contribution database", e);
      }
      if (!hasRowsForLogSource) {
        if (!anyRemainingTasks) {
          PrivateLoggerImpl.deleteDatabaseFiles(context, LEGACY_DB_NAME, oldDbFile);
        }
        return;
      }
      try (SQLiteDatabase oldDb =
          SQLiteDatabase.openDatabase(
              oldDbFile.getAbsolutePath(), null, SQLiteDatabase.OPEN_READWRITE)) {
        oldDb.beginTransaction();
        try {
          oldDb.execSQL(
              "DELETE FROM EntryContribution WHERE taskId IN "
                  + "(SELECT id FROM Task WHERE logSource = ?)",
              new Object[] {logSourceName});
          oldDb.execSQL("DELETE FROM Task WHERE logSource = ?", new Object[] {logSourceName});
          anyRemainingTasks = queryExists(oldDb, "SELECT EXISTS(SELECT 1 FROM Task)", null);
          oldDb.setTransactionSuccessful();
        } finally {
          oldDb.endTransaction();
        }
      } catch (SQLiteException e) {
        throw new IOException("Failed to clear legacy contribution database", e);
      }
      if (!anyRemainingTasks) {
        PrivateLoggerImpl.deleteDatabaseFiles(context, LEGACY_DB_NAME, oldDbFile);
      }
    }
  }

  private static boolean queryExists(SQLiteDatabase db, String sql, String[] args) {
    try (Cursor cursor = db.rawQuery(sql, args)) {
      return cursor.moveToFirst() && cursor.getInt(0) != 0;
    }
  }

  /**
   * Performs the migration asynchronously on the given executor. Avoids opening or creating the
   * local Room database when neither the local database nor legacy rows for this log source exist
   * on disk.
   *
   * @param context The Android context used to locate the legacy database file.
   * @param hasOpenLocalDb Whether the caller already holds an open local Room database instance.
   * @param databaseSupplier Supplies the local {@link PrivateLoggerDatabase} only when needed.
   * @param logSourceName The private log source name for this logger.
   * @param executor The executor to run the migration on.
   * @param stabilityMonitor The stability monitor to report non-fatal errors to.
   * @return A {@link ListenableFuture} that completes when migration finishes or is skipped.
   */
  static ListenableFuture<Void> migrate(
      Context context,
      boolean hasOpenLocalDb,
      Supplier<PrivateLoggerDatabase> databaseSupplier,
      String logSourceName,
      Executor executor,
      StabilityMonitor stabilityMonitor) {
    return Futures.submit(
        () -> {
          try {
            File localDbFile =
                context
                    .getApplicationContext()
                    .getDatabasePath(PrivateLoggerImpl.getDatabaseName(logSourceName));
            boolean hasLocalDb = hasOpenLocalDb || PrivateLoggerImpl.hasDatabaseFiles(localDbFile);
            // If the local DB already exists and migration is recorded, skip filesystem checks
            // without holding the process-wide legacy DB lock across Room initialization.
            if (hasLocalDb
                && databaseSupplier
                    .get()
                    .databaseMetadataDao()
                    .hasKey(MIGRATION_KEY_SHARED_TRACKER)) {
              return null;
            }
            synchronized (LEGACY_DB_LOCK) {
              // Use caller context (not getApplicationContext()) to match TaskContributionTracker,
              // e.g. for device-protected-storage contexts.
              File oldDbFile = context.getDatabasePath(LEGACY_DB_NAME);
              if (!oldDbFile.exists()) {
                // Only record completion when the local DB already exists so unused or disabled
                // loggers do not create an empty SQLite database on disk.
                if (hasLocalDb) {
                  markMigrationCompleted(databaseSupplier.get());
                }
                return null;
              }
              try (SQLiteDatabase oldDb =
                      SQLiteDatabase.openDatabase(
                          oldDbFile.getAbsolutePath(), null, SQLiteDatabase.OPEN_READONLY);
                  Cursor cursor =
                      oldDb.rawQuery(
                          "SELECT ec.valueId, ec.insertionTimeMillis, t.taskName "
                              + "FROM EntryContribution ec "
                              + "INNER JOIN Task t ON ec.taskId = t.id "
                              + "WHERE t.logSource = ?",
                          new String[] {logSourceName})) {
                if (!cursor.moveToFirst()) {
                  if (hasLocalDb) {
                    markMigrationCompleted(databaseSupplier.get());
                  }
                  return null;
                }
                PrivateLoggerDatabase database = databaseSupplier.get();
                database.runInTransaction(() -> {
                  Map<String, Long> taskIdMap = new HashMap<>();
                  List<ContributedEntry> entries = new ArrayList<>();
                  do {
                    long valueId = cursor.getLong(0);
                    long insertionTimeMillis = cursor.getLong(1);
                    String taskName = cursor.getString(2);

                    Long taskId =
                        taskIdMap.computeIfAbsent(taskName, database.taskDao()::getOrCreateTaskId);

                    ContributedEntry entry = new ContributedEntry();
                    entry.taskId = taskId;
                    entry.entryId = valueId;
                    entry.insertionTimeMillis = insertionTimeMillis;
                    entries.add(entry);
                    // Flush in batches to bound peak heap memory usage on memory-constrained
                    // Android devices when migrating large legacy databases, while maintaining
                    // atomicity via the enclosing database transaction.
                    if (entries.size() >= BATCH_SIZE) {
                      database.contributedEntryDao().insertAll(entries);
                      entries.clear();
                    }
                  } while (cursor.moveToNext());
                  if (!entries.isEmpty()) {
                    database.contributedEntryDao().insertAll(entries);
                  }
                  markMigrationCompleted(database);
                });
              }
            }
          } catch (RuntimeException e) {
            stabilityMonitor.reportCrash(e);
          }
          return null;
        },
        executor);
  }

  private static void markMigrationCompleted(PrivateLoggerDatabase database) {
    DatabaseMetadata metadata = new DatabaseMetadata();
    metadata.key = MIGRATION_KEY_SHARED_TRACKER;
    metadata.value = "true";
    database.databaseMetadataDao().putIfAbsent(metadata);
  }

  private LegacyContributionMigration() {}
}
