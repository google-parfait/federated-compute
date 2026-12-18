// Copyright 2025 Google LLC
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

import static com.google.common.util.concurrent.Futures.immediateVoidFuture;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static com.google.common.util.concurrent.MoreExecutors.newSequentialExecutor;
import static java.nio.charset.StandardCharsets.UTF_8;
import static java.util.Objects.requireNonNull;
import static java.util.concurrent.TimeUnit.SECONDS;

import android.content.Context;
import android.database.sqlite.SQLiteConstraintException;
import android.database.sqlite.SQLiteException;
import android.util.Log;
import androidx.annotation.GuardedBy;
import androidx.annotation.Nullable;
import androidx.annotation.VisibleForTesting;
import androidx.room.Room;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.Lists;
import com.google.common.hash.Hashing;
import com.google.common.util.concurrent.AsyncCallable;
import com.google.common.util.concurrent.FluentFuture;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.SettableFuture;
import com.google.fcp.client.TimeSource;
import com.google.fcp.client.privatelogger.LogEntry;
import com.google.fcp.client.privatelogger.PrivateLogger;
import com.google.fcp.client.privatelogger.PrivateLoggerConfig;
import com.google.fcp.client.stabilitymonitor.StabilityMonitor;
import com.google.intelligence.fcp.client.SelectorContext;
import com.google.protobuf.ByteString;
import com.google.protobuf.MessageLite;
import java.io.File;
import java.io.IOException;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executor;

/**
 * Main implementation of the {@link PrivateLogger} interface.
 *
 * <h3>Overview:</h3>
 *
 * <p>This class provides a concrete implementation of {@link PrivateLogger}, handling the storage,
 * retrieval, and management of on-device data for uploads. It uses a single Room database ({@link
 * PrivateLoggerDatabase}) containing four tables:
 *
 * <ul>
 *   <li><b>{@link DbLogEntry}:</b> Stores the raw data logged via {@link #log}.
 *   <li><b>{@link Task}:</b> Maps unique task names to integer IDs.
 *   <li><b>{@link ContributedEntry}:</b> Keeps track of which {@link DbLogEntry} IDs have been
 *       contributed to which task, preventing duplicate uploads.
 *   <li><b>{@link DatabaseMetadata}:</b> Key-value store for database-level flags and migration
 *       state.
 * </ul>
 *
 * <p><b>Important:</b> This implementation requires a concrete {@link PrivateLoggerConnector} to be
 * provided to connect to the platform's federated compute protocol implementation and execute the
 * upload. Without a functional connector, the {@link #upload} method will not be able to send data
 * to the server.
 *
 * <h3>Data Retention and Cleanup:</h3>
 *
 * <p>Data logged to this store is not kept indefinitely. The retention period is defined in the
 * {@link PrivateLoggerConfig} provided during construction. Entries older than the retention period
 * are deleted from the database when the {@link PrivateLoggerImpl} is instantiated, on a
 * best-effort basis after each {@link #upload} call, and periodically during logging (every {@value
 * #LOGS_PER_CLEANUP} logs since initialization).
 *
 * <p>Because private loggers are often long-lived singletons, performing cleanup post-upload and
 * periodically during logging ensures that databases are pruned regularly without relying on
 * frequent logger re-instantiation. The periodic log counter is held in memory and resets each time
 * the logger is instantiated or when cleanup is triggered.
 *
 * <h3>Thread Safety:</h3>
 *
 * <p>This class is thread-safe. All public methods ({@link #log}, {@link #upload}, and {@link
 * #clearStoredData}) can be safely called from any thread.
 *
 * <p>All database operations are performed asynchronously on the {@link Executor} provided during
 * construction. To guarantee that database operations are executed in the order they are received,
 * the provided executor is wrapped in a sequential executor.
 *
 * <h3>Workflow:</h3>
 *
 * <ol>
 *   <li>{@link #log(MessageLite)}: Serializes the proto and stores it in {@link
 *       PrivateLoggerDatabase} with the current timestamp.
 *   <li>{@link #upload()}:
 *       <ol>
 *         <li>Invokes {@link PrivateLoggerConnector#upload}, providing a method reference to {@code
 *             getData(SelectorContext)} on an {@link UploadSession}. The connector interacts with
 *             the implementation of the federated compute protocol.
 *         <li>The platform uses the {@code getData} method to fetch a list of log entries for a
 *             specific task.
 *         <li>The {@code getData} method queries for uncontributed entries (checking that no
 *             matching record exists in {@link ContributedEntry}), records pending contributions in
 *             {@link ContributedEntry}, and returns the results.
 *         <li>When the {@code ListenableFuture<List<UploadOutcome>>} returned by the connector
 *             completes, this class handles the result. If any uploads were not contributed, their
 *             contributions are rolled back via {@link ContributedEntryDao#deleteContributions}.
 *         <li>The returned {@link ListenableFuture} from this class's {@code upload} method is
 *             completed when the entire process (including any rollbacks) is finished.
 *       </ol>
 * </ol>
 */
public class PrivateLoggerImpl implements PrivateLogger {

  private static final String TAG = "PrivateLoggerImpl";
  private static final int CLOSE_AFTER_UNUSED_SECONDS = 60;
  private static final ImmutableList<String> DATABASE_FILE_SUFFIXES =
      ImmutableList.of("", "-journal", "-shm", "-wal");
  @VisibleForTesting static final int LOGS_PER_CLEANUP = 1000;

  private final PrivateLoggerConfig config;
  private final PrivateLoggerConnector connector;
  private final Executor executor;
  private final TimeSource timeSource;
  private final Context context;
  // Accessed only on the sequential executor; lazily created on first real database use.
  @Nullable private PrivateLoggerDatabase database;
  private final StabilityMonitor stabilityMonitor;
  private int logCount = 0;

  private final Object lock = new Object();

  @GuardedBy("lock")
  private ListenableFuture<Void> uploadFuture;

  @GuardedBy("lock")
  private ListenableFuture<Void> operationTail = immediateVoidFuture();

  /**
   * Creates a new PrivateLoggerImpl instance.
   *
   * @param deps The {@link PrivateLoggerImplDeps} with the dependencies for this logger instance.
   */
  public static PrivateLoggerImpl create(PrivateLoggerImplDeps deps) {
    // Validate synchronously so callers get fail-fast feedback despite lazy Room initialization.
    requireNonNull(
        deps.context().getApplicationContext(), "Application context must not be null");
    Executor sequentialExecutor = newSequentialExecutor(deps.dbExecutor());
    PrivateLoggerImpl logger =
        new PrivateLoggerImpl(
            deps.context(),
            deps.config(),
            deps.connector(),
            sequentialExecutor,
            deps.timeSource(),
            deps.stabilityMonitor());
    // Fire and forget the cleanup and one-time legacy migration.
    var unused1 = logger.cleanupOldEntries();
    ListenableFuture<Void> unused2 = logger.migrateFromSharedTracker();
    return logger;
  }

  private PrivateLoggerImpl(
      Context context,
      PrivateLoggerConfig config,
      PrivateLoggerConnector connector,
      Executor executor,
      TimeSource timeSource,
      StabilityMonitor stabilityMonitor) {
    this.context = context;
    this.config = config;
    this.connector = connector;
    this.executor = executor;
    this.timeSource = timeSource;
    this.stabilityMonitor = stabilityMonitor;
  }

  /**
   * Generates a unique and filename-safe hash for the Private Log Source name. This is used to
   * ensure the database name is a valid filename, as the original name may contain characters that
   * are not allowed in file names.
   */
  static String getDatabaseName(String privateLogSourceName) {
    return "privatelogger-database-" + Hashing.sha256().hashString(privateLogSourceName, UTF_8);
  }

  static boolean hasDatabaseFiles(File dbFile) {
    for (String suffix : DATABASE_FILE_SUFFIXES) {
      if (new File(dbFile.getPath() + suffix).exists()) {
        return true;
      }
    }
    return false;
  }

  static void deleteDatabaseFiles(Context context, String dbName, File dbFile)
      throws IOException {
    boolean deleted = context.deleteDatabase(dbName);
    for (String suffix : DATABASE_FILE_SUFFIXES) {
      File remaining = new File(dbFile.getPath() + suffix);
      if (remaining.exists()) {
        throw new IOException(
            "Failed to delete database file "
                + remaining.getName()
                + " (deleteDatabase returned "
                + deleted
                + ")");
      }
    }
  }

  /** Returns the local Room database, creating it lazily on the sequential executor. */
  private PrivateLoggerDatabase getOrCreateDatabase() {
    if (database == null) {
      database = createDatabase();
    }
    return database;
  }

  /** Creates a new instance of the Room database. */
  private PrivateLoggerDatabase createDatabase() {
    return Room.databaseBuilder(
            this.context.getApplicationContext(),
            PrivateLoggerDatabase.class,
            getDatabaseName(config.getPrivateLogSourceName()))
        .allowMainThreadQueries() // A bit dangerous, but useful for testing. This is safe because
        // the main thread queries are only done in tests.
        .setAutoCloseTimeout(CLOSE_AFTER_UNUSED_SECONDS, SECONDS)
        // setAutoCloseTimeout will close the database on the QueryExecutor. The queryExecutor needs
        // to be set to the same executor that we run transactions on.
        .setQueryExecutor(executor)
        .build();
  }

  /**
   * Performs a one-time migration of contribution records from the legacy shared
   * TaskContributionTracker database into this logger's local ContributedEntry table.
   */
  @VisibleForTesting
  ListenableFuture<Void> migrateFromSharedTracker() {
    return Futures.submitAsync(
        () ->
            LegacyContributionMigration.migrate(
                context,
                database != null,
                this::getOrCreateDatabase,
                config.getPrivateLogSourceName(),
                directExecutor(),
                stabilityMonitor),
        executor);
  }

  @Override
  public void log(MessageLite event) {
    log(Collections.singletonList(event));
  }

  @Override
  public void log(List<? extends MessageLite> events) {
    executor.execute(() -> {
      try {
        if (events == null || events.isEmpty()) {
          return;
        }
        Instant now = timeSource.now();
        long timestampMillis = now.toEpochMilli();
        String timestamp = TimestampUtil.getIso8601String(now);

        List<DbLogEntry> dbLogEntries = new ArrayList<>(events.size());
        for (MessageLite event : events) {
          DbLogEntry dbLogEntry = new DbLogEntry();
          dbLogEntry.value = event.toByteArray();
          dbLogEntry.timestampMillis = timestampMillis;
          dbLogEntry.timestamp = timestamp;
          dbLogEntries.add(dbLogEntry);
        }
        getOrCreateDatabase().logEntryDao().insertAll(dbLogEntries);
        logCount += dbLogEntries.size();
        // Periodically perform retention cleanup every LOGS_PER_CLEANUP logs, and reset the
        // counter.
        if (logCount >= LOGS_PER_CLEANUP) {
          logCount %= LOGS_PER_CLEANUP;
          var unused = cleanupOldEntries();
        }
      } catch (RuntimeException e) {
        reportUnlessDatabaseError(e);
      }
    });
  }

  /**
   * Reports {@code e} as a bug unless it is a database error. SQLite throws unchecked exceptions
   * for conditions that are not bugs, such as a full disk or a corrupt file, and the default {@link
   * StabilityMonitor} crashes the process on a report. A database error only fails the operation it
   * happened in. A write on a full disk is dropped. A corrupt database file is deleted by Room (the
   * default {@code SupportSQLiteOpenHelper.Callback#onCorruption}), so the next open starts with an
   * empty database. A constraint violation is a bug and is still reported.
   */
  private void reportUnlessDatabaseError(Throwable e) {
    if (isDatabaseError(e)) {
      Log.w(TAG, "Database error", e);
      return;
    }
    stabilityMonitor.reportCrash(e);
  }

  private static boolean isDatabaseError(Throwable e) {
    return e instanceof SQLiteException && !(e instanceof SQLiteConstraintException);
  }

  @VisibleForTesting
  int getLogCount() {
    return logCount;
  }

  /**
   * Removes entries older than the retention period and unreferenced tasks from the database.
   *
   * <p>This is best-effort: all errors (synchronous and asynchronous) are reported to the {@link
   * StabilityMonitor} and swallowed. The returned future always succeeds.
   */
  @VisibleForTesting
  ListenableFuture<Void> cleanupOldEntries() {
    try {
      ListenableFuture<Void> cleanupFuture =
          Futures.submit(
              () -> {
                Duration retentionPeriod = config.getRetentionPeriod();
                if (retentionPeriod != null) {
                  File dbFile =
                      context
                          .getApplicationContext()
                          .getDatabasePath(getDatabaseName(config.getPrivateLogSourceName()));
                  if (database == null && !hasDatabaseFiles(dbFile)) {
                    return null;
                  }
                  Instant cutoffInstant = timeSource.now().minus(retentionPeriod);
                  long cutoffMillis = cutoffInstant.toEpochMilli();
                  PrivateLoggerDatabase db = getOrCreateDatabase();
                  db.runInTransaction(() -> {
                    db.logEntryDao().deleteOlderThan(cutoffMillis);
                    db.contributedEntryDao().deleteOlderThan(cutoffMillis);
                    db.taskDao().deleteOrphanTasks();
                  });
                }
                return null;
              },
              executor);
      return FluentFuture.from(cleanupFuture)
          .catching(
              Exception.class,
              e -> {
                reportUnlessDatabaseError(e);
                return null;
              },
              directExecutor());
    } catch (RuntimeException e) {
      reportUnlessDatabaseError(e);
      return immediateVoidFuture();
    }
  }

  /**
   * Initiates an upload task.
   *
   * <p>This method may be called on the main thread, but the {@link PrivateLoggerConnector} is
   * responsible for executing the upload asynchronously.
   *
   * @return A {@link ListenableFuture} that completes when the entire upload process finishes.
   *     Cancelling the returned future does not stop the upload.
   */
  @Override
  public ListenableFuture<Void> upload() {
    ListenableFuture<Void> previous;
    SettableFuture<Void> uploadDone;
    synchronized (lock) {
      if (uploadFuture != null && !uploadFuture.isDone()) {
        return Futures.nonCancellationPropagating(uploadFuture);
      }
      previous = operationTail;
      uploadDone = SettableFuture.create();
      this.uploadFuture = uploadDone;
      this.operationTail = uploadDone;
    }
    uploadDone.addListener(
        () -> {
          synchronized (lock) {
            if (this.uploadFuture == uploadDone) {
              this.uploadFuture = null;
            }
            if (this.operationTail == uploadDone) {
              this.operationTail = immediateVoidFuture();
            }
          }
        },
        directExecutor());
    chainOperation(previous, this::executeUpload, uploadDone);
    return Futures.nonCancellationPropagating(uploadDone);
  }

  private ListenableFuture<Void> executeUpload() {
    UploadSession session = new UploadSession();
    ListenableFuture<List<UploadOutcome>> outcomesFuture =
        connector.upload(config.getPrivateLogSourceName(), session::getData);

    ListenableFuture<Void> uploadAndRollbackFuture =
        Futures.transformAsync(
            outcomesFuture,
            outcomes -> {
              List<ListenableFuture<Void>> rollbackFutures = new ArrayList<>();
              for (UploadOutcome outcome : outcomes) {
                if (outcome.status().equals(UploadOutcome.Status.NOT_CONTRIBUTED)) {
                  rollbackFutures.add(session.rollbackContributions(outcome.taskName()));
                }
              }
              return Futures.transform(
                  Futures.allAsList(rollbackFutures),
                  // We don't care about the result of the rollbacks, just that they're all done.
                  ignored -> null,
                  directExecutor());
            },
            executor);

    // Best-effort cleanup post-upload: run under the caller's wakelock, ensuring cleanup
    // failures never fail the upload nor mask upload failures.
    return Futures.whenAllComplete(uploadAndRollbackFuture)
        .callAsync(
            () ->
                FluentFuture.from(cleanupOldEntries())
                    // Return the original upload result so the caller sees the real outcome.
                    .transformAsync(unused -> uploadAndRollbackFuture, directExecutor()),
            directExecutor());
  }

  /**
   * Deletes this logger's Room SQLite database files ({@code DbLogEntry}, {@code ContributedEntry},
   * {@code Task}, and {@code DatabaseMetadata}), removes any legacy contribution rows for this log
   * source from {@code task-contribution-database}, and invokes {@link
   * PrivateLoggerConnector#clearResourceCache()} to delete any disposable connector-side resource
   * cache.
   *
   * <p>No-ops cheaply without opening SQLite or recreating the Room database if no local or legacy
   * database files exist on disk. Mutually serialized with {@link #upload()}: waits for any
   * in-flight upload or clear to settle, and subsequent uploads wait until this clear completes.
   * Both local deletion and connector cache clearing run even if one fails; on failure, the
   * returned future fails with the first error and attaches any secondary error as suppressed.
   * Cancelling the returned future does not stop the clear.
   */
  @Override
  public ListenableFuture<Void> clearStoredData() {
    ListenableFuture<Void> previous;
    SettableFuture<Void> clearDone = SettableFuture.create();
    synchronized (lock) {
      previous = operationTail;
      // An upload requested after clearStoredData() must run after this clear rather than
      // coalescing onto an in-flight pre-clear upload.
      this.uploadFuture = null;
      this.operationTail = clearDone;
    }
    clearDone.addListener(
        () -> {
          synchronized (lock) {
            if (this.operationTail == clearDone) {
              this.operationTail = immediateVoidFuture();
            }
          }
        },
        directExecutor());
    chainOperation(previous, this::executeClear, clearDone);
    return Futures.nonCancellationPropagating(clearDone);
  }

  private static void chainOperation(
      ListenableFuture<Void> previous, AsyncCallable<Void> operation, SettableFuture<Void> done) {
    try {
      ListenableFuture<Void> actual =
          previous.isDone()
              ? operation.call()
              : Futures.whenAllComplete(previous).callAsync(operation, directExecutor());
      done.setFuture(actual);
    } catch (Throwable t) {
      done.setException(t);
      if (t instanceof Error error) {
        throw error;
      }
    }
  }

  private ListenableFuture<Void> executeClear() {
    ListenableFuture<Void> localClear = clearLocalDatabase();
    ListenableFuture<Void> connectorClear =
        Futures.submitAsync(connector::clearResourceCache, directExecutor());
    return Futures.whenAllComplete(localClear, connectorClear)
        .call(
            () -> {
              rethrowFirstFailure(ImmutableList.of(localClear, connectorClear));
              return null;
            },
            directExecutor());
  }

  private ListenableFuture<Void> clearLocalDatabase() {
    try {
      return Futures.submit(
          () -> {
            String dbName = getDatabaseName(config.getPrivateLogSourceName());
            Context appContext = context.getApplicationContext();
            File dbFile = appContext.getDatabasePath(dbName);
            boolean hasLocalDb = database != null || hasDatabaseFiles(dbFile);
            boolean hasLegacyDb = LegacyContributionMigration.hasLegacyDatabase(context);
            if (!hasLocalDb && !hasLegacyDb) {
              logCount = 0;
              return null;
            }
            IOException localFailure = null;
            if (hasLocalDb) {
              try {
                if (database != null) {
                  PrivateLoggerDatabase toClose = database;
                  database = null;
                  toClose.close();
                }
                deleteDatabaseFiles(appContext, dbName, dbFile);
                logCount = 0;
              } catch (IOException e) {
                localFailure = e;
              }
            }
            if (hasLegacyDb) {
              try {
                LegacyContributionMigration.clearForLogSource(
                    context, config.getPrivateLogSourceName());
              } catch (IOException e) {
                if (localFailure == null) {
                  localFailure = e;
                } else {
                  localFailure.addSuppressed(e);
                }
              }
            }
            if (localFailure != null) {
              throw localFailure;
            }
            return null;
          },
          executor);
    } catch (RuntimeException e) {
      return Futures.immediateFailedFuture(e);
    }
  }

  private static void rethrowFirstFailure(List<ListenableFuture<Void>> futures) throws Exception {
    Throwable first = null;
    for (ListenableFuture<Void> future : futures) {
      try {
        var unused = Futures.getDone(future);
      } catch (ExecutionException e) {
        Throwable cause = e.getCause() != null ? e.getCause() : e;
        if (first == null) {
          first = cause;
        } else if (!cause.equals(first)) {
          first.addSuppressed(cause);
        }
      } catch (CancellationException e) {
        if (first == null) {
          first = e;
        } else if (!e.equals(first)) {
          first.addSuppressed(e);
        }
      }
    }
    if (first instanceof Exception exception) {
      throw exception;
    }
    if (first instanceof Error error) {
      throw error;
    }
    if (first != null) {
      throw new AssertionError(first);
    }
  }

  private class UploadSession {
    private final Object sessionLock = new Object();

    @GuardedBy("sessionLock")
    private final Map<String, List<Long>> committedContributions = new HashMap<>();

    /**
     * Fetches and filters log entries for a given task.
     *
     * @param selectorContext The context for the task, containing metadata like the task name.
     * @return A {@link ListenableFuture} containing the list of filtered {@link LogEntry} protos.
     */
    ListenableFuture<List<LogEntry>> getData(SelectorContext selectorContext) {
      String taskName = selectorContext.getComputationProperties().getFederated().getTaskName();

      return Futures.submit(
          () -> {
            try {
              List<LogEntry> filteredEntries = new ArrayList<>();
              List<Long> entryIdsToCommit = new ArrayList<>();

              PrivateLoggerDatabase db = getOrCreateDatabase();
              db.runInTransaction(() -> {
                // Get or create the task ID.
                long taskId = db.taskDao().getOrCreateTaskId(taskName);
                Duration retentionPeriod = config.getRetentionPeriod();
                Instant now = timeSource.now();
                long cutoffMillis = now.minus(retentionPeriod).toEpochMilli();
                long nowMillis = now.toEpochMilli();
                List<DbLogEntry> uncontributedEntries =
                    db.logEntryDao().getUncontributedEntries(taskId, cutoffMillis);

                // Both getUncontributedEntries and markEntriesAsContributedForTimeRange run in
                // the same transaction with identical WHERE predicates and parameters, so no
                // concurrent writes can interleave and the rows marked as contributed in SQLite
                // match the rows returned and tracked in entryIdsToCommit for rollback.
                if (!uncontributedEntries.isEmpty()) {
                  db.contributedEntryDao()
                      .markEntriesAsContributedForTimeRange(taskId, cutoffMillis, nowMillis);
                }

                for (DbLogEntry dbLogEntry : uncontributedEntries) {
                  LogEntry.Builder logEntryBuilder =
                      LogEntry.builder()
                          .setValue(ByteString.copyFrom(dbLogEntry.value))
                          .setTimestamp(dbLogEntry.timestamp);
                  filteredEntries.add(logEntryBuilder.build());
                  entryIdsToCommit.add((long) dbLogEntry.id);
                }
              });

              // Track committed entry IDs in this session to support rollback if the upload fails.
              if (!entryIdsToCommit.isEmpty()) {
                synchronized (sessionLock) {
                  committedContributions
                      .computeIfAbsent(taskName, k -> new ArrayList<>())
                      .addAll(entryIdsToCommit);
                }
              }

              return filteredEntries;
            } catch (RuntimeException e) {
              if (isDatabaseError(e)) {
                // Not a bug, see reportUnlessDatabaseError. The checked exception tells the
                // connector that the read failed, so it does not report a bug either.
                Log.w(TAG, "Failed to read log entries", e);
                throw new IOException("Failed to read log entries", e);
              }
              stabilityMonitor.reportCrash(e);
              throw e;
            }
          },
          executor);
    }

    private ListenableFuture<Void> rollbackContributions(String taskName) {
      return Futures.submit(
          () -> {
            try {
              List<Long> entryIds;
              synchronized (sessionLock) {
                entryIds = committedContributions.remove(taskName);
              }
              if (entryIds != null && !entryIds.isEmpty()) {
                PrivateLoggerDatabase db = getOrCreateDatabase();
                Long taskId = db.taskDao().getTaskId(taskName);
                if (taskId != null) {
                  db.runInTransaction(() -> {
                    // Safely partition list to stay under SQLite's limit of 999 bound
                    // parameters per query. deleteContributions binds :taskId plus each
                    // entryId in chunk (1 + chunk.size()).
                    for (List<Long> chunk : Lists.partition(entryIds, 900)) {
                      db.contributedEntryDao().deleteContributions(taskId, chunk);
                    }
                  });
                }
              }
              return null;
            } catch (RuntimeException e) {
              reportUnlessDatabaseError(e);
              throw e;
            }
          },
          executor);
    }
  }
}
