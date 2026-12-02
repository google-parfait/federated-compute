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
package com.google.fcp.client.confidentialcompute.internal.encode;

import static com.google.common.util.concurrent.Futures.immediateFuture;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;

import android.content.Context;
import androidx.annotation.Nullable;
import androidx.annotation.VisibleForTesting;
import androidx.datastore.core.CorruptionException;
import androidx.datastore.core.Serializer;
import androidx.datastore.core.handlers.ReplaceFileCorruptionHandler;
import androidx.datastore.guava.GuavaDataStore;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.errorprone.annotations.concurrent.GuardedBy;
import com.google.protobuf.ByteString;
import com.google.protobuf.ExtensionRegistryLite;
import com.google.protobuf.InvalidProtocolBufferException;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.security.SecureRandom;
import java.util.concurrent.Callable;
import java.util.concurrent.atomic.AtomicBoolean;
import kotlin.Unit;
import kotlin.coroutines.Continuation;

/**
 * Persists a per-device random seed ({@code source_id_seed}) for deriving static privacy IDs.
 * Backed by a Jetpack DataStore file holding a {@link SourceIdSeedState}.
 *
 * <p>Mirrors {@code GetOrCreateSourceIdSeed} in {@code fcp/client/fl_runner.cc}, which generates a
 * 16-byte random token once and persists it in OpStats ({@code SourceIdSeed.salt}).
 */
public final class SourceIdSeedStore {

  /** 128-bit random seed, matching {@code fcp::RandomToken} in {@code fcp/base/random_token.h}. */
  @VisibleForTesting static final int SEED_BYTES = 16;

  /** File under {@code Context.getNoBackupFilesDir()} that holds the persisted seed. */
  @VisibleForTesting static final String FILE_NAME = "fcp_source_id_seed.pb";

  private static final SecureRandom SECURE_RANDOM = new SecureRandom();
  private static final Object lock = new Object();

  // DataStore allows one instance per file per process, so the production store is a singleton.
  // It cannot be final: creating it needs the Context, which is only available in forContext.
  @SuppressWarnings("NonFinalStaticField")
  @GuardedBy("lock")
  @Nullable
  private static SourceIdSeedStore sharedStore;

  private final GuavaDataStore<SourceIdSeedState> dataStore;
  private final AtomicBoolean corruptFileReplaced = new AtomicBoolean();

  /**
   * Returns the store for this process, backed by {@link #FILE_NAME} in the app's no-backup files
   * dir. Unlike the C++ client's OpStats, which is in the files dir, the seed is not backed up, so
   * a backup restored on another device does not carry it.
   */
  public static SourceIdSeedStore forContext(Context context) {
    synchronized (lock) {
      if (sharedStore == null) {
        Context appContext = context.getApplicationContext();
        sharedStore =
            new SourceIdSeedStore(
                () -> {
                  File noBackupFilesDir = appContext.getNoBackupFilesDir();
                  if (noBackupFilesDir == null) {
                    throw new IOException("Context.getNoBackupFilesDir() returned null");
                  }
                  return new File(noBackupFilesDir, FILE_NAME);
                });
      }
      return sharedStore;
    }
  }

  /**
   * Creates a store backed by the file that {@code produceFile} returns. A file that cannot be
   * parsed is replaced with the empty state, so the next {@link #getOrCreateSeed()} generates and
   * persists a new seed instead of failing every upload; {@link #consumeCorruptFileReplaced()}
   * reports that it happened.
   */
  @VisibleForTesting
  public SourceIdSeedStore(Callable<File> produceFile) {
    this.dataStore =
        new GuavaDataStore.Builder<>(SourceIdSeedStateSerializer.INSTANCE, produceFile)
            .setCorruptionHandler(
                new ReplaceFileCorruptionHandler<>(unused -> {
                  corruptFileReplaced.set(true);
                  return SourceIdSeedState.getDefaultInstance();
                }))
            .build();
  }

  private static final class SourceIdSeedStateSerializer implements Serializer<SourceIdSeedState> {
    static final SourceIdSeedStateSerializer INSTANCE = new SourceIdSeedStateSerializer();

    @Override
    public SourceIdSeedState getDefaultValue() {
      return SourceIdSeedState.getDefaultInstance();
    }

    @Override
    public Object readFrom(InputStream input, Continuation<? super SourceIdSeedState> continuation) {
      try {
        return SourceIdSeedState.parseFrom(input, ExtensionRegistryLite.getEmptyRegistry());
      } catch (InvalidProtocolBufferException e) {
        throw rethrowUnchecked(new CorruptionException("Cannot read proto.", e));
      } catch (IOException e) {
        throw rethrowUnchecked(e);
      }
    }

    @Override
    public Object writeTo(
        SourceIdSeedState t, OutputStream output, Continuation<? super Unit> continuation) {
      try {
        t.writeTo(output);
        return Unit.INSTANCE;
      } catch (IOException e) {
        throw rethrowUnchecked(e);
      }
    }

    // Kotlin suspend methods do not declare checked exceptions in Java bytecode, so we rethrow
    // CorruptionException/IOException directly via type-erased generic cast for DataStore to catch.
    @SuppressWarnings("unchecked")
    private static <E extends Throwable> RuntimeException rethrowUnchecked(Throwable t) throws E {
      throw (E) t;
    }
  }

  /**
   * Returns whether a corrupt seed file was encountered by the corruption handler since the last
   * call. When recovery succeeds, the seed read after it is new, so the privacy IDs derived from it
   * differ from the earlier ones.
   */
  public boolean consumeCorruptFileReplaced() {
    return corruptFileReplaced.getAndSet(false);
  }

  /**
   * Returns the persisted seed bytes, generating and persisting a new {@value #SEED_BYTES}-byte
   * random seed if none is stored yet.
   *
   * <p>The check-and-generate step runs inside {@link GuavaDataStore#updateDataAsync} so concurrent
   * callers on first use persist and observe the same seed. Never log the returned bytes.
   */
  public ListenableFuture<ByteString> getOrCreateSeed() {
    return Futures.transformAsync(
        dataStore.getDataAsync(),
        state -> {
          if (!state.getSalt().isEmpty()) {
            return immediateFuture(state.getSalt());
          }
          return Futures.transform(
              dataStore.updateDataAsync(current -> {
                if (!current.getSalt().isEmpty()) {
                  return current;
                }
                byte[] seed = new byte[SEED_BYTES];
                SECURE_RANDOM.nextBytes(seed);
                return SourceIdSeedState.newBuilder().setSalt(ByteString.copyFrom(seed)).build();
              }),
              SourceIdSeedState::getSalt,
              directExecutor());
        },
        directExecutor());
  }
}
