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

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import android.content.Context;
import androidx.test.core.app.ApplicationProvider;
import androidx.test.ext.junit.runners.AndroidJUnit4;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.protobuf.ByteString;
import java.io.File;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ExecutionException;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;

/** Unit tests for {@link SourceIdSeedStore}. */
@RunWith(AndroidJUnit4.class)
public final class SourceIdSeedStoreTest {

  @Rule public final TemporaryFolder temporaryFolder = new TemporaryFolder();

  @Test
  public void getOrCreateSeed_freshStore_generatesAndPersistsSixteenByteSeed() throws Exception {
    File file = new File(temporaryFolder.getRoot(), SourceIdSeedStore.FILE_NAME);
    SourceIdSeedStore store = newStore(file);

    ByteString first = store.getOrCreateSeed().get();
    ByteString second = store.getOrCreateSeed().get();

    assertThat(first.size()).isEqualTo(SourceIdSeedStore.SEED_BYTES);
    assertThat(second).isEqualTo(first);
    assertThat(file.exists()).isTrue();
    assertThat(store.consumeCorruptFileReplaced()).isFalse();
  }

  @Test
  public void getOrCreateSeed_existingFile_returnsPersistedSeed() throws Exception {
    ByteString existingSeed = ByteString.copyFromUtf8("0123456789abcdef");
    File file = new File(temporaryFolder.getRoot(), "existing_" + SourceIdSeedStore.FILE_NAME);
    Files.write(
        file.toPath(), SourceIdSeedState.newBuilder().setSalt(existingSeed).build().toByteArray());
    SourceIdSeedStore store = newStore(file);

    assertThat(store.getOrCreateSeed().get()).isEqualTo(existingSeed);
  }

  @Test
  public void getOrCreateSeed_concurrentCallsOnFreshStore_returnSameSeed() throws Exception {
    File file = new File(temporaryFolder.getRoot(), "concurrent_" + SourceIdSeedStore.FILE_NAME);
    SourceIdSeedStore store = newStore(file);

    List<ListenableFuture<ByteString>> futures = new ArrayList<>();
    for (int i = 0; i < 8; i++) {
      futures.add(store.getOrCreateSeed());
    }

    ByteString expected = futures.get(0).get();
    assertThat(expected.size()).isEqualTo(SourceIdSeedStore.SEED_BYTES);
    for (ListenableFuture<ByteString> future : futures) {
      assertThat(future.get()).isEqualTo(expected);
    }
  }

  @Test
  public void getOrCreateSeed_separateStores_generateDistinctSeeds() throws Exception {
    SourceIdSeedStore storeA = newStore(new File(temporaryFolder.getRoot(), "seed_a.pb"));
    SourceIdSeedStore storeB = newStore(new File(temporaryFolder.getRoot(), "seed_b.pb"));

    assertThat(storeA.getOrCreateSeed().get()).isNotEqualTo(storeB.getOrCreateSeed().get());
  }

  @Test
  public void getOrCreateSeed_corruptFile_replacesWithFreshPersistedSeedAndReportsIt()
      throws Exception {
    File file = temporaryFolder.newFile("corrupt_" + SourceIdSeedStore.FILE_NAME);
    byte[] notAProto = new byte[12];
    Arrays.fill(notAProto, (byte) 0xff);
    Files.write(file.toPath(), notAProto);
    SourceIdSeedStore store = newStore(file);

    ByteString first = store.getOrCreateSeed().get();
    boolean replacedAfterFirst = store.consumeCorruptFileReplaced();
    ByteString second = store.getOrCreateSeed().get();

    assertThat(first.size()).isEqualTo(SourceIdSeedStore.SEED_BYTES);
    assertThat(second).isEqualTo(first);
    assertThat(replacedAfterFirst).isTrue();
    assertThat(store.consumeCorruptFileReplaced()).isFalse();
  }

  @Test
  public void getOrCreateSeed_unwritableFile_failsFuture() throws Exception {
    File notADirectory = temporaryFolder.newFile("not_a_dir");
    SourceIdSeedStore store = newStore(new File(notADirectory, SourceIdSeedStore.FILE_NAME));

    assertThrows(ExecutionException.class, () -> store.getOrCreateSeed().get());
  }

  @Test
  public void forContext_storesShareOneSeedFileInNoBackupFilesDir() throws Exception {
    Context context = ApplicationProvider.getApplicationContext();
    SourceIdSeedStore first = SourceIdSeedStore.forContext(context);
    SourceIdSeedStore second = SourceIdSeedStore.forContext(context);

    ByteString firstSeed = first.getOrCreateSeed().get();

    assertThat(second.getOrCreateSeed().get()).isEqualTo(firstSeed);
    assertThat(new File(context.getNoBackupFilesDir(), SourceIdSeedStore.FILE_NAME).exists())
        .isTrue();
  }

  private static SourceIdSeedStore newStore(File file) {
    return new SourceIdSeedStore(() -> file);
  }
}
