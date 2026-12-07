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
package com.google.fcp.client.confidentialcompute;

import android.database.Cursor;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.intelligence.fcp.confidentialcompute.AccessPolicyEndorsementOptions;
import java.util.List;
import java.util.Map;

/**
 * Encodes {@link TimestampedInput} records or query result rows into an encrypted CAv1 payload for
 * a {@link WorkloadSet} (corresponding to {@code FederatedComputeCheckpointBuilder} in {@code
 * tensorflow_federated/cc/core/impl/aggregation/protocol/federated_compute_checkpoint_builder.cc}
 * and {@code HttpFederatedProtocol::EncryptPayloadForConfidentialAggregation} in {@code
 * fcp/client/http/http_federated_protocol.cc}).
 */
public interface ConfidentialPayloadEncoder {

  /**
   * Verifies the encryption config and endorsements of {@code workloadSet} against {@code
   * endorsementOptions}, then transforms {@code inputs} into a single encrypted CAv1 payload for
   * the verified key. The encoding runs on the encoder's executor, never on the caller's thread.
   *
   * <p>Only pass records that have not been contributed to {@code workloadSet} yet. A record may be
   * passed again only if its earlier upload failed with {@link UploadAbortedException} or never
   * happened. See the package README.
   *
   * <p>When {@link WorkloadSet#privacyIdSpec()} configures a privacy ID, the encrypted checkpoint
   * includes a {@code confidential_compute_privacy_id} tensor derived from a persisted per-device
   * seed and {@link WorkloadSet#name()}.
   *
   * <p>The future fails with {@link PayloadEncodingException} if attestation verification of the
   * workload set's encryption config fails, if {@code inputs} is empty, if an output vector of the
   * workload set's plan names no input column, if loading or persisting the privacy ID seed fails,
   * or if the inputs cannot be serialized or encrypted, and with {@link
   * java.util.concurrent.RejectedExecutionException} if the encoder's executor has been shut down
   * (the call itself does not throw).
   *
   * @param workloadSet the fetched workload set to encode for
   * @param endorsementOptions the trusted KMS and access-policy verifying keys, and whether
   *     transparency log entries are required, that the workload set's encryption config is
   *     verified against
   * @param inputs the records to encode
   */
  ListenableFuture<EncodedPayload> encode(
      WorkloadSet workloadSet,
      AccessPolicyEndorsementOptions endorsementOptions,
      List<? extends TimestampedInput> inputs);

  /**
   * Like {@link #encode(WorkloadSet, AccessPolicyEndorsementOptions, List)}, but encodes the rows
   * of a single query result, such as a SQL query's, with one checkpoint tensor per column.
   *
   * <p>Columns are named and typed after the plan's {@link LegacyFcpCompat#outputVectorSpecs()}
   * when present ({@code INT32} and {@code BOOL} to {@code DT_INT32}, {@code INT64} to {@code
   * DT_INT64}, {@code FLOAT} to {@code DT_FLOAT}, {@code DOUBLE} to {@code DT_DOUBLE}, {@code
   * STRING} and {@code BYTES} to {@code DT_STRING}). The query name prefix comes from the workload
   * set's output vector specs; plans with multiple query prefixes fail with {@link
   * PayloadEncodingException} and must use {@link #encode(WorkloadSet,
   * AccessPolicyEndorsementOptions, Map)}. When a column's type is unspecified or the plan has no
   * output vector specs, the type comes from its first row (integer to {@code DT_INT64}, float to
   * {@code DT_DOUBLE}, string and blob to {@code DT_STRING}) and mixed types are rejected. Null
   * values are not allowed.
   *
   * <p>When {@link WorkloadSet#privacyIdSpec()} configures a privacy ID, {@code rows} must have a
   * {@code confidential_compute_event_time} column of strings in the format {@code
   * YYYY-MM-DDTHH:MM:SS[.fff](Z|+HH:MM|-HH:MM)} and no {@code confidential_compute_privacy_id}
   * column. When no privacy ID is configured, neither requirement applies and any {@code
   * confidential_compute_privacy_id} column in {@code rows} is included like any other column.
   *
   * <p>The encoder takes ownership of {@code rows}: it reads {@code rows} on its executor and
   * closes it on its executor when encoding finishes, fails, or is cancelled (or on the calling
   * thread if the executor rejects the task). Do not use or close {@code rows} after calling this
   * method.
   */
  ListenableFuture<EncodedPayload> encode(
      WorkloadSet workloadSet, AccessPolicyEndorsementOptions endorsementOptions, Cursor rows);

  /**
   * Like {@link #encode(WorkloadSet, AccessPolicyEndorsementOptions, Cursor)}, but encodes the
   * results of one or more queries, keyed by query name, into a single checkpoint.
   *
   * <p>Each entry's key must be a non-empty query name without {@code '/'}. When the plan has
   * {@link LegacyFcpCompat#outputVectorSpecs()}, each output vector matches {@code
   * <queryName>/<columnName>} against the cursor for {@code queryName}; when it has none, every
   * cursor's columns are written under {@code <queryName>/<columnName>} with types inferred from
   * their first row. Queries may have different row counts. Individual cursors may be empty as long
   * as at least one cursor has rows, in which case an empty query's columns are emitted as
   * zero-length tensors typed from {@link LegacyFcpCompat#outputVectorSpecs()} (failing if any
   * empty query's column type is unspecified); an empty map or all-empty cursors fail with {@link
   * PayloadEncodingException}.
   *
   * <p>When {@link WorkloadSet#privacyIdSpec()} configures a privacy ID, every cursor in {@code
   * rowsByQuery} must have a {@code confidential_compute_event_time} column and no {@code
   * confidential_compute_privacy_id} column, and a single {@code confidential_compute_privacy_id}
   * tensor is added to the checkpoint.
   *
   * <p>The encoder snapshots {@code rowsByQuery} and takes ownership of every cursor in it, reading
   * and closing all of them on its executor when encoding finishes, fails, or is cancelled (or on
   * the calling thread if the executor rejects the task). Do not use or close any cursor in {@code
   * rowsByQuery} after calling this method.
   */
  ListenableFuture<EncodedPayload> encode(
      WorkloadSet workloadSet,
      AccessPolicyEndorsementOptions endorsementOptions,
      Map<String, ? extends Cursor> rowsByQuery);
}
