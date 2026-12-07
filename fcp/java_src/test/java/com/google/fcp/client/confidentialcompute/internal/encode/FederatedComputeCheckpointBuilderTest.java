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
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;

import android.database.Cursor;
import android.database.MatrixCursor;
import androidx.test.ext.junit.runners.AndroidJUnit4;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.fcp.client.confidentialcompute.LegacyFcpCompat.OutputVectorDataType;
import com.google.fcp.client.confidentialcompute.LegacyFcpCompat.OutputVectorSpec;
import com.google.fcp.client.confidentialcompute.PayloadEncodingException;
import com.google.fcp.client.confidentialcompute.TimestampedInput;
import com.google.protobuf.ByteString;
import com.google.protobuf.CodedInputStream;
import com.google.protobuf.ExtensionRegistryLite;
import tensorflow_federated.aggregation.Tensor.DataType;
import tensorflow_federated.aggregation.Tensor.TensorProto;
import java.io.ByteArrayInputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Unit tests for {@link FederatedComputeCheckpointBuilder}. */
@RunWith(AndroidJUnit4.class)
public final class FederatedComputeCheckpointBuilderTest {

  private static final byte[] expectedHeader = "FCv1".getBytes(UTF_8);

  @Test
  public void buildCheckpoint_emptyList_serializesHeaderAndFooter() throws Exception {
    byte[] checkpoint =
        FederatedComputeCheckpointBuilder.buildCheckpoint(ImmutableList.of(), ImmutableMap.of())
            .toByteArray();

    assertThat(checkpoint.length).isAtLeast(expectedHeader.length + 4);

    byte[] header = Arrays.copyOf(checkpoint, expectedHeader.length);
    assertThat(header).isEqualTo(expectedHeader);

    byte[] footer = Arrays.copyOfRange(checkpoint, checkpoint.length - 4, checkpoint.length);
    assertThat(footer).isEqualTo(new byte[4]);

    CodedInputStream cis =
        CodedInputStream.newInstance(
            new ByteArrayInputStream(
                checkpoint, expectedHeader.length, checkpoint.length - expectedHeader.length - 4));

    // 1. Check 'entry' Tensor
    long nameLen = cis.readUInt64();
    String name = new String(cis.readRawBytes((int) nameLen), UTF_8);
    assertThat(name).isEqualTo("entry");

    long tensorLen = cis.readUInt64();
    byte[] tensorBytes = cis.readRawBytes((int) tensorLen);
    TensorProto entriesTensor =
        TensorProto.parseFrom(tensorBytes, ExtensionRegistryLite.getEmptyRegistry());
    assertThat(entriesTensor.getDtype()).isEqualTo(DataType.DT_STRING);
    assertThat(entriesTensor.getShape().getDimSizes(0)).isEqualTo(0);

    // 2. Check 'confidential_compute_event_time' Tensor
    long timeNameLen = cis.readUInt64();
    String timeName = new String(cis.readRawBytes((int) timeNameLen), UTF_8);
    assertThat(timeName).isEqualTo("confidential_compute_event_time");

    long timeTensorLen = cis.readUInt64();
    byte[] timeTensorBytes = cis.readRawBytes((int) timeTensorLen);
    TensorProto eventTimesTensor =
        TensorProto.parseFrom(timeTensorBytes, ExtensionRegistryLite.getEmptyRegistry());
    assertThat(eventTimesTensor.getDtype()).isEqualTo(DataType.DT_STRING);
    assertThat(eventTimesTensor.getShape().getDimSizes(0)).isEqualTo(0);

    assertThat(cis.isAtEnd()).isTrue();
  }

  @Test
  public void buildCheckpoint_validEntries_serializesCorrectly() throws Exception {
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(
            TimestampedInput.of(ByteString.copyFromUtf8("cat"), "2026-05-26T12:00:00Z"),
            TimestampedInput.of(ByteString.copyFromUtf8("dog"), "2026-05-26T12:01:00Z"));

    byte[] checkpoint =
        FederatedComputeCheckpointBuilder.buildCheckpoint(entries, ImmutableMap.of()).toByteArray();

    CodedInputStream cis =
        CodedInputStream.newInstance(
            new ByteArrayInputStream(
                checkpoint, expectedHeader.length, checkpoint.length - expectedHeader.length - 4));

    // 1. Parse 'entry'
    long nameLen = cis.readUInt64();
    String name = new String(cis.readRawBytes((int) nameLen), UTF_8);
    assertThat(name).isEqualTo("entry");

    long tensorLen = cis.readUInt64();
    byte[] tensorBytes = cis.readRawBytes((int) tensorLen);
    TensorProto entriesTensor =
        TensorProto.parseFrom(tensorBytes, ExtensionRegistryLite.getEmptyRegistry());
    assertThat(entriesTensor.getDtype()).isEqualTo(DataType.DT_STRING);
    assertThat(entriesTensor.getShape().getDimSizes(0)).isEqualTo(2);

    CodedInputStream contentCis = entriesTensor.getContent().newCodedInput();
    long catSize = contentCis.readUInt64();
    long dogSize = contentCis.readUInt64();
    assertThat(catSize).isEqualTo(3);
    assertThat(dogSize).isEqualTo(3);

    byte[] catBytes = contentCis.readRawBytes(3);
    byte[] dogBytes = contentCis.readRawBytes(3);
    assertThat(new String(catBytes, UTF_8)).isEqualTo("cat");
    assertThat(new String(dogBytes, UTF_8)).isEqualTo("dog");

    // 2. Parse 'confidential_compute_event_time' as DT_STRING
    long timeNameLen = cis.readUInt64();
    String timeName = new String(cis.readRawBytes((int) timeNameLen), UTF_8);
    assertThat(timeName).isEqualTo("confidential_compute_event_time");

    long timeTensorLen = cis.readUInt64();
    byte[] timeTensorBytes = cis.readRawBytes((int) timeTensorLen);
    TensorProto eventTimesTensor =
        TensorProto.parseFrom(timeTensorBytes, ExtensionRegistryLite.getEmptyRegistry());
    assertThat(eventTimesTensor.getDtype()).isEqualTo(DataType.DT_STRING);
    assertThat(eventTimesTensor.getShape().getDimSizes(0)).isEqualTo(2);

    CodedInputStream timeContentCis = eventTimesTensor.getContent().newCodedInput();
    long t1Len = timeContentCis.readUInt64();
    long t2Len = timeContentCis.readUInt64();
    assertThat(t1Len).isEqualTo(20);
    assertThat(t2Len).isEqualTo(20);
    byte[] t1Bytes = timeContentCis.readRawBytes(20);
    byte[] t2Bytes = timeContentCis.readRawBytes(20);
    assertThat(new String(t1Bytes, UTF_8)).isEqualTo("2026-05-26T12:00:00Z");
    assertThat(new String(t2Bytes, UTF_8)).isEqualTo("2026-05-26T12:01:00Z");

    assertThat(cis.isAtEnd()).isTrue();
  }

  @Test
  public void buildCheckpoint_planOutputVectors_namesTensorsAfterOutputNames() throws Exception {
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(TimestampedInput.of(ByteString.copyFromUtf8("cat"), "2026-05-26T12:00Z"));
    // SQL data upload plans set both output name and vector name to "<query_name>/<column>".
    ImmutableMap<String, OutputVectorSpec> outputVectorSpecs =
        ImmutableMap.of(
            "upload_query/entry", OutputVectorSpec.of("upload_query/entry"),
            "upload_query/confidential_compute_event_time",
                OutputVectorSpec.of("upload_query/confidential_compute_event_time"));

    ImmutableMap<String, TensorProto> tensors =
        readTensors(FederatedComputeCheckpointBuilder.buildCheckpoint(entries, outputVectorSpecs));

    assertThat(tensors.keySet())
        .containsExactly("upload_query/entry", "upload_query/confidential_compute_event_time");
    ImmutableMap<String, TensorProto> bareTensors =
        readTensors(FederatedComputeCheckpointBuilder.buildCheckpoint(entries, ImmutableMap.of()));
    assertThat(tensors.get("upload_query/entry")).isEqualTo(bareTensors.get("entry"));
    assertThat(tensors.get("upload_query/confidential_compute_event_time"))
        .isEqualTo(bareTensors.get("confidential_compute_event_time"));
  }

  @Test
  public void buildCheckpoint_outputNameDiffersFromVectorName_usesOutputName() throws Exception {
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(TimestampedInput.of(ByteString.copyFromUtf8("cat"), "2026-05-26T12:00Z"));

    ImmutableMap<String, TensorProto> tensors =
        readTensors(
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                entries,
                ImmutableMap.of(
                    "q/out_entry", OutputVectorSpec.of("q/entry"),
                    "q/out_time", OutputVectorSpec.of("confidential_compute_event_time"))));

    assertThat(tensors.keySet()).containsExactly("q/out_entry", "q/out_time");
  }

  @Test
  public void buildCheckpoint_columnNotInPlan_isDropped() throws Exception {
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(TimestampedInput.of(ByteString.copyFromUtf8("cat"), "2026-05-26T12:00Z"));

    ImmutableMap<String, TensorProto> tensors =
        readTensors(
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                entries,
                ImmutableMap.of("upload_query/entry", OutputVectorSpec.of("upload_query/entry"))));

    assertThat(tensors.keySet()).containsExactly("upload_query/entry");
  }

  @Test
  public void buildCheckpoint_planOutputVectorIsNotAColumn_throws() {
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(TimestampedInput.of(ByteString.copyFromUtf8("cat"), "2026-05-26T12:00Z"));

    PayloadEncodingException e =
        assertThrows(
            PayloadEncodingException.class,
            () ->
                FederatedComputeCheckpointBuilder.buildCheckpoint(
                    entries,
                    ImmutableMap.of(
                        "upload_query/entry", OutputVectorSpec.of("upload_query/entry"),
                        "upload_query/other", OutputVectorSpec.of("upload_query/other"))));
    assertThat(e).hasMessageThat().contains("upload_query/other");
  }

  @Test
  public void buildCheckpoint_vectorNameOnlySharesSuffix_throws() {
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(TimestampedInput.of(ByteString.copyFromUtf8("cat"), "2026-05-26T12:00Z"));

    // "my_entry" ends in "entry" but not in "/entry", so it is not the entry column.
    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                entries, ImmutableMap.of("q/my_entry", OutputVectorSpec.of("q/my_entry"))));
  }

  @Test
  public void buildCheckpoint_withPrivacyId_writesUnprefixedSingleElementStringTensor()
      throws Exception {
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(
            TimestampedInput.of(ByteString.copyFromUtf8("cat"), "2026-05-26T12:00:00Z"),
            TimestampedInput.of(ByteString.copyFromUtf8("dog"), "2026-05-26T12:01:00Z"));
    ByteString privacyId = ByteString.copyFromUtf8("0123456789abcdef");
    ImmutableMap<String, OutputVectorSpec> outputVectorSpecs =
        ImmutableMap.of(
            "upload_query/entry", OutputVectorSpec.of("upload_query/entry"),
            "upload_query/confidential_compute_event_time",
                OutputVectorSpec.of("upload_query/confidential_compute_event_time"));

    ImmutableMap<String, TensorProto> tensors =
        readTensors(
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                entries, outputVectorSpecs, privacyId));

    assertThat(tensors.keySet())
        .containsExactly(
            "confidential_compute_privacy_id",
            "upload_query/entry",
            "upload_query/confidential_compute_event_time");
    TensorProto privacyIdTensor = tensors.get("confidential_compute_privacy_id");
    assertThat(privacyIdTensor.getDtype()).isEqualTo(DataType.DT_STRING);
    assertThat(privacyIdTensor.getShape().getDimSizesList()).containsExactly(1L);
    CodedInputStream contentCis = privacyIdTensor.getContent().newCodedInput();
    assertThat(contentCis.readUInt64()).isEqualTo(16);
    assertThat(ByteString.copyFrom(contentCis.readRawBytes(16))).isEqualTo(privacyId);
    assertThat(contentCis.isAtEnd()).isTrue();
  }

  @Test
  public void buildCheckpoint_withPrivacyIdAndEmptyOutputVectors_writesBarePrivacyIdTensor()
      throws Exception {
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(TimestampedInput.of(ByteString.copyFromUtf8("cat"), "2026-05-26T12:00Z"));
    ByteString privacyId = ByteString.copyFrom(new byte[] {1, 2, 3, 4});

    ImmutableMap<String, TensorProto> tensors =
        readTensors(
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                entries, ImmutableMap.of(), privacyId));

    assertThat(tensors.keySet())
        .containsExactly(
            "confidential_compute_privacy_id", "entry", "confidential_compute_event_time");
  }

  @Test
  public void buildCheckpoint_withNullPrivacyId_omitsPrivacyIdTensor() throws Exception {
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(TimestampedInput.of(ByteString.copyFromUtf8("cat"), "2026-05-26T12:00Z"));

    ByteString withNull =
        FederatedComputeCheckpointBuilder.buildCheckpoint(entries, ImmutableMap.of(), null);
    ByteString twoArg =
        FederatedComputeCheckpointBuilder.buildCheckpoint(entries, ImmutableMap.of());

    assertThat(withNull).isEqualTo(twoArg);
    assertThat(readTensors(withNull)).doesNotContainKey("confidential_compute_privacy_id");
  }

  @Test
  public void buildCheckpoint_outputVectorUsesPrivacyIdName_throwsPayloadEncodingException() {
    ImmutableList<TimestampedInput> entries =
        ImmutableList.of(TimestampedInput.of(ByteString.copyFromUtf8("cat"), "2026-05-26T12:00Z"));
    ByteString privacyId = ByteString.copyFromUtf8("0123456789abcdef");

    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                entries,
                ImmutableMap.of("confidential_compute_privacy_id", OutputVectorSpec.of("entry")),
                privacyId));
  }

  @Test
  public void buildCheckpoint_nullArguments_throwsNullPointerException() {
    assertThrows(
        NullPointerException.class,
        () -> FederatedComputeCheckpointBuilder.buildCheckpoint(null, ImmutableMap.of()));
    assertThrows(
        NullPointerException.class,
        () -> FederatedComputeCheckpointBuilder.buildCheckpoint(ImmutableList.of(), null));
    List<TimestampedInput> inputsWithNull = Collections.singletonList(null);
    assertThrows(
        NullPointerException.class,
        () -> FederatedComputeCheckpointBuilder.buildCheckpoint(inputsWithNull, ImmutableMap.of()));
  }

  @Test
  public void buildCheckpointFromRows_nullArguments_throwsNullPointerException() {
    assertThrows(
        NullPointerException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                (Cursor) null, ImmutableMap.of(), null));
    MatrixCursor rows = new MatrixCursor(new String[] {"confidential_compute_event_time"});
    assertThrows(
        NullPointerException.class,
        () -> FederatedComputeCheckpointBuilder.buildCheckpoint(rows, null, null));
  }

  @Test
  public void buildCheckpointFromRows_writesOneTensorPerColumnTypedByItsValues() throws Exception {
    MatrixCursor rows =
        new MatrixCursor(
            new String[] {"name", "count", "score", "raw", "confidential_compute_event_time"});
    rows.addRow(new Object[] {"cat", 3L, 0.5, new byte[] {1, 2}, "2026-11-02T14:03:27.512+00:00"});
    rows.addRow(new Object[] {"dog", -1L, 2.25, new byte[] {3}, "2026-11-02T15:00:00Z"});

    ImmutableMap<String, TensorProto> tensors =
        readTensors(
            FederatedComputeCheckpointBuilder.buildCheckpoint(rows, ImmutableMap.of(), null));

    assertThat(tensors.keySet())
        .containsExactly("name", "count", "score", "raw", "confidential_compute_event_time")
        .inOrder();
    assertThat(readStrings(tensors.get("name"))).containsExactly("cat", "dog").inOrder();
    assertThat(tensors.get("count").getDtype()).isEqualTo(DataType.DT_INT64);
    assertThat(tensors.get("count").getShape().getDimSizesList()).containsExactly(2L);
    ByteBuffer counts =
        tensors.get("count").getContent().asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN);
    assertThat(counts.getLong()).isEqualTo(3L);
    assertThat(counts.getLong()).isEqualTo(-1L);
    assertThat(counts.hasRemaining()).isFalse();
    assertThat(tensors.get("score").getDtype()).isEqualTo(DataType.DT_DOUBLE);
    ByteBuffer scores =
        tensors.get("score").getContent().asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN);
    assertThat(scores.getDouble()).isEqualTo(0.5);
    assertThat(scores.getDouble()).isEqualTo(2.25);
    assertThat(scores.hasRemaining()).isFalse();
    assertThat(tensors.get("raw").getDtype()).isEqualTo(DataType.DT_STRING);
    CodedInputStream raw = tensors.get("raw").getContent().newCodedInput();
    assertThat(raw.readUInt64()).isEqualTo(2);
    assertThat(raw.readUInt64()).isEqualTo(1);
    assertThat(raw.readRawBytes(3)).isEqualTo(new byte[] {1, 2, 3});
    assertThat(readStrings(tensors.get("confidential_compute_event_time")))
        .containsExactly("2026-11-02T14:03:27.512+00:00", "2026-11-02T15:00:00Z")
        .inOrder();
  }

  @Test
  public void buildCheckpointFromRows_planOutputVectors_namesAndTypesTensorsAndDropsOthers()
      throws Exception {
    MatrixCursor rows =
        new MatrixCursor(
            new String[] {
              "small_int",
              "big_int",
              "flag",
              "ratio",
              "score",
              "label",
              "raw",
              "unused",
              "confidential_compute_event_time"
            });
    // Include integer values in FLOAT/DOUBLE columns and a BLOB in a STRING column, as SQLite can
    // return from numeric expressions and ExampleStore string inputs.
    rows.addRow(
        new Object[] {
          7,
          3_000_000_000L,
          1,
          0,
          1,
          "cat".getBytes(UTF_8),
          new byte[] {1, 2},
          null,
          "2026-11-02T14:03:27Z"
        });
    rows.addRow(
        new Object[] {
          -2, -1L, 0, 1.5f, 2.25, "dog", new byte[] {3}, "ignored", "2026-11-02T14:03:28Z"
        });

    ImmutableMap<String, OutputVectorSpec> specs =
        ImmutableMap.of(
            "q/small_int", OutputVectorSpec.of("q/small_int", OutputVectorDataType.INT32),
            "q/big_int", OutputVectorSpec.of("q/big_int", OutputVectorDataType.INT64),
            "q/flag", OutputVectorSpec.of("q/flag", OutputVectorDataType.BOOL),
            "q/ratio", OutputVectorSpec.of("q/ratio", OutputVectorDataType.FLOAT),
            "q/score", OutputVectorSpec.of("q/score", OutputVectorDataType.DOUBLE),
            "q/label", OutputVectorSpec.of("q/label", OutputVectorDataType.STRING),
            "q/raw", OutputVectorSpec.of("q/raw", OutputVectorDataType.BYTES));

    ImmutableMap<String, TensorProto> tensors =
        readTensors(FederatedComputeCheckpointBuilder.buildCheckpoint(rows, specs, null));

    assertThat(tensors.keySet())
        .containsExactly(
            "q/small_int", "q/big_int", "q/flag", "q/ratio", "q/score", "q/label", "q/raw");

    assertThat(tensors.get("q/small_int").getDtype()).isEqualTo(DataType.DT_INT32);
    ByteBuffer smallInts =
        tensors
            .get("q/small_int")
            .getContent()
            .asReadOnlyByteBuffer()
            .order(ByteOrder.LITTLE_ENDIAN);
    assertThat(smallInts.getInt()).isEqualTo(7);
    assertThat(smallInts.getInt()).isEqualTo(-2);
    assertThat(smallInts.hasRemaining()).isFalse();

    assertThat(tensors.get("q/big_int").getDtype()).isEqualTo(DataType.DT_INT64);
    ByteBuffer bigInts =
        tensors.get("q/big_int").getContent().asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN);
    assertThat(bigInts.getLong()).isEqualTo(3_000_000_000L);
    assertThat(bigInts.getLong()).isEqualTo(-1L);
    assertThat(bigInts.hasRemaining()).isFalse();

    assertThat(tensors.get("q/flag").getDtype()).isEqualTo(DataType.DT_INT32);
    ByteBuffer flags =
        tensors.get("q/flag").getContent().asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN);
    assertThat(flags.getInt()).isEqualTo(1);
    assertThat(flags.getInt()).isEqualTo(0);
    assertThat(flags.hasRemaining()).isFalse();

    assertThat(tensors.get("q/ratio").getDtype()).isEqualTo(DataType.DT_FLOAT);
    ByteBuffer ratios =
        tensors.get("q/ratio").getContent().asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN);
    assertThat(ratios.getFloat()).isEqualTo(0.0f);
    assertThat(ratios.getFloat()).isEqualTo(1.5f);
    assertThat(ratios.hasRemaining()).isFalse();

    assertThat(tensors.get("q/score").getDtype()).isEqualTo(DataType.DT_DOUBLE);
    ByteBuffer scores =
        tensors.get("q/score").getContent().asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN);
    assertThat(scores.getDouble()).isEqualTo(1.0);
    assertThat(scores.getDouble()).isEqualTo(2.25);
    assertThat(scores.hasRemaining()).isFalse();

    assertThat(readStrings(tensors.get("q/label"))).containsExactly("cat", "dog").inOrder();
    assertThat(tensors.get("q/raw").getDtype()).isEqualTo(DataType.DT_STRING);
    CodedInputStream raw = tensors.get("q/raw").getContent().newCodedInput();
    assertThat(raw.readUInt64()).isEqualTo(2);
    assertThat(raw.readUInt64()).isEqualTo(1);
    assertThat(raw.readRawBytes(3)).isEqualTo(new byte[] {1, 2, 3});
  }

  @Test
  public void buildCheckpointFromRows_specTypeMismatch_throws() {
    MatrixCursor intOverflow = new MatrixCursor(new String[] {"n"});
    intOverflow.addRow(new Object[] {(long) Integer.MAX_VALUE + 1L});
    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                intOverflow,
                ImmutableMap.of("q/n", OutputVectorSpec.of("q/n", OutputVectorDataType.INT32)),
                null));

    MatrixCursor stringForInt = new MatrixCursor(new String[] {"n"});
    stringForInt.addRow(new Object[] {"not-an-int"});
    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                stringForInt,
                ImmutableMap.of("q/n", OutputVectorSpec.of("q/n", OutputVectorDataType.INT64)),
                null));

    MatrixCursor stringForDouble = new MatrixCursor(new String[] {"x"});
    stringForDouble.addRow(new Object[] {"not-a-double"});
    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                stringForDouble,
                ImmutableMap.of("q/x", OutputVectorSpec.of("q/x", OutputVectorDataType.DOUBLE)),
                null));

    MatrixCursor intForString = new MatrixCursor(new String[] {"s"});
    intForString.addRow(new Object[] {1L});
    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                intForString,
                ImmutableMap.of("q/s", OutputVectorSpec.of("q/s", OutputVectorDataType.STRING)),
                null));

    MatrixCursor stringForBytes = new MatrixCursor(new String[] {"b"});
    stringForBytes.addRow(new Object[] {"plain-string"});
    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                stringForBytes,
                ImmutableMap.of("q/b", OutputVectorSpec.of("q/b", OutputVectorDataType.BYTES)),
                null));

    MatrixCursor stringForBool = new MatrixCursor(new String[] {"flag"});
    stringForBool.addRow(new Object[] {"true"});
    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                stringForBool,
                ImmutableMap.of("q/flag", OutputVectorSpec.of("q/flag", OutputVectorDataType.BOOL)),
                null));
  }

  @Test
  public void buildCheckpointFromRows_withoutPrivacyId_allowsMissingEventTimeAndPrivacyIdColumn()
      throws Exception {
    MatrixCursor rows = new MatrixCursor(new String[] {"name", "confidential_compute_privacy_id"});
    rows.addRow(new Object[] {"cat", "caller-provided-id"});

    ImmutableMap<String, TensorProto> tensors =
        readTensors(
            FederatedComputeCheckpointBuilder.buildCheckpoint(rows, ImmutableMap.of(), null));

    assertThat(tensors.keySet()).containsExactly("name", "confidential_compute_privacy_id");
    assertThat(readStrings(tensors.get("name"))).containsExactly("cat");
    assertThat(readStrings(tensors.get("confidential_compute_privacy_id")))
        .containsExactly("caller-provided-id");
  }

  @Test
  public void buildCheckpointFromRows_withoutPrivacyId_doesNotValidateEventTimeFormat()
      throws Exception {
    MatrixCursor rows = new MatrixCursor(new String[] {"confidential_compute_event_time"});
    rows.addRow(new Object[] {20261102L});

    ImmutableMap<String, TensorProto> tensors =
        readTensors(
            FederatedComputeCheckpointBuilder.buildCheckpoint(rows, ImmutableMap.of(), null));

    assertThat(tensors.get("confidential_compute_event_time").getDtype())
        .isEqualTo(DataType.DT_INT64);
  }

  @Test
  public void buildCheckpointFromRows_withPrivacyId_writesPrivacyIdTensorFirst() throws Exception {
    MatrixCursor rows = new MatrixCursor(new String[] {"name", "confidential_compute_event_time"});
    rows.addRow(new Object[] {"cat", "2026-11-02T14:03:27Z"});
    rows.addRow(new Object[] {"dog", "2026-11-02T14:03:28Z"});
    ByteString privacyId = ByteString.copyFromUtf8("0123456789abcdef");

    ImmutableMap<String, TensorProto> tensors =
        readTensors(
            FederatedComputeCheckpointBuilder.buildCheckpoint(rows, ImmutableMap.of(), privacyId));

    assertThat(tensors.keySet())
        .containsExactly(
            "confidential_compute_privacy_id", "name", "confidential_compute_event_time")
        .inOrder();
    TensorProto privacyIdTensor = tensors.get("confidential_compute_privacy_id");
    assertThat(privacyIdTensor.getShape().getDimSizesList()).containsExactly(1L);
    assertThat(readStrings(privacyIdTensor)).containsExactly("0123456789abcdef");
  }

  @Test
  public void buildCheckpointFromRows_privacyIdColumnWithPrivacyId_throws() {
    MatrixCursor rows =
        new MatrixCursor(
            new String[] {"confidential_compute_privacy_id", "confidential_compute_event_time"});
    rows.addRow(new Object[] {"id", "2026-11-02T14:03:27Z"});

    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                rows,
                ImmutableMap.of(
                    "q/event_time", OutputVectorSpec.of("q/confidential_compute_event_time")),
                ByteString.copyFromUtf8("0123456789abcdef")));
  }

  @Test
  public void buildCheckpointFromRows_cursorNotAtFirstRow_readsAllRowsAndLeavesCursorOpen()
      throws Exception {
    MatrixCursor rows = new MatrixCursor(new String[] {"name", "confidential_compute_event_time"});
    rows.addRow(new Object[] {"cat", "2026-11-02T14:03:27Z"});
    rows.addRow(new Object[] {"dog", "2026-11-02T14:03:28Z"});
    rows.moveToLast();

    ImmutableMap<String, TensorProto> tensors =
        readTensors(
            FederatedComputeCheckpointBuilder.buildCheckpoint(rows, ImmutableMap.of(), null));

    assertThat(readStrings(tensors.get("name"))).containsExactly("cat", "dog").inOrder();
    assertThat(rows.isClosed()).isFalse();
  }

  @Test
  public void buildCheckpointFromRows_withPrivacyId_acceptedEventTimeFormats() throws Exception {
    ByteString privacyId = ByteString.copyFromUtf8("0123456789abcdef");
    MatrixCursor rows = new MatrixCursor(new String[] {"confidential_compute_event_time"});
    rows.addRow(new Object[] {"2024-01-05T13:05:00+00:00"});
    rows.addRow(new Object[] {"2025-03-05T01:02:03-05:00"});
    rows.addRow(new Object[] {"2024-01-05T13:05:00.123+00:00"});
    rows.addRow(new Object[] {"2025-03-05T01:02:03.123456789-05:00"});
    rows.addRow(new Object[] {"2024-01-05T13:05:00Z"});
    rows.addRow(new Object[] {"2024-01-05T13:05:00.123Z"});
    rows.addRow(new Object[] {"2024-02-29T23:59:59Z"});
    rows.addRow(new Object[] {"2024-01-05T13:05:00Z".getBytes(UTF_8)});

    ImmutableMap<String, TensorProto> tensors =
        readTensors(
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                rows,
                ImmutableMap.of(
                    "q/confidential_compute_event_time",
                    OutputVectorSpec.of(
                        "q/confidential_compute_event_time", OutputVectorDataType.STRING)),
                privacyId));

    assertThat(tensors.get("q/confidential_compute_event_time").getShape().getDimSizesList())
        .containsExactly(8L);
  }

  @Test
  public void buildCheckpointFromRows_withPrivacyId_invalidEventTime_throws() {
    ByteString privacyId = ByteString.copyFromUtf8("0123456789abcdef");
    // The formats ConvertEventTimeToCivilSecond rejects, a leap second, and an integer value.
    for (Object eventTime :
        new Object[] {
          "2024-01-05T13:05:00",
          "2024-01-05 13:05:00+00:00",
          "2024-13-05T13:05:00+00:00",
          "2024-00-05T13:05:00Z",
          "2024-01-00T13:05:00Z",
          "2023-02-29T13:05:00Z",
          "2024-04-31T13:05:00Z",
          "2024-01-05T24:00:00Z",
          "2024-01-05T13:60:00Z",
          "2024-01-05T13:05:61Z",
          "2016-12-31T23:59:60Z",
          "2024-01-05T13:05+00:00",
          "2024-01-05T13:05:00,123+00:00",
          "2024-01-05T13:05:00.123+00",
          "2024-01-05T13:05:00.",
          1704459900000L,
        }) {
      MatrixCursor rows = new MatrixCursor(new String[] {"confidential_compute_event_time"});
      rows.addRow(new Object[] {eventTime});

      PayloadEncodingException e =
          assertThrows(
              String.valueOf(eventTime),
              PayloadEncodingException.class,
              () ->
                  FederatedComputeCheckpointBuilder.buildCheckpoint(
                      rows, ImmutableMap.of(), privacyId));
      // The value is on-device data and must not end up in logs.
      assertThat(e).hasMessageThat().doesNotContain(String.valueOf(eventTime));
      assertThat(e).hasCauseThat().isNull();
    }
  }

  @Test
  public void buildCheckpointFromRows_duplicateColumnNames_throws() {
    MatrixCursor rows =
        new MatrixCursor(new String[] {"name", "name", "confidential_compute_event_time"});
    rows.addRow(new Object[] {"cat", "dog", "2026-11-02T14:03:27Z"});

    PayloadEncodingException e =
        assertThrows(
            PayloadEncodingException.class,
            () -> FederatedComputeCheckpointBuilder.buildCheckpoint(rows, ImmutableMap.of(), null));
    assertThat(e).hasMessageThat().contains("name");
  }

  @Test
  public void buildCheckpointFromRows_withPrivacyId_noEventTimeColumn_throws() {
    MatrixCursor rows = new MatrixCursor(new String[] {"name", "event_time"});
    rows.addRow(new Object[] {"cat", "2026-11-02T14:03:27Z"});

    PayloadEncodingException e =
        assertThrows(
            PayloadEncodingException.class,
            () ->
                FederatedComputeCheckpointBuilder.buildCheckpoint(
                    rows, ImmutableMap.of(), ByteString.copyFromUtf8("0123456789abcdef")));
    assertThat(e).hasMessageThat().contains("confidential_compute_event_time");
  }

  @Test
  public void buildCheckpointFromRows_noRows_throws() {
    MatrixCursor rows = new MatrixCursor(new String[] {"name", "confidential_compute_event_time"});

    PayloadEncodingException e =
        assertThrows(
            PayloadEncodingException.class,
            () -> FederatedComputeCheckpointBuilder.buildCheckpoint(rows, ImmutableMap.of(), null));
    assertThat(e).hasMessageThat().contains("No rows to encode");
  }

  @Test
  public void buildCheckpointFromRows_nullValue_throws() {
    MatrixCursor rows = new MatrixCursor(new String[] {"name", "confidential_compute_event_time"});
    rows.addRow(new Object[] {null, "2026-11-02T14:03:27Z"});

    PayloadEncodingException e =
        assertThrows(
            PayloadEncodingException.class,
            () -> FederatedComputeCheckpointBuilder.buildCheckpoint(rows, ImmutableMap.of(), null));
    assertThat(e).hasMessageThat().contains("name");
  }

  @Test
  public void buildCheckpointFromRows_mixedTypesInColumn_throws() {
    MatrixCursor rows = new MatrixCursor(new String[] {"count", "confidential_compute_event_time"});
    rows.addRow(new Object[] {1L, "2026-11-02T14:03:27Z"});
    rows.addRow(new Object[] {"two", "2026-11-02T14:03:28Z"});

    PayloadEncodingException e =
        assertThrows(
            PayloadEncodingException.class,
            () -> FederatedComputeCheckpointBuilder.buildCheckpoint(rows, ImmutableMap.of(), null));
    assertThat(e).hasMessageThat().contains("count");
  }

  @Test
  public void buildCheckpointFromRows_multiQueryPlan_throws() {
    MatrixCursor rows = new MatrixCursor(new String[] {"fprint"});
    rows.addRow(new Object[] {1L});
    ImmutableMap<String, OutputVectorSpec> specs =
        ImmutableMap.of(
            "open_places/fprint",
                OutputVectorSpec.of("open_places/fprint", OutputVectorDataType.INT64),
            "closed_places/fprint",
                OutputVectorSpec.of("closed_places/fprint", OutputVectorDataType.INT64));

    PayloadEncodingException e =
        assertThrows(
            PayloadEncodingException.class,
            () -> FederatedComputeCheckpointBuilder.buildCheckpoint(rows, specs, null));
    assertThat(e).hasMessageThat().contains("multiple queries");
  }

  @Test
  public void buildCheckpointFromRowsByQuery_multipleQueriesWithDifferentRowCountsAndSharedColumns()
      throws Exception {
    MatrixCursor openPlaces = new MatrixCursor(new String[] {"fprint", "visit_date", "unused"});
    openPlaces.addRow(new Object[] {101L, "2026-11-01", null});
    openPlaces.addRow(new Object[] {202L, "2026-11-02", "ignored"});
    openPlaces.moveToLast();
    MatrixCursor closedPlaces = new MatrixCursor(new String[] {"fprint", "visit_date"});
    closedPlaces.addRow(new Object[] {303L, "2026-11-03"});
    MatrixCursor extraUnused = new MatrixCursor(new String[] {"ignored"});
    extraUnused.addRow(new Object[] {null});

    ImmutableMap<String, OutputVectorSpec> specs =
        ImmutableMap.of(
            "open_places/fprint",
            OutputVectorSpec.of("open_places/fprint", OutputVectorDataType.INT64),
            "open_places/visit_date",
            OutputVectorSpec.of("open_places/visit_date", OutputVectorDataType.STRING),
            "closed_places/fprint",
            OutputVectorSpec.of("closed_places/fprint", OutputVectorDataType.INT64),
            "closed_places/visit_date",
            OutputVectorSpec.of("closed_places/visit_date", OutputVectorDataType.STRING));

    ImmutableMap<String, TensorProto> tensors =
        readTensors(
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                ImmutableMap.of(
                    "open_places", openPlaces,
                    "closed_places", closedPlaces,
                    "extra", extraUnused),
                specs,
                null));

    assertThat(tensors.keySet())
        .containsExactly(
            "open_places/fprint",
            "open_places/visit_date",
            "closed_places/fprint",
            "closed_places/visit_date");
    assertThat(tensors.get("open_places/fprint").getShape().getDimSizesList()).containsExactly(2L);
    ByteBuffer openFprints =
        tensors
            .get("open_places/fprint")
            .getContent()
            .asReadOnlyByteBuffer()
            .order(ByteOrder.LITTLE_ENDIAN);
    assertThat(openFprints.getLong()).isEqualTo(101L);
    assertThat(openFprints.getLong()).isEqualTo(202L);
    assertThat(openFprints.hasRemaining()).isFalse();
    assertThat(readStrings(tensors.get("open_places/visit_date")))
        .containsExactly("2026-11-01", "2026-11-02")
        .inOrder();

    assertThat(tensors.get("closed_places/fprint").getShape().getDimSizesList())
        .containsExactly(1L);
    ByteBuffer closedFprints =
        tensors
            .get("closed_places/fprint")
            .getContent()
            .asReadOnlyByteBuffer()
            .order(ByteOrder.LITTLE_ENDIAN);
    assertThat(closedFprints.getLong()).isEqualTo(303L);
    assertThat(closedFprints.hasRemaining()).isFalse();
    assertThat(readStrings(tensors.get("closed_places/visit_date"))).containsExactly("2026-11-03");
    assertThat(openPlaces.isClosed()).isFalse();
    assertThat(closedPlaces.isClosed()).isFalse();
    assertThat(extraUnused.isClosed()).isFalse();
  }

  @Test
  public void buildCheckpointFromRowsByQuery_emptyQueryEmitsZeroLengthTypedTensors()
      throws Exception {
    MatrixCursor nonEmpty = new MatrixCursor(new String[] {"count"});
    nonEmpty.addRow(new Object[] {5L});
    MatrixCursor empty =
        new MatrixCursor(new String[] {"i32", "i64", "flag", "f32", "f64", "str", "raw"});

    ImmutableMap<String, OutputVectorSpec> specs =
        ImmutableMap.of(
            "q1/count", OutputVectorSpec.of("q1/count", OutputVectorDataType.INT64),
            "q2/i32", OutputVectorSpec.of("q2/i32", OutputVectorDataType.INT32),
            "q2/i64", OutputVectorSpec.of("q2/i64", OutputVectorDataType.INT64),
            "q2/flag", OutputVectorSpec.of("q2/flag", OutputVectorDataType.BOOL),
            "q2/f32", OutputVectorSpec.of("q2/f32", OutputVectorDataType.FLOAT),
            "q2/f64", OutputVectorSpec.of("q2/f64", OutputVectorDataType.DOUBLE),
            "q2/str", OutputVectorSpec.of("q2/str", OutputVectorDataType.STRING),
            "q2/raw", OutputVectorSpec.of("q2/raw", OutputVectorDataType.BYTES));

    ImmutableMap<String, TensorProto> tensors =
        readTensors(
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                ImmutableMap.of("q1", nonEmpty, "q2", empty), specs, null));

    assertThat(tensors.get("q1/count").getShape().getDimSizesList()).containsExactly(1L);
    ImmutableMap<String, DataType> expectedEmptyTypes =
        ImmutableMap.of(
            "q2/i32", DataType.DT_INT32,
            "q2/i64", DataType.DT_INT64,
            "q2/flag", DataType.DT_INT32,
            "q2/f32", DataType.DT_FLOAT,
            "q2/f64", DataType.DT_DOUBLE,
            "q2/str", DataType.DT_STRING,
            "q2/raw", DataType.DT_STRING);
    for (Map.Entry<String, DataType> entry : expectedEmptyTypes.entrySet()) {
      TensorProto tensor = tensors.get(entry.getKey());
      assertThat(tensor.getDtype()).isEqualTo(entry.getValue());
      assertThat(tensor.getShape().getDimSizesList()).containsExactly(0L);
      assertThat(tensor.getContent()).isEqualTo(ByteString.EMPTY);
    }
  }

  @Test
  public void buildCheckpointFromRowsByQuery_emptyQueryWithUnspecifiedType_throws() {
    MatrixCursor nonEmpty = new MatrixCursor(new String[] {"count"});
    nonEmpty.addRow(new Object[] {5L});
    MatrixCursor empty = new MatrixCursor(new String[] {"count"});

    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                ImmutableMap.of("q1", nonEmpty, "q2", empty),
                ImmutableMap.of(
                    "q1/count", OutputVectorSpec.of("q1/count", OutputVectorDataType.INT64),
                    "q2/count", OutputVectorSpec.of("q2/count", OutputVectorDataType.UNSPECIFIED)),
                null));

    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                ImmutableMap.of("q1", nonEmpty, "q2", empty), ImmutableMap.of(), null));
  }

  @Test
  public void buildCheckpointFromRowsByQuery_emptyOutputVectorSpecs_prefixesWithQueryName()
      throws Exception {
    MatrixCursor q1 = new MatrixCursor(new String[] {"name"});
    q1.addRow(new Object[] {"cat"});
    MatrixCursor q2 = new MatrixCursor(new String[] {"name", "confidential_compute_privacy_id"});
    q2.addRow(new Object[] {"dog", "caller-id"});

    ImmutableMap<String, TensorProto> tensors =
        readTensors(
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                ImmutableMap.of("q1", q1, "q2", q2), ImmutableMap.of(), null));

    assertThat(tensors.keySet())
        .containsExactly("q1/name", "q2/name", "q2/confidential_compute_privacy_id");
    assertThat(readStrings(tensors.get("q1/name"))).containsExactly("cat");
    assertThat(readStrings(tensors.get("q2/name"))).containsExactly("dog");
    assertThat(readStrings(tensors.get("q2/confidential_compute_privacy_id")))
        .containsExactly("caller-id");
  }

  @Test
  public void buildCheckpointFromRowsByQuery_withPrivacyId_validatesEveryQueryAndWritesPrivacyId()
      throws Exception {
    MatrixCursor q1 = new MatrixCursor(new String[] {"v", "confidential_compute_event_time"});
    q1.addRow(new Object[] {"a", "2026-11-02T14:03:27Z"});
    MatrixCursor q2 = new MatrixCursor(new String[] {"v", "confidential_compute_event_time"});
    ByteString privacyId = ByteString.copyFromUtf8("0123456789abcdef");
    ImmutableMap<String, OutputVectorSpec> specs =
        ImmutableMap.of(
            "q1/v", OutputVectorSpec.of("q1/v", OutputVectorDataType.STRING),
            "q1/confidential_compute_event_time",
                OutputVectorSpec.of(
                    "q1/confidential_compute_event_time", OutputVectorDataType.STRING),
            "q2/v", OutputVectorSpec.of("q2/v", OutputVectorDataType.STRING),
            "q2/confidential_compute_event_time",
                OutputVectorSpec.of(
                    "q2/confidential_compute_event_time", OutputVectorDataType.STRING));

    ImmutableMap<String, TensorProto> tensors =
        readTensors(
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                ImmutableMap.of("q1", q1, "q2", q2), specs, privacyId));

    assertThat(tensors.keySet())
        .containsExactly(
            "confidential_compute_privacy_id",
            "q1/v",
            "q1/confidential_compute_event_time",
            "q2/v",
            "q2/confidential_compute_event_time")
        .inOrder();
    assertThat(readStrings(tensors.get("confidential_compute_privacy_id")))
        .containsExactly("0123456789abcdef");
    assertThat(tensors.get("q2/v").getShape().getDimSizesList()).containsExactly(0L);
  }

  @Test
  public void
      buildCheckpointFromRowsByQuery_withPrivacyId_rejectsMissingOrInvalidEventTimeOrPrivacyIdCol() {
    ByteString privacyId = ByteString.copyFromUtf8("0123456789abcdef");

    MatrixCursor q1Valid = new MatrixCursor(new String[] {"confidential_compute_event_time"});
    q1Valid.addRow(new Object[] {"2026-11-02T14:03:27Z"});
    MatrixCursor q2NoEventTime = new MatrixCursor(new String[] {"v"});
    q2NoEventTime.addRow(new Object[] {"x"});
    PayloadEncodingException missing =
        assertThrows(
            PayloadEncodingException.class,
            () ->
                FederatedComputeCheckpointBuilder.buildCheckpoint(
                    ImmutableMap.of("q1", q1Valid, "q2", q2NoEventTime),
                    ImmutableMap.of(),
                    privacyId));
    assertThat(missing).hasMessageThat().contains("confidential_compute_event_time");

    MatrixCursor q2BadEventTime =
        new MatrixCursor(new String[] {"confidential_compute_event_time"});
    q2BadEventTime.addRow(new Object[] {"not-a-timestamp"});
    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                ImmutableMap.of("q1", q1Valid, "q2", q2BadEventTime),
                ImmutableMap.of(),
                privacyId));

    MatrixCursor q2HasPrivacyId =
        new MatrixCursor(
            new String[] {"confidential_compute_event_time", "confidential_compute_privacy_id"});
    q2HasPrivacyId.addRow(new Object[] {"2026-11-02T14:03:27Z", "id"});
    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                ImmutableMap.of("q1", q1Valid, "q2", q2HasPrivacyId),
                ImmutableMap.of(),
                privacyId));
  }

  @Test
  public void buildCheckpointFromRowsByQuery_invalidInputs_throws() {
    assertThrows(
        NullPointerException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                (Map<String, Cursor>) null, ImmutableMap.of(), null));
    MatrixCursor rows = new MatrixCursor(new String[] {"a"});
    rows.addRow(new Object[] {1L});
    assertThrows(
        NullPointerException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                ImmutableMap.<String, Cursor>of(), null, null));
    Map<String, Cursor> mapWithNullKey = new HashMap<>();
    mapWithNullKey.put(null, rows);
    assertThrows(
        NullPointerException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                mapWithNullKey, ImmutableMap.of(), null));
    Map<String, Cursor> mapWithNullValue = new HashMap<>();
    mapWithNullValue.put("q1", null);
    assertThrows(
        NullPointerException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                mapWithNullValue, ImmutableMap.of(), null));

    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                ImmutableMap.<String, Cursor>of(), ImmutableMap.of(), null));

    MatrixCursor empty1 = new MatrixCursor(new String[] {"a"});
    MatrixCursor empty2 = new MatrixCursor(new String[] {"b"});
    PayloadEncodingException allEmpty =
        assertThrows(
            PayloadEncodingException.class,
            () ->
                FederatedComputeCheckpointBuilder.buildCheckpoint(
                    ImmutableMap.of("q1", empty1, "q2", empty2), ImmutableMap.of(), null));
    assertThat(allEmpty).hasMessageThat().contains("No rows to encode");

    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                ImmutableMap.of("", rows), ImmutableMap.of(), null));
    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                ImmutableMap.of("a/b", rows), ImmutableMap.of(), null));

    // Missing query in map.
    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                ImmutableMap.of("q1", rows),
                ImmutableMap.of(
                    "q1/a", OutputVectorSpec.of("q1/a", OutputVectorDataType.INT64),
                    "q2/a", OutputVectorSpec.of("q2/a", OutputVectorDataType.INT64)),
                null));

    // Missing column in query.
    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                ImmutableMap.of("q1", rows),
                ImmutableMap.of("q1/missing", OutputVectorSpec.of("q1/missing")),
                null));

    // Unprefixed output vector spec in multi-query map mode.
    assertThrows(
        PayloadEncodingException.class,
        () ->
            FederatedComputeCheckpointBuilder.buildCheckpoint(
                ImmutableMap.of("q1", rows), ImmutableMap.of("a", OutputVectorSpec.of("a")), null));
  }

  /** Decodes a {@code DT_STRING} tensor's content: all varint64 lengths, then all values. */
  private static ImmutableList<String> readStrings(TensorProto tensor) throws Exception {
    assertThat(tensor.getDtype()).isEqualTo(DataType.DT_STRING);
    int count = (int) tensor.getShape().getDimSizes(0);
    CodedInputStream cis = tensor.getContent().newCodedInput();
    int[] sizes = new int[count];
    for (int i = 0; i < count; i++) {
      sizes[i] = (int) cis.readUInt64();
    }
    ImmutableList.Builder<String> values = ImmutableList.builder();
    for (int size : sizes) {
      values.add(new String(cis.readRawBytes(size), UTF_8));
    }
    assertThat(cis.isAtEnd()).isTrue();
    return values.build();
  }

  /** Parses an FCv1 checkpoint into its tensors, keyed by name, in order. */
  private static ImmutableMap<String, TensorProto> readTensors(ByteString checkpoint)
      throws Exception {
    byte[] bytes = checkpoint.toByteArray();
    assertThat(Arrays.copyOf(bytes, expectedHeader.length)).isEqualTo(expectedHeader);
    CodedInputStream cis =
        CodedInputStream.newInstance(
            new ByteArrayInputStream(
                bytes, expectedHeader.length, bytes.length - expectedHeader.length - 4));
    ImmutableMap.Builder<String, TensorProto> tensors = ImmutableMap.builder();
    while (!cis.isAtEnd()) {
      String name = new String(cis.readRawBytes((int) cis.readUInt64()), UTF_8);
      tensors.put(
          name,
          TensorProto.parseFrom(
              cis.readRawBytes((int) cis.readUInt64()), ExtensionRegistryLite.getEmptyRegistry()));
    }
    return tensors.buildOrThrow();
  }
}
