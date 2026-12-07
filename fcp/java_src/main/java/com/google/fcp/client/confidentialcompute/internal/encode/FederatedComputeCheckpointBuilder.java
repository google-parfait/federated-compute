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

import static java.nio.charset.StandardCharsets.UTF_8;

import android.database.Cursor;
import androidx.annotation.Nullable;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.Maps;
import com.google.fcp.client.confidentialcompute.LegacyFcpCompat.OutputVectorDataType;
import com.google.fcp.client.confidentialcompute.LegacyFcpCompat.OutputVectorSpec;
import com.google.fcp.client.confidentialcompute.PayloadEncodingException;
import com.google.fcp.client.confidentialcompute.TimestampedInput;
import com.google.protobuf.ByteString;
import com.google.protobuf.CodedOutputStream;
import tensorflow_federated.aggregation.Tensor.DataType;
import tensorflow_federated.aggregation.Tensor.TensorProto;
import tensorflow_federated.aggregation.Tensor.TensorShapeProto;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.time.OffsetDateTime;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.regex.Pattern;

/**
 * Serializes {@link TimestampedInput} instances or query result rows into the Federated Compute
 * Checkpoint (FCv1) format.
 *
 * <p>Mirrors {@code FederatedComputeCheckpointBuilder} in {@code
 * tensorflow_federated/cc/core/impl/aggregation/protocol/federated_compute_checkpoint_builder.cc}.
 */
final class FederatedComputeCheckpointBuilder {

  static final String ENTRIES_KEY = "entry";

  static final String EVENT_TIME_FEATURE_NAME = "confidential_compute_event_time";

  static final String PRIVACY_ID_COLUMN_NAME = "confidential_compute_privacy_id";

  private static final ByteString HEADER = ByteString.copyFromUtf8("FCv1");
  private static final ByteString FOOTER = ByteString.copyFrom(new byte[4]);
  private static final TensorShapeProto EMPTY_SHAPE =
      TensorShapeProto.newBuilder().addDimSizes(0).build();

  /**
   * The event time format {@code ConvertEventTimeToCivilSecond} in {@code
   * fcp/confidentialcompute/time_window_utilities.cc} accepts: {@code
   * YYYY-MM-DDTHH:MM:SS[.fff](Z|[+-]HH:MM)}.
   */
  private static final Pattern EVENT_TIME_PATTERN =
      Pattern.compile("\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}(\\.\\d+)?(Z|[+-]\\d{2}:\\d{2})");

  private FederatedComputeCheckpointBuilder() {}

  /**
   * Serializes {@code inputs} into an FCv1 checkpoint: the {@code "FCv1"} header, one {@code
   * DT_STRING} tensor record for the entries and one for the event times, and a 4-byte zero footer.
   *
   * <p>The tensors are named after the plan's output vectors, as {@code ExampleQueryPlanEngine}
   * does for PrivateLogger results in {@code fcp/client/engine/example_query_plan_engine.cc}: each
   * output vector whose vector name is {@link #ENTRIES_KEY} or {@link #EVENT_TIME_FEATURE_NAME}, or
   * ends in {@code /} followed by one of them, gets that column under its output name (for example
   * {@code upload_query/entry}). If {@code outputVectorNames} is empty the bare column names are
   * used.
   *
   * @param outputVectorSpecs the plan's output vectors, keyed by output name; see {@link
   *     com.google.fcp.client.confidentialcompute.LegacyFcpCompat#outputVectorSpecs()}
   * @throws PayloadEncodingException if an output vector matches neither column
   */
  static ByteString buildCheckpoint(
      List<? extends TimestampedInput> inputs, Map<String, OutputVectorSpec> outputVectorSpecs)
      throws IOException, PayloadEncodingException {
    return buildCheckpoint(inputs, outputVectorSpecs, /* privacyId= */ null);
  }

  /**
   * Like {@link #buildCheckpoint(List, Map)}, and when {@code privacyId} is non-null adds a bare
   * single-element {@code DT_STRING} tensor named {@value #PRIVACY_ID_COLUMN_NAME} with shape
   * {@code [1]}, matching {@code CreateOrUpdateCheckpointBuilders} in {@code
   * fcp/client/engine/example_query_plan_engine.cc}.
   */
  static ByteString buildCheckpoint(
      List<? extends TimestampedInput> inputs,
      Map<String, OutputVectorSpec> outputVectorSpecs,
      @Nullable ByteString privacyId)
      throws IOException, PayloadEncodingException {
    Objects.requireNonNull(inputs);
    Objects.requireNonNull(outputVectorSpecs);

    int count = inputs.size();
    TensorShapeProto shape = TensorShapeProto.newBuilder().addDimSizes(count).build();

    List<ByteString> entries = new ArrayList<>(count);
    List<ByteString> eventTimes = new ArrayList<>(count);
    for (TimestampedInput input : inputs) {
      Objects.requireNonNull(input);
      entries.add(Objects.requireNonNull(input.value()));
      eventTimes.add(ByteString.copyFromUtf8(Objects.requireNonNull(input.timestamp())));
    }
    ImmutableMap<String, TensorProto> columns =
        ImmutableMap.of(
            ENTRIES_KEY, createStringTensor(shape, entries),
            EVENT_TIME_FEATURE_NAME, createStringTensor(shape, eventTimes));
    entries.clear();
    eventTimes.clear();
    ImmutableMap<String, TensorProto> namedTensors = nameTensors(columns, outputVectorSpecs);
    return writeNamedTensors(namedTensors, privacyId);
  }

  /**
   * Serializes the rows of {@code rows} into an FCv1 checkpoint with one tensor per column, named
   * and typed after {@code outputVectorSpecs} and with the privacy ID tensor as in {@link
   * #buildCheckpoint(List, Map, ByteString)}.
   *
   * <p>When an output vector spec declares a {@link OutputVectorDataType} other than {@link
   * OutputVectorDataType#UNSPECIFIED}, that type determines the tensor's {@link DataType} ({@code
   * INT32} and {@code BOOL} to {@code DT_INT32}, {@code INT64} to {@code DT_INT64}, {@code FLOAT}
   * to {@code DT_FLOAT}, {@code DOUBLE} to {@code DT_DOUBLE}, {@code STRING} and {@code BYTES} to
   * {@code DT_STRING}). Otherwise the type comes from the first row's cursor type (integer to
   * {@code DT_INT64}, float to {@code DT_DOUBLE}, string and blob to {@code DT_STRING}).
   *
   * <p>When {@code privacyId} is non-null, {@value #EVENT_TIME_FEATURE_NAME} is required and every
   * row must hold a string in the format {@code ConvertEventTimeToCivilSecond} in {@code
   * fcp/confidentialcompute/time_window_utilities.cc} accepts, and a {@value
   * #PRIVACY_ID_COLUMN_NAME} column is rejected. When {@code privacyId} is null, neither rule
   * applies and any {@value #PRIVACY_ID_COLUMN_NAME} column in {@code rows} is encoded like any
   * other column. Reads {@code rows} from the first row to the last and leaves it open.
   *
   * @throws PayloadEncodingException if {@code rows} is empty, has two columns with the same name,
   *     is missing a valid event time column or carries a {@value #PRIVACY_ID_COLUMN_NAME} column
   *     while {@code privacyId} is set, holds a null value or a type mismatch, or has an output
   *     vector matching no column
   */
  static ByteString buildCheckpoint(
      Cursor rows, Map<String, OutputVectorSpec> outputVectorSpecs, @Nullable ByteString privacyId)
      throws IOException, PayloadEncodingException {
    Objects.requireNonNull(outputVectorSpecs);

    @Nullable Integer eventTimeIndex = null;
    if (privacyId != null) {
      int found = rows.getColumnIndex(EVENT_TIME_FEATURE_NAME);
      if (found < 0) {
        throw new PayloadEncodingException(
            "Query result has no " + EVENT_TIME_FEATURE_NAME + " column");
      }
      eventTimeIndex = found;
    }
    if (!rows.moveToFirst()) {
      throw new PayloadEncodingException("No rows to encode");
    }
    Map<String, Integer> columnIndices = extractColumnIndices(rows);
    if (privacyId != null
        && (columnIndices.containsKey(PRIVACY_ID_COLUMN_NAME)
            || outputVectorSpecs.containsKey(PRIVACY_ID_COLUMN_NAME))) {
      // SplitResultsByPrivacyId in fcp/client/engine/privacy_id_utils.cc also rejects a query
      // result that already has the column.
      throw new PayloadEncodingException(
          "Column or plan output vector cannot use reserved privacy ID name: "
              + PRIVACY_ID_COLUMN_NAME);
    }

    List<Column> columns = resolveColumns(columnIndices, outputVectorSpecs);
    ImmutableMap.Builder<String, TensorProto> namedTensors = ImmutableMap.builder();
    boolean unused = readCursorTensors(rows, columns, eventTimeIndex, namedTensors);
    return writeNamedTensors(namedTensors.buildOrThrow(), privacyId);
  }

  /**
   * Like {@link #buildCheckpoint(Cursor, Map, ByteString)}, but encodes the results of one or more
   * queries keyed by query name into a single checkpoint.
   *
   * <p>When {@code outputVectorSpecs} is non-empty, each output vector's vector name must have the
   * form {@code <queryName>/<columnName>} and match a cursor and column in {@code rowsByQuery}.
   * When {@code outputVectorSpecs} is empty, every column is written as {@code
   * <queryName>/<columnName>} with its type inferred from the first row. Individual cursors may
   * have zero rows as long as at least one cursor has rows; zero-row cursors emit shape-{@code [0]}
   * tensors typed from {@code outputVectorSpecs} and fail if any selected column has an unspecified
   * type. Reads each cursor from the first row to the last and leaves every cursor open.
   */
  static ByteString buildCheckpoint(
      Map<String, ? extends Cursor> rowsByQuery,
      Map<String, OutputVectorSpec> outputVectorSpecs,
      @Nullable ByteString privacyId)
      throws IOException, PayloadEncodingException {
    Objects.requireNonNull(outputVectorSpecs);

    if (rowsByQuery.isEmpty()) {
      throw new PayloadEncodingException("No rows to encode");
    }
    if (privacyId != null && outputVectorSpecs.containsKey(PRIVACY_ID_COLUMN_NAME)) {
      throw new PayloadEncodingException(
          "Column or plan output vector cannot use reserved privacy ID name: "
              + PRIVACY_ID_COLUMN_NAME);
    }

    Map<String, Map<String, Integer>> columnIndicesByQuery =
        Maps.newLinkedHashMapWithExpectedSize(rowsByQuery.size());
    Map<String, Integer> eventTimeIndices =
        Maps.newLinkedHashMapWithExpectedSize(rowsByQuery.size());
    boolean anyRows = false;
    for (Map.Entry<String, ? extends Cursor> entry : rowsByQuery.entrySet()) {
      String queryName = entry.getKey();
      Cursor rows = entry.getValue();
      if (queryName.isEmpty() || queryName.indexOf('/') >= 0) {
        throw new PayloadEncodingException("Invalid query name: " + queryName);
      }
      Map<String, Integer> columnIndices = extractColumnIndices(rows);
      if (privacyId != null) {
        Integer found = columnIndices.get(EVENT_TIME_FEATURE_NAME);
        if (found == null) {
          throw new PayloadEncodingException(
              "Query " + queryName + " result has no " + EVENT_TIME_FEATURE_NAME + " column");
        }
        if (columnIndices.containsKey(PRIVACY_ID_COLUMN_NAME)) {
          throw new PayloadEncodingException(
              "Column or plan output vector cannot use reserved privacy ID name: "
                  + PRIVACY_ID_COLUMN_NAME);
        }
        eventTimeIndices.put(queryName, found);
      }
      columnIndicesByQuery.put(queryName, columnIndices);
      if (rows.getCount() > 0) {
        anyRows = true;
      }
    }
    if (!anyRows) {
      throw new PayloadEncodingException("No rows to encode");
    }

    Map<String, List<Column>> columnsByQuery =
        resolveMultiQueryColumns(columnIndicesByQuery, outputVectorSpecs);
    ImmutableMap.Builder<String, TensorProto> namedTensors = ImmutableMap.builder();
    boolean readAnyRow = false;
    for (Map.Entry<String, ? extends Cursor> entry : rowsByQuery.entrySet()) {
      String queryName = entry.getKey();
      Cursor rows = entry.getValue();
      List<Column> columns = columnsByQuery.get(queryName);
      @Nullable Integer eventTimeIndex = eventTimeIndices.get(queryName);
      if (columns.isEmpty() && eventTimeIndex == null) {
        continue;
      }
      readAnyRow |= readCursorTensors(rows, columns, eventTimeIndex, namedTensors);
    }
    if (!readAnyRow) {
      throw new PayloadEncodingException("No rows to encode");
    }
    return writeNamedTensors(namedTensors.buildOrThrow(), privacyId);
  }

  private static Map<String, Integer> extractColumnIndices(Cursor rows)
      throws PayloadEncodingException {
    String[] columnNames = rows.getColumnNames();
    Map<String, Integer> columnIndices = Maps.newLinkedHashMapWithExpectedSize(columnNames.length);
    for (int i = 0; i < columnNames.length; i++) {
      // SQLite allows duplicate result column names, such as SELECT a, a.
      if (columnIndices.put(columnNames[i], i) != null) {
        throw new PayloadEncodingException("Query result has two columns named " + columnNames[i]);
      }
    }
    return columnIndices;
  }

  /**
   * Reads {@code rows} into {@code columns}, appends one tensor per column to {@code namedTensors},
   * and clears {@code columns}. Returns {@code true} if {@code rows} had at least one row.
   */
  private static boolean readCursorTensors(
      Cursor rows,
      List<Column> columns,
      @Nullable Integer eventTimeIndex,
      ImmutableMap.Builder<String, TensorProto> namedTensors)
      throws IOException, PayloadEncodingException {
    if (!rows.moveToFirst()) {
      for (int i = 0; i < columns.size(); i++) {
        Column column = columns.get(i);
        if (column.specType == OutputVectorDataType.UNSPECIFIED) {
          throw new PayloadEncodingException(
              "Cannot infer type of column " + column.outputName + " from an empty query result");
        }
        namedTensors.put(column.outputName, column.toTensor(EMPTY_SHAPE));
      }
      columns.clear();
      return false;
    }
    int rowCount = 0;
    do {
      rowCount++;
      if (eventTimeIndex != null) {
        checkEventTime(rows, eventTimeIndex);
      }
      for (int i = 0; i < columns.size(); i++) {
        columns.get(i).add(rows);
      }
    } while (rows.moveToNext());

    TensorShapeProto shape = TensorShapeProto.newBuilder().addDimSizes(rowCount).build();
    for (int i = 0; i < columns.size(); i++) {
      Column column = columns.get(i);
      namedTensors.put(column.outputName, column.toTensor(shape));
    }
    columns.clear();
    return true;
  }

  /**
   * Builds the list of {@link Column}s to read from a single cursor. When {@code outputVectorSpecs}
   * is empty, every cursor column keeps its own name with an unspecified data type; otherwise only
   * columns matched by an output vector are read, under the output vector's name and data type.
   */
  private static List<Column> resolveColumns(
      Map<String, Integer> columnIndices, Map<String, OutputVectorSpec> outputVectorSpecs)
      throws PayloadEncodingException {
    if (outputVectorSpecs.isEmpty()) {
      List<Column> columns = new ArrayList<>(columnIndices.size());
      for (Map.Entry<String, Integer> entry : columnIndices.entrySet()) {
        columns.add(new Column(entry.getKey(), entry.getValue(), OutputVectorDataType.UNSPECIFIED));
      }
      return columns;
    }
    String seenQueryPrefix = null;
    List<Column> columns = new ArrayList<>(outputVectorSpecs.size());
    for (Map.Entry<String, OutputVectorSpec> outputVector : outputVectorSpecs.entrySet()) {
      OutputVectorSpec spec = outputVector.getValue();
      int slash = spec.vectorName().indexOf('/');
      if (slash > 0) {
        String queryPrefix = spec.vectorName().substring(0, slash);
        if (seenQueryPrefix == null) {
          seenQueryPrefix = queryPrefix;
        } else if (!seenQueryPrefix.equals(queryPrefix)) {
          throw new PayloadEncodingException(
              "Plan has multiple queries; pass a map of cursors keyed by query name");
        }
      }
      Integer matchedIndex = null;
      for (Map.Entry<String, Integer> candidate : columnIndices.entrySet()) {
        if (spec.vectorName().equals(candidate.getKey())
            || spec.vectorName().endsWith("/" + candidate.getKey())) {
          matchedIndex = candidate.getValue();
          break;
        }
      }
      if (matchedIndex == null) {
        throw new PayloadEncodingException(
            "Plan output vector " + spec.vectorName() + " matches no column");
      }
      columns.add(new Column(outputVector.getKey(), matchedIndex, spec.dataType()));
    }
    return columns;
  }

  /**
   * Builds the per-query {@link Column} lists to read from {@code columnIndicesByQuery}. When
   * {@code outputVectorSpecs} is empty, every column is kept as {@code <queryName>/<columnName>}
   * with an unspecified data type; otherwise each output vector must name {@code
   * <queryName>/<columnName>} for a query and column present in {@code columnIndicesByQuery}.
   */
  private static Map<String, List<Column>> resolveMultiQueryColumns(
      Map<String, Map<String, Integer>> columnIndicesByQuery,
      Map<String, OutputVectorSpec> outputVectorSpecs)
      throws PayloadEncodingException {
    Map<String, List<Column>> columnsByQuery =
        Maps.newLinkedHashMapWithExpectedSize(columnIndicesByQuery.size());
    if (outputVectorSpecs.isEmpty()) {
      for (Map.Entry<String, Map<String, Integer>> queryEntry : columnIndicesByQuery.entrySet()) {
        String queryName = queryEntry.getKey();
        Map<String, Integer> columnIndices = queryEntry.getValue();
        List<Column> columns = new ArrayList<>(columnIndices.size());
        for (Map.Entry<String, Integer> colEntry : columnIndices.entrySet()) {
          columns.add(
              new Column(
                  queryName + "/" + colEntry.getKey(),
                  colEntry.getValue(),
                  OutputVectorDataType.UNSPECIFIED));
        }
        columnsByQuery.put(queryName, columns);
      }
      return columnsByQuery;
    }
    for (String queryName : columnIndicesByQuery.keySet()) {
      columnsByQuery.put(queryName, new ArrayList<>());
    }
    for (Map.Entry<String, OutputVectorSpec> outputVector : outputVectorSpecs.entrySet()) {
      OutputVectorSpec spec = outputVector.getValue();
      String vectorName = spec.vectorName();
      int slash = vectorName.indexOf('/');
      if (slash <= 0 || slash == vectorName.length() - 1) {
        throw new PayloadEncodingException(
            "Plan output vector " + vectorName + " matches no query");
      }
      String queryName = vectorName.substring(0, slash);
      String columnName = vectorName.substring(slash + 1);
      Map<String, Integer> columnIndices = columnIndicesByQuery.get(queryName);
      if (columnIndices == null) {
        throw new PayloadEncodingException(
            "Plan output vector " + vectorName + " matches no query");
      }
      Integer columnIndex = columnIndices.get(columnName);
      if (columnIndex == null) {
        throw new PayloadEncodingException(
            "Plan output vector " + vectorName + " matches no column");
      }
      columnsByQuery
          .get(queryName)
          .add(new Column(outputVector.getKey(), columnIndex, spec.dataType()));
    }
    return columnsByQuery;
  }

  /**
   * Throws unless the event time at the cursor's row is a string (or UTF-8 blob, as ExampleStore
   * inputs are stored in SQLite) that {@code ConvertEventTimeToCivilSecond} accepts: it matches
   * {@link #EVENT_TIME_PATTERN} and is a valid date and time. Unlike absl, this rejects a leap
   * second (second 60).
   */
  @SuppressWarnings("UnusedException")
  private static void checkEventTime(Cursor rows, int eventTimeIndex)
      throws PayloadEncodingException {
    int type = rows.getType(eventTimeIndex);
    String eventTime;
    if (type == Cursor.FIELD_TYPE_STRING) {
      eventTime = rows.getString(eventTimeIndex);
    } else if (type == Cursor.FIELD_TYPE_BLOB) {
      eventTime = new String(rows.getBlob(eventTimeIndex), UTF_8);
    } else {
      throw new PayloadEncodingException(EVENT_TIME_FEATURE_NAME + " must hold strings");
    }
    // The messages leave out the value: it is on-device data, and encode errors are logged.
    if (!EVENT_TIME_PATTERN.matcher(eventTime).matches()) {
      throw new PayloadEncodingException("Invalid " + EVENT_TIME_FEATURE_NAME + " format");
    }
    // The pattern does not check field ranges, such as month 13 or February 30.
    try {
      var unused = OffsetDateTime.parse(eventTime);
    } catch (DateTimeParseException e) {
      // Not chained: the parse exception's message holds the value.
      throw new PayloadEncodingException("Invalid " + EVENT_TIME_FEATURE_NAME + " range");
    }
  }

  /**
   * Adds the privacy ID tensor if {@code privacyId} is set, and writes the header, one record per
   * tensor, and the footer.
   */
  private static ByteString writeNamedTensors(
      ImmutableMap<String, TensorProto> namedTensors, @Nullable ByteString privacyId)
      throws IOException, PayloadEncodingException {
    if (privacyId != null) {
      if (namedTensors.containsKey(PRIVACY_ID_COLUMN_NAME)) {
        throw new PayloadEncodingException(
            "Column or plan output vector cannot use reserved privacy ID name: "
                + PRIVACY_ID_COLUMN_NAME);
      }
      TensorShapeProto privacyIdShape = TensorShapeProto.newBuilder().addDimSizes(1).build();
      namedTensors =
          ImmutableMap.<String, TensorProto>builder()
              .put(
                  PRIVACY_ID_COLUMN_NAME,
                  createStringTensor(privacyIdShape, ImmutableList.of(privacyId)))
              .putAll(namedTensors)
              .buildOrThrow();
    }

    int totalSize = HEADER.size() + FOOTER.size();
    for (Map.Entry<String, TensorProto> tensor : namedTensors.entrySet()) {
      totalSize += CodedOutputStream.computeStringSizeNoTag(tensor.getKey());
      int tensorSize = tensor.getValue().getSerializedSize();
      totalSize += CodedOutputStream.computeUInt64SizeNoTag(tensorSize);
      totalSize += tensorSize;
    }

    ByteString.Output bos = ByteString.newOutput(totalSize);
    CodedOutputStream cos = CodedOutputStream.newInstance(bos);
    cos.writeRawBytes(HEADER);
    for (Map.Entry<String, TensorProto> tensor : namedTensors.entrySet()) {
      // varint64(name length) || name || varint64(tensor size) || tensor, matching
      // FederatedComputeCheckpointBuilder::Add in the C++ client. writeStringNoTag writes a
      // varint32 length, which encodes a non-negative length the same way as varint64.
      cos.writeStringNoTag(tensor.getKey());
      cos.writeUInt64NoTag(tensor.getValue().getSerializedSize());
      tensor.getValue().writeTo(cos);
    }
    cos.writeRawBytes(FOOTER);
    cos.flush();

    return bos.toByteString();
  }

  /**
   * Returns the tensors to write, keyed by tensor name. Without output vectors the columns keep
   * their own names. Otherwise each output vector takes the column its vector name matches, and a
   * column that no output vector asks for is dropped, as in C++.
   */
  private static ImmutableMap<String, TensorProto> nameTensors(
      ImmutableMap<String, TensorProto> columns, Map<String, OutputVectorSpec> outputVectorSpecs)
      throws PayloadEncodingException {
    if (outputVectorSpecs.isEmpty()) {
      return columns;
    }
    ImmutableMap.Builder<String, TensorProto> named = ImmutableMap.builder();
    for (Map.Entry<String, OutputVectorSpec> outputVector : outputVectorSpecs.entrySet()) {
      String vectorName = outputVector.getValue().vectorName();
      TensorProto column = null;
      for (Map.Entry<String, TensorProto> candidate : columns.entrySet()) {
        if (vectorName.equals(candidate.getKey())
            || vectorName.endsWith("/" + candidate.getKey())) {
          column = candidate.getValue();
          break;
        }
      }
      if (column == null) {
        throw new PayloadEncodingException(
            "Plan output vector " + vectorName + " matches no column");
      }
      named.put(outputVector.getKey(), column);
    }
    return named.buildOrThrow();
  }

  /**
   * Encodes a 1-D {@code DT_STRING} {@link TensorProto} in TFF aggregation format (all varint64
   * byte lengths followed by all raw string payloads, matching {@code StringDataAdapter} in {@code
   * tensorflow_federated/cc/core/impl/aggregation/core/tensor.cc}).
   */
  private static TensorProto createStringTensor(TensorShapeProto shape, List<ByteString> values)
      throws IOException {
    int contentSize = 0;
    for (ByteString value : values) {
      contentSize += CodedOutputStream.computeUInt64SizeNoTag(value.size());
      contentSize += value.size();
    }
    ByteString.Output bos = ByteString.newOutput(contentSize);
    CodedOutputStream cos = CodedOutputStream.newInstance(bos);
    for (ByteString value : values) {
      cos.writeUInt64NoTag(value.size());
    }
    for (ByteString value : values) {
      cos.writeRawBytes(value);
    }
    cos.flush();
    return TensorProto.newBuilder()
        .setDtype(DataType.DT_STRING)
        .setShape(shape)
        .setContent(bos.toByteString())
        .build();
  }

  /**
   * One query result column while its rows are read: its output tensor name, cursor column index,
   * expected plan data type (or {@link OutputVectorDataType#UNSPECIFIED} to infer from the first
   * row), and values in row order. Numbers are kept as little-endian 4- or 8-byte values, the
   * {@link TensorProto} content layout for numeric types.
   */
  private static final class Column {
    private final String outputName;
    private final int columnIndex;
    private final OutputVectorDataType specType;
    private int inferredCursorType = Cursor.FIELD_TYPE_NULL;
    private final ByteString.Output numbers = ByteString.newOutput();
    // Holds one integer or float value as the 4 or 8 little-endian bytes it takes in a numeric
    // tensor's content, on its way into numbers. Reused for every row.
    private final ByteBuffer number =
        ByteBuffer.allocate(Long.BYTES).order(ByteOrder.LITTLE_ENDIAN);
    private final List<ByteString> strings = new ArrayList<>();

    Column(String outputName, int columnIndex, OutputVectorDataType specType) {
      this.outputName = outputName;
      this.columnIndex = columnIndex;
      this.specType = specType;
    }

    /** Appends this column's value at the cursor's current row. */
    void add(Cursor rows) throws PayloadEncodingException {
      int rowType = rows.getType(columnIndex);
      if (rowType == Cursor.FIELD_TYPE_NULL) {
        throw new PayloadEncodingException("Column " + outputName + " has a null value");
      }
      number.clear();
      if (specType == OutputVectorDataType.UNSPECIFIED) {
        addInferred(rows, rowType);
        return;
      }
      switch (specType) {
        case INT32 -> {
          if (rowType != Cursor.FIELD_TYPE_INTEGER) {
            throw new PayloadEncodingException("Column " + outputName + " expected integer values");
          }
          long value = rows.getLong(columnIndex);
          if (value < Integer.MIN_VALUE || value > Integer.MAX_VALUE) {
            throw new PayloadEncodingException(
                "Column " + outputName + " value out of INT32 range");
          }
          number.putInt((int) value);
          numbers.write(number.array(), 0, Integer.BYTES);
        }
        case INT64 -> {
          if (rowType != Cursor.FIELD_TYPE_INTEGER) {
            throw new PayloadEncodingException("Column " + outputName + " expected integer values");
          }
          number.putLong(rows.getLong(columnIndex));
          numbers.write(number.array(), 0, Long.BYTES);
        }
        case FLOAT -> {
          // SQLite stores whole-number values in REAL expressions with FIELD_TYPE_INTEGER.
          if (rowType != Cursor.FIELD_TYPE_FLOAT && rowType != Cursor.FIELD_TYPE_INTEGER) {
            throw new PayloadEncodingException("Column " + outputName + " expected numeric values");
          }
          number.putFloat(rows.getFloat(columnIndex));
          numbers.write(number.array(), 0, Float.BYTES);
        }
        case DOUBLE -> {
          if (rowType != Cursor.FIELD_TYPE_FLOAT && rowType != Cursor.FIELD_TYPE_INTEGER) {
            throw new PayloadEncodingException("Column " + outputName + " expected numeric values");
          }
          number.putDouble(rows.getDouble(columnIndex));
          numbers.write(number.array(), 0, Double.BYTES);
        }
        case STRING -> {
          // ExampleStore string columns are stored as BLOB in SQLite, while SQL functions like
          // strftime() return STRING; both become UTF-8 bytes in a DT_STRING tensor.
          if (rowType == Cursor.FIELD_TYPE_STRING) {
            strings.add(ByteString.copyFromUtf8(rows.getString(columnIndex)));
          } else if (rowType == Cursor.FIELD_TYPE_BLOB) {
            strings.add(ByteString.copyFrom(rows.getBlob(columnIndex)));
          } else {
            throw new PayloadEncodingException("Column " + outputName + " expected string values");
          }
        }
        case BYTES -> {
          if (rowType != Cursor.FIELD_TYPE_BLOB) {
            throw new PayloadEncodingException("Column " + outputName + " expected blob values");
          }
          strings.add(ByteString.copyFrom(rows.getBlob(columnIndex)));
        }
        case BOOL -> {
          if (rowType != Cursor.FIELD_TYPE_INTEGER) {
            throw new PayloadEncodingException("Column " + outputName + " expected integer values");
          }
          // FCv1 TensorProto has no DT_BOOL; encode as DT_INT32 (1 for true, 0 for false), matching
          // SQLite boolean storage (1 = true) and the server aggregation schema.
          number.putInt(rows.getLong(columnIndex) == 1L ? 1 : 0);
          numbers.write(number.array(), 0, Integer.BYTES);
        }
        case UNSPECIFIED -> throw new AssertionError("Handled above");
      }
    }

    private void addInferred(Cursor rows, int rowType) throws PayloadEncodingException {
      if (rows.isFirst()) {
        inferredCursorType = rowType;
      } else if (rowType != inferredCursorType) {
        throw new PayloadEncodingException("Column " + outputName + " mixes value types");
      }
      switch (rowType) {
        case Cursor.FIELD_TYPE_INTEGER -> {
          number.putLong(rows.getLong(columnIndex));
          numbers.write(number.array(), 0, Long.BYTES);
        }
        case Cursor.FIELD_TYPE_FLOAT -> {
          number.putDouble(rows.getDouble(columnIndex));
          numbers.write(number.array(), 0, Double.BYTES);
        }
        case Cursor.FIELD_TYPE_STRING ->
            strings.add(ByteString.copyFromUtf8(rows.getString(columnIndex)));
        case Cursor.FIELD_TYPE_BLOB -> strings.add(ByteString.copyFrom(rows.getBlob(columnIndex)));
        default ->
            throw new PayloadEncodingException("Column " + outputName + " has an unknown type");
      }
    }

    TensorProto toTensor(TensorShapeProto shape) throws IOException {
      TensorProto tensor =
          switch (specType) {
            case INT32, BOOL -> numericTensor(DataType.DT_INT32, shape);
            case INT64 -> numericTensor(DataType.DT_INT64, shape);
            case FLOAT -> numericTensor(DataType.DT_FLOAT, shape);
            case DOUBLE -> numericTensor(DataType.DT_DOUBLE, shape);
            case STRING, BYTES -> createStringTensor(shape, strings);
            case UNSPECIFIED ->
                switch (inferredCursorType) {
                  case Cursor.FIELD_TYPE_INTEGER -> numericTensor(DataType.DT_INT64, shape);
                  case Cursor.FIELD_TYPE_FLOAT -> numericTensor(DataType.DT_DOUBLE, shape);
                  default -> createStringTensor(shape, strings);
                };
          };
      // Drop per-row buffers once copied into the tensor so they do not stay live while the
      // remaining columns and the full checkpoint are serialized.
      strings.clear();
      numbers.reset();
      return tensor;
    }

    private TensorProto numericTensor(DataType dtype, TensorShapeProto shape) {
      return TensorProto.newBuilder()
          .setDtype(dtype)
          .setShape(shape)
          .setContent(numbers.toByteString())
          .build();
    }
  }
}
