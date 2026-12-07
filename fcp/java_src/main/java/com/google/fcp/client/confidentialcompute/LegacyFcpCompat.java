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

import com.google.auto.value.AutoValue;
import com.google.common.collect.ImmutableMap;
import com.google.errorprone.annotations.Immutable;
import java.util.Map;

/**
 * Compatibility metadata for legacy Federated Compute (FCP) plans, such as the {@code
 * ExampleSelector} collection URI.
 */
@AutoValue
@Immutable
public abstract class LegacyFcpCompat {

  /**
   * Data type of a plan output vector, matching {@code google.internal.federated.plan.DataType}.
   */
  public enum OutputVectorDataType {
    UNSPECIFIED,
    INT32,
    INT64,
    BOOL,
    FLOAT,
    DOUBLE,
    BYTES,
    STRING,
  }

  /** One entry of the plan's {@code ExampleQuery.output_vector_specs}. */
  @AutoValue
  @Immutable
  public abstract static class OutputVectorSpec {
    /** Vector name in the plan (for example {@code upload_query/entry}). */
    public abstract String vectorName();

    /** Expected data type of the output vector, or {@link OutputVectorDataType#UNSPECIFIED}. */
    public abstract OutputVectorDataType dataType();

    /** Returns an {@link OutputVectorSpec} with the given vector name and data type. */
    public static OutputVectorSpec of(String vectorName, OutputVectorDataType dataType) {
      return new AutoValue_LegacyFcpCompat_OutputVectorSpec(vectorName, dataType);
    }

    /** Returns an {@link OutputVectorSpec} with an unspecified data type. */
    public static OutputVectorSpec of(String vectorName) {
      return of(vectorName, OutputVectorDataType.UNSPECIFIED);
    }
  }

  /** Collection URI from the plan's ExampleSelector (e.g. "app:/..."), or empty if not set. */
  public abstract String collectionUri();

  /**
   * The plan's {@code ExampleQuery.output_vector_specs}, keyed by output (tensor) name. Each entry
   * carries the vector name (such as {@code <query_name>/<column>}) and expected data type. Empty
   * if the plan has none.
   */
  // TODO(team): Drop the <query_name>/ renaming once the server no longer requires it.
  public abstract ImmutableMap<String, OutputVectorSpec> outputVectorSpecs();

  /** Returns a {@link LegacyFcpCompat} with the given collection URI; empty means not set. */
  public static LegacyFcpCompat of(String collectionUri) {
    return of(collectionUri, ImmutableMap.of());
  }

  /** Returns a {@link LegacyFcpCompat} with the given collection URI and output vector specs. */
  public static LegacyFcpCompat of(
      String collectionUri, Map<String, OutputVectorSpec> outputVectorSpecs) {
    return new AutoValue_LegacyFcpCompat(collectionUri, ImmutableMap.copyOf(outputVectorSpecs));
  }
}
