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
import com.google.errorprone.annotations.Immutable;

/**
 * Configures how privacy IDs are derived for payloads encoded for a {@link WorkloadSet}.
 *
 * <p>Privacy IDs are per-device, per-workload-set identifiers stored only in the encrypted portion
 * of an upload, so they are only accessible within the TEE. They allow a TEE pipeline to group and
 * bound a device's contributions to a differentially private aggregation across multiple uploads.
 * Currently only {@link #STATIC} privacy IDs are supported; additional modes can be added here
 * without changing the {@link WorkloadSet} API.
 */
@AutoValue
@Immutable
public abstract class PrivacyIdSpec {

  /** Mode for deriving privacy IDs. */
  public enum Kind {
    /** No privacy ID is included in the payload. */
    NONE,
    /** A static privacy ID derived from the persisted device seed and the workload set name. */
    STATIC,
  }

  /** No privacy ID is included in encoded payloads. */
  public static final PrivacyIdSpec NONE = new AutoValue_PrivacyIdSpec(Kind.NONE);

  /** A static privacy ID is included in encoded payloads. */
  public static final PrivacyIdSpec STATIC = new AutoValue_PrivacyIdSpec(Kind.STATIC);

  /** Returns the privacy ID derivation mode. */
  public abstract Kind kind();
}
