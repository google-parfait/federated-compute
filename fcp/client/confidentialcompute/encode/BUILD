# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//fcp:config.bzl", "FCP_COPTS")

package(
    default_applicable_licenses = ["//fcp:license"],
    default_visibility = ["//fcp:internal"],
    licenses = ["notice"],
)

cc_library(
    name = "encoded_payload",
    hdrs = ["encoded_payload.h"],
    copts = FCP_COPTS,
    visibility = ["//visibility:public"],
    deps = [
        "//fcp/client/confidentialcompute/fetch:workload_set",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "payload_encoder",
    hdrs = ["payload_encoder.h"],
    copts = FCP_COPTS,
    visibility = ["//visibility:public"],
    deps = [
        ":encoded_payload",
        "//fcp/client/confidentialcompute/fetch:workload_set",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "confidential_compute_payload_encoder",
    srcs = ["confidential_compute_payload_encoder.cc"],
    hdrs = ["confidential_compute_payload_encoder.h"],
    copts = FCP_COPTS,
    visibility = ["//visibility:public"],
    deps = [
        ":encoded_payload",
        ":payload_encoder",
        "//fcp/aggregation/checkpoint:checkpoint_builder",
        "//fcp/aggregation/checkpoint:federated_compute_checkpoint_builder",
        "//fcp/aggregation/core:tensor",
        "//fcp/base:compression",
        "//fcp/base:digest",
        "//fcp/base:random_token",
        "//fcp/client/attestation:attestation_transparency_verifier",
        "//fcp/client/attestation:attestation_verifier",
        "//fcp/client/confidentialcompute/common:verification_record_logger",
        "//fcp/client/confidentialcompute/fetch:workload_set",
        "//fcp/client/confidentialcompute/storage:client_state_store",
        "//fcp/client/confidentialcompute/storage:privacy_id_seed",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/confidentialcompute:client_payload",
        "//fcp/confidentialcompute:constants",
        "//fcp/confidentialcompute:crypto",
        "//fcp/protos/confidentialcompute:access_policy_endorsement_options_cc_proto",
        "//fcp/protos/confidentialcompute:blob_header_cc_proto",
        "//fcp/protos/confidentialcompute:key_cc_proto",
        "//fcp/protos/confidentialcompute:verification_record_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "confidential_compute_payload_encoder_test",
    srcs = ["confidential_compute_payload_encoder_test.cc"],
    copts = FCP_COPTS,
    deps = [
        ":confidential_compute_payload_encoder",
        ":encoded_payload",
        ":payload_encoder",
        "//fcp/aggregation/checkpoint:checkpoint_parser",
        "//fcp/aggregation/checkpoint:federated_compute_checkpoint_parser",
        "//fcp/aggregation/core:tensor",
        "//fcp/base:compression",
        "//fcp/base:digest",
        "//fcp/client/confidentialcompute/common:verification_record_logger",
        "//fcp/client/confidentialcompute/fetch:workload_set",
        "//fcp/client/confidentialcompute/storage:client_state_store",
        "//fcp/client/confidentialcompute/storage:in_memory_client_state_store",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/client/diagnostics:test_diagnostic_loggers",
        "//fcp/confidentialcompute:client_payload",
        "//fcp/confidentialcompute:constants",
        "//fcp/confidentialcompute:crypto",
        "//fcp/confidentialcompute:crypto_test_util",
        "//fcp/confidentialcompute/payload_transparency",
        "//fcp/protos/confidentialcompute:access_policy_endorsement_options_cc_proto",
        "//fcp/protos/confidentialcompute:blob_header_cc_proto",
        "//fcp/protos/confidentialcompute:key_cc_proto",
        "//fcp/protos/confidentialcompute:payload_transparency_cc_proto",
        "//fcp/protos/confidentialcompute:signed_endorsements_cc_proto",
        "//fcp/protos/confidentialcompute:verification_record_cc_proto",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
    ],
)
