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
    name = "confidential_compute",
    srcs = ["confidential_compute.cc"],
    hdrs = ["confidential_compute.h"],
    copts = FCP_COPTS,
    visibility = ["//visibility:public"],
    deps = [
        "//fcp/client/confidentialcompute/common:attestation_measurement_provider",
        "//fcp/client/confidentialcompute/common:verification_record_logger",
        "//fcp/client/confidentialcompute/encode:confidential_compute_payload_encoder",
        "//fcp/client/confidentialcompute/encode:payload_encoder",
        "//fcp/client/confidentialcompute/fetch:confidential_compute_workload_set_fetcher",
        "//fcp/client/confidentialcompute/fetch:workload_set_fetcher",
        "//fcp/client/confidentialcompute/http:http_client_factory",
        "//fcp/client/confidentialcompute/http:http_helpers",
        "//fcp/client/confidentialcompute/storage:client_state_store",
        "//fcp/client/confidentialcompute/upload:confidential_compute_payload_uploader",
        "//fcp/client/confidentialcompute/upload:payload_uploader",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/protos/confidentialcompute:access_policy_endorsement_options_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_test(
    name = "confidential_compute_test",
    srcs = ["confidential_compute_test.cc"],
    copts = FCP_COPTS,
    deps = [
        ":confidential_compute",
        "//fcp/aggregation/checkpoint:checkpoint_parser",
        "//fcp/aggregation/checkpoint:federated_compute_checkpoint_parser",
        "//fcp/aggregation/core:tensor",
        "//fcp/base:compression",
        "//fcp/base:digest",
        "//fcp/client/confidentialcompute/common:attestation_measurement_provider",
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "//fcp/client/confidentialcompute/common:verification_record_logger",
        "//fcp/client/confidentialcompute/encode:encoded_payload",
        "//fcp/client/confidentialcompute/encode:payload_encoder",
        "//fcp/client/confidentialcompute/fetch:workload_set",
        "//fcp/client/confidentialcompute/fetch:workload_set_fetcher",
        "//fcp/client/confidentialcompute/http:http_helpers",
        "//fcp/client/confidentialcompute/internal/http:fake_http_server",
        "//fcp/client/confidentialcompute/storage:client_state_store",
        "//fcp/client/confidentialcompute/storage:in_memory_client_state_store",
        "//fcp/client/confidentialcompute/upload:payload_upload_result",
        "//fcp/client/confidentialcompute/upload:payload_uploader",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/client/diagnostics:test_diagnostic_loggers",
        "//fcp/confidentialcompute:client_payload",
        "//fcp/confidentialcompute:constants",
        "//fcp/confidentialcompute:crypto",
        "//fcp/confidentialcompute:crypto_test_util",
        "//fcp/confidentialcompute/payload_transparency",
        "//fcp/protos:data_type_cc_proto",
        "//fcp/protos:plan_cc_proto",
        "//fcp/protos:population_eligibility_spec_cc_proto",
        "//fcp/protos/confidentialcompute:access_policy_endorsement_options_cc_proto",
        "//fcp/protos/confidentialcompute:blob_header_cc_proto",
        "//fcp/protos/confidentialcompute:key_cc_proto",
        "//fcp/protos/confidentialcompute:payload_transparency_cc_proto",
        "//fcp/protos/confidentialcompute:signed_endorsements_cc_proto",
        "//fcp/protos/confidentialcompute:verification_record_cc_proto",
        "//fcp/protos/federatedcompute:confidential_encryption_config_cc_proto",
        "//fcp/protos/federatedcompute:federated_compute_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googleapis//google/longrunning:longrunning_cc_proto",
        "@com_google_googletest//:gtest_main",
    ],
)
