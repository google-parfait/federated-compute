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
    name = "workload_set",
    hdrs = ["workload_set.h"],
    copts = FCP_COPTS,
    visibility = ["//visibility:public"],
    deps = [
        "//fcp/protos/confidentialcompute:payload_transparency_cc_proto",
        "//fcp/protos/federatedcompute:federated_compute_cc_proto",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "workload_set_fetcher",
    hdrs = ["workload_set_fetcher.h"],
    copts = FCP_COPTS,
    visibility = ["//visibility:public"],
    deps = [
        ":workload_set",
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "confidential_compute_workload_set_fetcher",
    srcs = ["confidential_compute_workload_set_fetcher.cc"],
    hdrs = ["confidential_compute_workload_set_fetcher.h"],
    copts = FCP_COPTS,
    visibility = ["//visibility:public"],
    deps = [
        ":workload_set",
        ":workload_set_fetcher",
        "//fcp/client/confidentialcompute/common:attestation_measurement_provider",
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "//fcp/client/confidentialcompute/fetch/internal:eligibility_eval_checkin",
        "//fcp/client/confidentialcompute/fetch/internal:plan_parser",
        "//fcp/client/confidentialcompute/fetch/internal:start_data_upload",
        "//fcp/client/confidentialcompute/http:http_client",
        "//fcp/client/confidentialcompute/http:http_client_factory",
        "//fcp/client/confidentialcompute/internal/http:http_util",
        "//fcp/client/confidentialcompute/internal/http:protocol",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/client/http:http_client_util",
        "//fcp/protos/confidentialcompute:signed_endorsements_cc_proto",
        "//fcp/protos/federatedcompute:federated_compute_cc_proto",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "confidential_compute_workload_set_fetcher_test",
    srcs = ["confidential_compute_workload_set_fetcher_test.cc"],
    copts = FCP_COPTS,
    deps = [
        ":confidential_compute_workload_set_fetcher",
        ":workload_set",
        "//fcp/client/confidentialcompute/common:attestation_measurement_provider",
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "//fcp/client/confidentialcompute/http:http_client",
        "//fcp/client/confidentialcompute/http:http_client_factory",
        "//fcp/client/confidentialcompute/internal/http:fake_http_server",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/client/diagnostics:test_diagnostic_loggers",
        "//fcp/confidentialcompute:constants",
        "//fcp/protos:data_type_cc_proto",
        "//fcp/protos:plan_cc_proto",
        "//fcp/protos:population_eligibility_spec_cc_proto",
        "//fcp/protos/confidentialcompute:signed_endorsements_cc_proto",
        "//fcp/protos/federatedcompute:confidential_encryption_config_cc_proto",
        "//fcp/protos/federatedcompute:federated_compute_cc_proto",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googleapis//google/longrunning:longrunning_cc_proto",
        "@com_google_googletest//:gtest_main",
        "@com_google_protobuf//:any_cc_proto",
    ],
)
