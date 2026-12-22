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
    default_visibility = ["//fcp/client/confidentialcompute/fetch:__subpackages__"],
    licenses = ["notice"],
)

cc_library(
    name = "plan_parser",
    srcs = ["plan_parser.cc"],
    hdrs = ["plan_parser.h"],
    copts = FCP_COPTS,
    deps = [
        "//fcp/client/confidentialcompute/fetch:workload_set",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/confidentialcompute:constants",
        "//fcp/protos:data_type_cc_proto",
        "//fcp/protos:plan_cc_proto",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "plan_parser_test",
    srcs = ["plan_parser_test.cc"],
    copts = FCP_COPTS,
    deps = [
        ":plan_parser",
        "//fcp/client/confidentialcompute/fetch:workload_set",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/client/diagnostics:test_diagnostic_loggers",
        "//fcp/confidentialcompute:constants",
        "//fcp/protos:data_type_cc_proto",
        "//fcp/protos:plan_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "eligibility_eval_checkin",
    srcs = ["eligibility_eval_checkin.cc"],
    hdrs = ["eligibility_eval_checkin.h"],
    copts = FCP_COPTS,
    deps = [
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "//fcp/client/confidentialcompute/http:http_client",
        "//fcp/client/confidentialcompute/internal/http:http_util",
        "//fcp/client/confidentialcompute/internal/http:protocol",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/client/http:http_client_util",
        "//fcp/protos:population_eligibility_spec_cc_proto",
        "//fcp/protos/federatedcompute:federated_compute_cc_proto",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "eligibility_eval_checkin_test",
    srcs = ["eligibility_eval_checkin_test.cc"],
    copts = FCP_COPTS,
    deps = [
        ":eligibility_eval_checkin",
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "//fcp/client/confidentialcompute/internal/http:fake_http_server",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/client/diagnostics:test_diagnostic_loggers",
        "//fcp/protos:population_eligibility_spec_cc_proto",
        "//fcp/protos/federatedcompute:federated_compute_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "start_data_upload",
    srcs = ["start_data_upload.cc"],
    hdrs = ["start_data_upload.h"],
    copts = FCP_COPTS,
    deps = [
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "//fcp/client/confidentialcompute/fetch:workload_set",
        "//fcp/client/confidentialcompute/http:http_client",
        "//fcp/client/confidentialcompute/internal/http:http_util",
        "//fcp/client/confidentialcompute/internal/http:protocol",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/client/http:http_client_util",
        "//fcp/protos/federatedcompute:confidential_encryption_config_cc_proto",
        "//fcp/protos/federatedcompute:federated_compute_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googleapis//google/longrunning:longrunning_cc_proto",
        "@com_google_protobuf//:any_cc_proto",
    ],
)

cc_test(
    name = "start_data_upload_test",
    srcs = ["start_data_upload_test.cc"],
    copts = FCP_COPTS,
    deps = [
        ":start_data_upload",
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "//fcp/client/confidentialcompute/internal/http:fake_http_server",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/client/diagnostics:test_diagnostic_loggers",
        "//fcp/protos/federatedcompute:confidential_encryption_config_cc_proto",
        "//fcp/protos/federatedcompute:federated_compute_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googleapis//google/longrunning:longrunning_cc_proto",
        "@com_google_googleapis//google/rpc:code_cc_proto",
        "@com_google_googleapis//google/rpc:status_cc_proto",
        "@com_google_googletest//:gtest_main",
        "@com_google_protobuf//:any_cc_proto",
    ],
)
