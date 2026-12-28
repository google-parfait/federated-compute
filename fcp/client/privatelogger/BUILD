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
    name = "private_logger",
    srcs = ["private_logger.cc"],
    hdrs = ["private_logger.h"],
    copts = FCP_COPTS,
    visibility = ["//visibility:public"],
    deps = [
        "//fcp/client/confidentialcompute:confidential_compute",
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "//fcp/client/confidentialcompute/encode:encoded_payload",
        "//fcp/client/confidentialcompute/encode:payload_encoder",
        "//fcp/client/confidentialcompute/fetch:workload_set",
        "//fcp/client/confidentialcompute/upload:payload_upload_result",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/client/privatelogger/common:log_entry",
        "//fcp/client/privatelogger/log:log_storage",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/time:clock_interface",
        "@com_google_protobuf//:protobuf_lite",
    ],
)

cc_test(
    name = "private_logger_test",
    srcs = ["private_logger_test.cc"],
    copts = FCP_COPTS,
    deps = [
        ":private_logger",
        "//fcp/client/confidentialcompute:confidential_compute",
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "//fcp/client/confidentialcompute/encode:encoded_payload",
        "//fcp/client/confidentialcompute/encode:payload_encoder",
        "//fcp/client/confidentialcompute/fetch:workload_set",
        "//fcp/client/confidentialcompute/fetch:workload_set_fetcher",
        "//fcp/client/confidentialcompute/upload:payload_upload_result",
        "//fcp/client/confidentialcompute/upload:payload_uploader",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/client/diagnostics:test_diagnostic_loggers",
        "//fcp/client/privatelogger/common:log_entry",
        "//fcp/client/privatelogger/log:database_log_storage",
        "//fcp/client/privatelogger/log:log_storage",
        "//fcp/client/privatelogger/log:sqlite_log_database",
        "//fcp/protos/federatedcompute:federated_compute_cc_proto",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/time:simulated_clock",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)
