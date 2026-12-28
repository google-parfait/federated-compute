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
    name = "payload_upload_result",
    hdrs = ["payload_upload_result.h"],
    copts = FCP_COPTS,
    visibility = ["//visibility:public"],
    deps = ["@com_google_absl//absl/status"],
)

cc_library(
    name = "payload_uploader",
    hdrs = ["payload_uploader.h"],
    copts = FCP_COPTS,
    visibility = ["//visibility:public"],
    deps = [
        ":payload_upload_result",
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "//fcp/client/confidentialcompute/encode:encoded_payload",
    ],
)

cc_library(
    name = "confidential_compute_payload_uploader",
    srcs = ["confidential_compute_payload_uploader.cc"],
    hdrs = ["confidential_compute_payload_uploader.h"],
    copts = FCP_COPTS,
    visibility = ["//visibility:public"],
    deps = [
        ":payload_upload_result",
        ":payload_uploader",
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "//fcp/client/confidentialcompute/encode:encoded_payload",
        "//fcp/client/confidentialcompute/fetch:workload_set",
        "//fcp/client/confidentialcompute/http:http_client",
        "//fcp/client/confidentialcompute/http:http_client_factory",
        "//fcp/client/confidentialcompute/http:http_helpers",
        "//fcp/client/confidentialcompute/internal/http:http_util",
        "//fcp/client/confidentialcompute/internal/http:protocol",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/client/http:http_client_util",
        "//fcp/protos/federatedcompute:federated_compute_cc_proto",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "confidential_compute_payload_uploader_test",
    srcs = ["confidential_compute_payload_uploader_test.cc"],
    copts = FCP_COPTS,
    deps = [
        ":confidential_compute_payload_uploader",
        ":payload_upload_result",
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "//fcp/client/confidentialcompute/encode:encoded_payload",
        "//fcp/client/confidentialcompute/fetch:workload_set",
        "//fcp/client/confidentialcompute/http:http_client",
        "//fcp/client/confidentialcompute/http:http_client_factory",
        "//fcp/client/confidentialcompute/http:http_helpers",
        "//fcp/client/confidentialcompute/internal/http:fake_http_server",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/client/diagnostics:test_diagnostic_loggers",
        "//fcp/protos/federatedcompute:federated_compute_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_googletest//:gtest_main",
    ],
)
