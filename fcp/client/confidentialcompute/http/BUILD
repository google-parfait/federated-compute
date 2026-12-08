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

# The HTTP interface the confidential compute client uses; implemented by the
# client (the platform).
cc_library(
    name = "http_client",
    hdrs = ["http_client.h"],
    copts = FCP_COPTS,
    visibility = ["//visibility:public"],
    deps = [
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "http_client_factory",
    hdrs = ["http_client_factory.h"],
    copts = FCP_COPTS,
    visibility = ["//visibility:public"],
    deps = [":http_client"],
)

cc_library(
    name = "http_helpers",
    srcs = ["http_helpers.cc"],
    hdrs = ["http_helpers.h"],
    copts = FCP_COPTS,
    visibility = ["//visibility:public"],
    deps = [
        ":http_client",
        "//fcp/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
    ],
)

cc_test(
    name = "http_helpers_test",
    srcs = ["http_helpers_test.cc"],
    copts = FCP_COPTS,
    deps = [
        ":http_client",
        ":http_helpers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)
