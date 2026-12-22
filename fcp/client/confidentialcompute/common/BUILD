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

# Lets a client cancel a running operation.
cc_library(
    name = "cancellation_token",
    srcs = ["cancellation_token.cc"],
    hdrs = ["cancellation_token.h"],
    copts = FCP_COPTS,
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
    ],
)

cc_test(
    name = "cancellation_token_test",
    srcs = ["cancellation_token_test.cc"],
    copts = FCP_COPTS,
    deps = [
        ":cancellation_token",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
    ],
)

# Implemented by the client (the platform).
cc_library(
    name = "attestation_measurement_provider",
    hdrs = ["attestation_measurement_provider.h"],
    copts = FCP_COPTS,
    visibility = ["//visibility:public"],
    deps = [
        ":cancellation_token",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
    ],
)

# Implemented by the client; there's no default implementation.
cc_library(
    name = "verification_record_logger",
    hdrs = ["verification_record_logger.h"],
    copts = FCP_COPTS,
    visibility = ["//visibility:public"],
    deps = ["@com_google_absl//absl/strings:string_view"],
)
