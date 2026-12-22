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
    default_visibility = ["//fcp/client/confidentialcompute:__subpackages__"],
    licenses = ["notice"],
)

# HTTP request helpers of the confidential compute client. Not part of the
# public API.
cc_library(
    name = "http_util",
    srcs = ["http_util.cc"],
    hdrs = ["http_util.h"],
    copts = FCP_COPTS,
    deps = [
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "//fcp/client/confidentialcompute/http:http_client",
        "//fcp/client/confidentialcompute/http:http_client_factory",
        "//fcp/client/confidentialcompute/http:http_helpers",
        "//fcp/client/diagnostics:diagnostic_logger",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

# Federated Compute HTTP protocol helpers of the confidential compute client.
# Not part of the public API.
cc_library(
    name = "protocol",
    srcs = ["protocol.cc"],
    hdrs = ["protocol.h"],
    copts = FCP_COPTS,
    deps = [
        ":bounded_gunzip",
        ":http_util",
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "//fcp/client/confidentialcompute/http:http_client",
        "//fcp/client/confidentialcompute/http:http_helpers",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/client/http:http_client_util",
        "//fcp/protos/federatedcompute:federated_compute_cc_proto",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_googleapis//google/longrunning:longrunning_cc_proto",
        "@com_google_googleapis//google/rpc:status_cc_proto",
    ],
)

# Gzip decompression of server data with a bound on the output size. Not part
# of the public API.
cc_library(
    name = "bounded_gunzip",
    srcs = ["bounded_gunzip.cc"],
    hdrs = ["bounded_gunzip.h"],
    copts = FCP_COPTS,
    deps = [
        "//fcp/client/confidentialcompute/http:http_helpers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_protobuf//src/google/protobuf/io",
        "@com_google_protobuf//src/google/protobuf/io:gzip_stream",
    ],
)

cc_test(
    name = "bounded_gunzip_test",
    srcs = ["bounded_gunzip_test.cc"],
    copts = FCP_COPTS,
    deps = [
        ":bounded_gunzip",
        "//fcp/base:compression",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
    ],
)

# A fake HTTP server for tests.
cc_library(
    name = "fake_http_server",
    testonly = True,
    srcs = ["fake_http_server.cc"],
    hdrs = ["fake_http_server.h"],
    copts = FCP_COPTS,
    deps = [
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "//fcp/client/confidentialcompute/http:http_client",
        "//fcp/client/confidentialcompute/http:http_client_factory",
        "//fcp/client/confidentialcompute/http:http_helpers",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_for_library",
    ],
)

cc_test(
    name = "fake_http_server_test",
    srcs = ["fake_http_server_test.cc"],
    copts = FCP_COPTS,
    deps = [
        ":fake_http_server",
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "//fcp/client/confidentialcompute/http:http_client",
        "//fcp/client/confidentialcompute/http:http_client_factory",
        "//fcp/client/confidentialcompute/http:http_helpers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "http_util_test",
    srcs = ["http_util_test.cc"],
    copts = FCP_COPTS,
    deps = [
        ":fake_http_server",
        ":http_util",
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "//fcp/client/confidentialcompute/http:http_client",
        "//fcp/client/confidentialcompute/http:http_client_factory",
        "//fcp/client/confidentialcompute/http:http_helpers",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/client/diagnostics:test_diagnostic_loggers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "protocol_test",
    srcs = ["protocol_test.cc"],
    copts = FCP_COPTS,
    deps = [
        ":fake_http_server",
        ":http_util",
        ":protocol",
        "//fcp/base",
        "//fcp/base:compression",
        "//fcp/client/confidentialcompute/common:cancellation_token",
        "//fcp/client/confidentialcompute/http:http_client",
        "//fcp/client/confidentialcompute/http:http_helpers",
        "//fcp/client/diagnostics:diagnostic_logger",
        "//fcp/client/diagnostics:test_diagnostic_loggers",
        "//fcp/protos/federatedcompute:federated_compute_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/time",
        "@com_google_googleapis//google/longrunning:longrunning_cc_proto",
        "@com_google_googletest//:gtest_main",
    ],
)
