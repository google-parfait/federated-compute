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

load("@rules_android//rules:rules.bzl", "android_local_test")

package(
    default_applicable_licenses = ["//fcp:license"],
    default_visibility = [
        "//fcp:internal",
    ],
    licenses = ["notice"],
)

android_local_test(
    name = "FcpWorkloadSetFetcherTest",
    srcs = ["FcpWorkloadSetFetcherTest.java"],
    manifest_values = {
        "minSdkVersion": "30",
        "targetSdkVersion": "36",
    },
    deps = [
        "//fcp/client:diag_codes_java_proto_lite",
        "//fcp/java_src/main/java/com/google/fcp/client/confidentialcompute:api",
        "//fcp/java_src/main/java/com/google/fcp/client/confidentialcompute/http",
        "//fcp/java_src/main/java/com/google/fcp/client/confidentialcompute/internal/cache",
        "//fcp/java_src/main/java/com/google/fcp/client/confidentialcompute/internal/fetch",
        "//fcp/java_src/main/java/com/google/fcp/client/confidentialcompute/internal/swor",
        "//fcp/java_src/main/java/com/google/fcp/client/stabilitymonitor",
        "//fcp/java_src/test/java/com/google/fcp/client:fake_time_source",
        "//fcp/java_src/test/java/com/google/fcp/client/confidentialcompute/internal/http:fake_http_engine",
        "//fcp/java_src/test/java/com/google/fcp/client/confidentialcompute/internal/http:testing_http_transport",
        "//fcp/java_src/test/java/com/google/fcp/client/stabilitymonitor:recording_stability_monitor",
        "//fcp/protos:code_java_proto_lite",
        "//fcp/protos:data_type_java_proto_lite",
        "//fcp/protos:operations_java_proto_lite",
        "//fcp/protos:plan_java_proto_lite",
        "//fcp/protos:population_eligibility_spec_java_proto_lite",
        "//fcp/protos:status_java_proto_lite",
        "//fcp/protos/confidentialcompute:key_java_proto_lite",
        "//fcp/protos/confidentialcompute:payload_transparency_java_proto_lite",
        "//fcp/protos/confidentialcompute:windowing_schedule_java_proto_lite",
        "//fcp/protos/federatedcompute:confidential_encryption_config_java_proto_lite",
        "//fcp/protos/federatedcompute:federated_compute_java_proto_lite",
        "@com_google_protobuf//:protobuf_javalite",
        "@fcp_android_maven//:androidx_annotation_annotation_jvm",
        "@fcp_android_maven//:androidx_datastore_datastore_guava",
        "@fcp_android_maven//:com_google_guava_guava",
        "@fcp_android_maven//:com_google_truth_truth",
        "@fcp_android_maven//:junit_junit",
        "@fcp_android_maven//:org_robolectric_annotations",
        "@fcp_android_maven//:org_robolectric_robolectric",
        "@fcp_android_maven//:org_robolectric_shadows_framework",
        "@robolectric//bazel:android-all",
    ],
)
