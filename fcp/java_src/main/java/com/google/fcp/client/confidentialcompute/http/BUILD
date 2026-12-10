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

load("@rules_android//rules:rules.bzl", "android_library")

package(
    default_applicable_licenses = ["//fcp:license"],
    default_visibility = ["//fcp:internal"],
    licenses = ["notice"],
)

# The HTTP transport seam of the confidential compute client and its HttpURLConnection default.
android_library(
    name = "http",
    srcs = [
        "HttpRequest.java",
        "HttpResponse.java",
        "HttpTransport.java",
        "HttpUrlConnectionEngine.java",
        "InvalidRequestException.java",
        "UrlConnectionHttpTransport.java",
        "UrlConnectionHttpTransportDeps.java",
    ],
    plugins = ["//fcp/java_src/oss_build_defs:auto_value_plugin"],
    visibility = [
        "//fcp:internal",
        "//visibility:public",
    ],
    deps = [
        "//fcp/java_src/oss_build_defs:auto_value",
        "@com_google_protobuf//:protobuf_javalite",
        "@fcp_android_maven//:com_google_guava_guava",
    ],
)
