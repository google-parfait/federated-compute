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

# Cache of fetched resources, kept across fetches. See RoomResourceCache.

load("@rules_android//rules:rules.bzl", "android_library")
load("@rules_java//java:defs.bzl", "java_plugin")

package(
    default_applicable_licenses = ["//fcp:license"],
    default_visibility = [
        "//fcp/java_src/main/java/com/google/fcp/client/confidentialcompute:__subpackages__",
        "//fcp/java_src/test/java/com/google/fcp/client:__subpackages__",
    ],
    licenses = ["notice"],
)

android_library(
    name = "cache",
    srcs = [
        "CachedResource.java",
        "CachedResourceChunk.java",
        "ResourceCache.java",
        "ResourceCacheDao.java",
        "ResourceCacheDatabase.java",
        "RoomResourceCache.java",
    ],
    javacopts = ["-Aroom.schemaLocation=fcp/java_src/main/java/com/google/fcp/client/confidentialcompute/internal/cache/schemas"],
    plugins = [":schemas_plugin"],
    deps = [
        "//fcp/java_src/main/java/com/google/fcp/client:time_source",
        "//fcp/java_src/oss_build_defs:flogger_android",
        "//fcp/java_src/oss_build_defs:room_android",
        "@com_google_protobuf//:protobuf_javalite",
        "@fcp_android_maven//:androidx_annotation_annotation_jvm",
        "@fcp_maven//:com_google_errorprone_error_prone_annotations",
    ],
)

filegroup(
    name = "schemas",
    srcs = glob(["schemas/**/*.json"]),
)

java_plugin(
    name = "schemas_plugin",
    data = [":schemas"],
)
