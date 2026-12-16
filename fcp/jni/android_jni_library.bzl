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

"""Bazel macro for building Android JNI shared libraries."""

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_import.bzl", "cc_import")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")

def _jni_library_runfiles_impl(ctx):
    cc_info = ctx.attr.dep[CcInfo]
    dynamic_libs = [
        lib.dynamic_library
        for linker_input in cc_info.linking_context.linker_inputs.to_list()
        for lib in linker_input.libraries
        if lib.dynamic_library
    ]
    return [
        cc_info,
        DefaultInfo(
            files = ctx.attr.dep[DefaultInfo].files,
            runfiles = ctx.runfiles(files = dynamic_libs).merge(
                ctx.attr.dep[DefaultInfo].default_runfiles,
            ),
        ),
    ]

_jni_library_runfiles = rule(
    implementation = _jni_library_runfiles_impl,
    attrs = {
        "dep": attr.label(
            mandatory = True,
            providers = [CcInfo],
        ),
    },
    provides = [CcInfo],
)

def android_jni_library(name, srcs = [], deps = [], testonly = False, visibility = None):
    """Builds lib<name>.so for JNI tests and exposes a CcInfo target named <name>."""
    cc_library(
        name = name + "_cc",
        srcs = srcs,
        deps = deps,
        alwayslink = True,
        testonly = testonly,
        visibility = ["//visibility:private"],
    )
    cc_binary(
        name = "lib" + name + ".so",
        deps = [":" + name + "_cc"],
        linkshared = True,
        testonly = testonly,
        visibility = visibility,
    )
    cc_import(
        name = name + "_import",
        shared_library = ":lib" + name + ".so",
        testonly = testonly,
        visibility = ["//visibility:private"],
    )
    _jni_library_runfiles(
        name = name,
        dep = ":" + name + "_import",
        testonly = testonly,
        visibility = visibility,
    )
