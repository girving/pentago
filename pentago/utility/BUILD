# Pentago utility code

load("@rules_cc//cc:defs.bzl", "cc_library", "cc_test")
load("//pentago:pentago.bzl", "cc_tests", "COPTS")
package(default_visibility = ["//visibility:public"])

cc_library(
    name = "utility",
    srcs = glob(["*.h", "*.cc"], exclude=["*_test.cc"]),
    copts = COPTS + select({
        "@platforms//os:macos": ["-Wno-deprecated-volatile"],
        "//conditions:default": ["-Wno-volatile"],
    }),
    linkopts = select({
        "@platforms//os:macos": [],
        "//conditions:default": ["-lpthread"],
    }),
    deps = [
        "@random123//:random123",
        "@tinyformat//:tinyformat",
    ],
)

cc_tests(
    names = [
        "aligned_test",
        "random_test",
        "range_test",
        "simd_test",
        "thread_test",
    ],
    deps = [
        ":utility",
    ],
    size = "small",
)

# simd_test on the generic branches of simd.h, which no target we build for takes otherwise
cc_test(
    name = "simd_scalar_test",
    srcs = ["simd_test.cc"],
    copts = COPTS + ["-Wsign-compare"],
    local_defines = ["PENTAGO_FORCE_SCALAR"],
    size = "small",
    deps = [
        ":utility",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

# All sources and headers, for the freestanding wasm build in web/client
filegroup(
    name = "srcs",
    srcs = glob(["*.h", "*.cc"]),
)
