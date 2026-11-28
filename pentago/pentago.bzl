# Pentago build extensions

load("@rules_cc//cc:defs.bzl", "cc_test")

# Common copts for all pentago targets.  -Wno-psabi: GCC warns whenever a vector wider than the target's
# registers (simd.h's u64x8 without AVX-512, u64x4 without AVX) is passed or returned by value, since
# translation units built with different -march flags would disagree on how; ours never mix.
COPTS = ["-std=c++20", "-Wall", "-Werror", "-Wno-psabi", "-fPIC", "-fno-stack-check", "-march=native"] + select({
    "@platforms//os:macos": ["-Wno-vla-cxx-extension"],
    "//conditions:default": [],
})

def cc_tests(names, deps, data=[], size="medium"):
  deps = deps + ["@com_google_googletest//:gtest", "@com_google_googletest//:gtest_main"]
  copts = COPTS + ["-Wsign-compare"]
  linkopts = select({
      "@platforms//os:macos": ["-Wno-unused-command-line-argument"],
      "//conditions:default": [],
  })
  for name in names:
    cc_test(name=name, srcs=[name + ".cc"], copts=copts, linkopts=linkopts, deps=deps,
            data=data, size=size)
