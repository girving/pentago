# Pentago build extensions

load("@rules_cc//cc:defs.bzl", "cc_test")

# Common copts for all pentago targets.  -Wno-psabi: GCC warns whenever a vector wider than the target's
# registers (simd.h's u64x8 without AVX-512, u64x4 without AVX) is passed or returned by value, since
# translation units built with different -march flags would disagree on how; ours never mix.
#
# -fno-tree-loop-if-convert: GCC 14.3 and 15.2 (not 13.4 or 16.0.1) miscompile a loop doing
# `if (c) v |= w` on a vector type with AVX-512: loop if-conversion turns it into .COND_IOR with the
# scalar condition as the lane mask, so a masked vpor whose mask is 0 or 1 updates only lane 0, and GCC
# keeps the converted loop even when it doesn't vectorize it.  super_test's transform_exhaustive caught it
# on CI.  Without loop if-conversion, GCC 15 vectorizes three fewer loops, none of them hot.
COPTS = ["-std=c++20", "-Wall", "-Werror", "-Wno-psabi", "-fPIC", "-fno-stack-check", "-march=native"] + select({
    "@platforms//os:macos": ["-Wno-vla-cxx-extension"],
    "//conditions:default": ["-fno-tree-loop-if-convert"],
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
