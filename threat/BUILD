# Scratch experiment (not committed): threat space proofs of random 18 stone boards
load("@rules_cc//cc:defs.bzl", "cc_binary", "cc_library")
load("//pentago:pentago.bzl", "COPTS")

cc_binary(
    name = "threat",
    srcs = ["threat.cc"],
    copts = COPTS,
    deps = ["//pentago/mid:mid", "//pentago/high", "//pentago/base", "//pentago/utility"],
)

cc_binary(
    name = "super",
    srcs = ["super.cc"],
    copts = COPTS,
    deps = ["//pentago/search", "//pentago/base", "//pentago/utility"],
)

cc_binary(
    name = "dead",
    srcs = ["dead.cc"],
    copts = COPTS,
    deps = ["//pentago/base", "//pentago/utility"],
)

cc_binary(
    name = "breaker",
    srcs = ["breaker.cc"],
    copts = COPTS,
    deps = ["//pentago/base", "//pentago/utility"],
)

cc_binary(
    name = "tie",
    srcs = ["tie.cc"],
    copts = COPTS,
    deps = ["//pentago/base", "//pentago/utility"],
)

# Scratch copy of pentago/search for performance experiments
cc_library(
    name = "search2",
    srcs = glob(["search2/*.cc", "search2/*.h"]),
    copts = COPTS,
    deps = ["//pentago/base", "//pentago/data", "//pentago/utility", "//pentago/cascade:tie"],
)

cc_binary(
    name = "super2",
    srcs = ["super2.cc"],
    copts = COPTS,
    deps = [":search2", "//pentago/base", "//pentago/utility"],
)

cc_binary(
    name = "microbench",
    srcs = ["microbench.cc"],
    copts = COPTS,
    deps = ["//pentago/mid:halfsuper", "//pentago/base", "//pentago/utility"],
)

cc_binary(
    name = "tie_super",
    srcs = ["tie_super.cc"],
    copts = COPTS,
    deps = ["//pentago/base", "//pentago/utility"],
)

cc_binary(
    name = "gen_tie_cases",
    srcs = ["gen_tie_cases.cc"],
    copts = COPTS,
    deps = ["//pentago/cascade:tie", "//pentago/mid", "//pentago/base", "//pentago/utility"],
)

cc_binary(
    name = "fuzz_tie",
    srcs = ["fuzz_tie.cc"],
    copts = COPTS,
    deps = ["//pentago/cascade:tie", "//pentago/mid", "//pentago/base", "//pentago/utility"],
)

cc_binary(
    name = "gen_cascade_cases",
    srcs = ["gen_cascade_cases.cc"],
    copts = COPTS,
    deps = ["//pentago/cascade", "//pentago/base", "//pentago/utility"],
)

cc_binary(
    name = "kids17",
    srcs = ["kids17.cc"],
    copts = COPTS,
    deps = ["//pentago/cascade", "//pentago/mid", "//pentago/base", "//pentago/utility"],
)

cc_binary(
    name = "repro_super",
    srcs = ["repro_super.cc"],
    copts = COPTS,
    deps = ["//pentago/cascade", "//pentago/search", "//pentago/utility"],
)

cc_binary(
    name = "repro_values",
    srcs = ["repro_values.cc"],
    copts = COPTS,
    deps = ["//pentago/mid", "//pentago/high", "//pentago/utility"],
)

cc_binary(
    name = "super_tie",
    srcs = ["super_tie.cc"],
    copts = COPTS,
    deps = [":search2", "//pentago/cascade:tie", "//pentago/high", "//pentago/base", "//pentago/utility"],
)

cc_binary(
    name = "midvals",
    srcs = ["midvals.cc"],
    copts = COPTS,
    deps = ["//pentago/mid", "//pentago/high", "//pentago/utility"],
)

cc_binary(
    name = "kids17t",
    srcs = ["kids17t.cc"],
    copts = COPTS,
    deps = [":search2", "//pentago/cascade:tie", "//pentago/mid", "//pentago/base", "//pentago/utility"],
)

cc_binary(
    name = "half_bench",
    srcs = ["half_bench.cc"],
    copts = COPTS,
    deps = ["//pentago/cascade:halfengine", "//pentago/search", "//pentago/high", "//pentago/base", "//pentago/utility"],
)
