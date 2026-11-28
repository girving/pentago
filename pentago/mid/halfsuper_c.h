// Half of a super_t, by parity
#pragma once

#include "../utility/metal.h"
#include "../utility/simd.h"
#include "../utility/wasm.h"
#include "../utility/zero.h"

// One 128 bit vector in C++.  Metal and C (the iOS app's Swift bridging header) see two words, which
// is the same layout except for alignment, and they only share structs with each other.
typedef struct halfsuper_s_ {
#if PENTAGO_CPP
  pentago::u64x2 x;
#else
  uint64_t a, b;
#endif
} halfsuper_s;

typedef struct halfsupers_t_ {
  halfsuper_s win, notlose;
} halfsupers_t;

PENTAGO_STATIC_ASSERT(sizeof(halfsuper_s) == 16, "");
PENTAGO_STATIC_ASSERT(sizeof(halfsupers_t) == 32, "");
