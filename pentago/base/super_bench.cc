// Microbenchmark for the super_t primitives
//
// Throughput over arrays of random inputs, min of 10 iterations.  Speed log (ns per call, -c opt):
//
//                                     rmax  super_wins  transform_super  interleave  popcount
//   2026nov28 M5 Pro, 4 words         3.76     17.85        11.09           8.55       0.69
//   2026nov28 M5 Pro, simd.h (Neon)   2.84     11.42        10.79           7.37       0.55
//
// "4 words" is the old code without SSE (what arm64 got), which clang partly vectorized itself.  On x86,
// llvm-mca estimates simd.h's AVX2 rmax at 2x the throughput of the old two-register SSE version, and
// super_wins at 1.6x.

#include "pentago/base/superscore.h"
#include "pentago/base/symmetry.h"
#include "pentago/data/filter.h"
#include "pentago/utility/array.h"
#include "pentago/utility/log.h"
#include "pentago/utility/random.h"
#include "pentago/utility/range.h"
#include "pentago/utility/wall_time.h"
#include "gtest/gtest.h"
namespace pentago {
namespace {

static const int n = 4096, iterations = 10;

// Min over iterations of the time per element of f(i) for i in [0, n), in ns
template<class F> static double time_per_call(F&& f) {
  double best = 1e9;
  for (const int it __attribute__((unused)) : range(iterations)) {
    const auto start = wall_time();
    for (const int rep __attribute__((unused)) : range(100))
      for (const int i : range(n))
        f(i);
    best = std::min(best, (wall_time() - start).seconds() / (100.0 * n) * 1e9);
  }
  return best;
}

TEST(super_bench, ops) {
  Random random(1234);
  Array<super_t> supers(n);
  Array<side_t> sides(n);
  Array<symmetry_t> syms(n);
  for (const int i : range(n)) {
    supers[i] = random_super(random);
    sides[i] = random_side(random);
    syms[i] = random_symmetry(random);
  }
  super_t sink(0);
  int count = 0;
  const double rmax_ns = time_per_call([&](const int i) { sink ^= rmax(supers[i]); });
  const double wins_ns = time_per_call([&](const int i) { sink ^= super_wins(sides[i]); });
  const double transform_ns = time_per_call([&](const int i) { sink ^= transform_super(syms[i], supers[i]); });
  const double interleave_ns = time_per_call([&](const int i) {
    const auto t = interleave_super(vec(supers[i], supers[(i + 1) & (n - 1)]));
    sink ^= t[0] ^ t[1];
  });
  const double popcount_ns = time_per_call([&](const int i) { count += popcount(supers[i]); });
  slog("super_t ns per call: rmax %.2f, super_wins %.2f, transform_super %.2f, interleave %.2f, popcount %.2f (sinks %d %d)",
       rmax_ns, wins_ns, transform_ns, interleave_ns, popcount_ns, popcount(sink), count);
}

}  // namespace
}  // namespace pentago
