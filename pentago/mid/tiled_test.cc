// Tests for the tiled, compressed midgame solver

#include "pentago/mid/tiled.h"
#include "pentago/mid/cases17.h"
#include "pentago/mid/codec.h"
#include "pentago/mid/midengine.h"
#include "pentago/mid/predict.h"
#include "pentago/base/board.h"
#include "pentago/utility/random.h"
#include "pentago/utility/log.h"
#include "pentago/utility/portable_hash.h"
#include "pentago/utility/test_assert.h"
#include <cstring>
namespace pentago {
namespace {

// Random in-play masks and subsets with the kinds of structure the codec targets
TEST(roundtrip) {
  Random random(7);
  for (const int trial : range(20)) {
    const int n = 1000 + trial;
    std::vector<bits128> xs(n), ips(n);
    bits128 prev = {0, 0};
    for (int i = 0; i < n; i++) {
      bits128 ip = {random.bits<uint64_t>() | random.bits<uint64_t>(), random.bits<uint64_t>() | random.bits<uint64_t>()};
      bits128 x;
      switch (random.uniform<int>(0, 8)) {
        case 0: x = ip; break;
        case 1: x = {0, 0}; break;
        case 2: x = {prev.lo & ip.lo, prev.hi & ip.hi}; break;
        case 3: x = {random.bits<uint64_t>() & ip.lo, random.bits<uint64_t>() & ip.hi}; break;
        case 4: x = {(prev.lo ^ (uint64_t(1) << random.uniform<int>(0, 64))) & ip.lo, prev.hi & ip.hi}; break;
        case 5: x = {ip.lo & ~(uint64_t(1) << random.uniform<int>(0, 64)), ip.hi}; break;
        case 6: x = {(uint64_t(1) << random.uniform<int>(0, 64)) & ip.lo, 0}; break;
        default: x = xs[random.uniform<int>(0, i + 1) % (i + 1)]; x = {x.lo & ip.lo, x.hi & ip.hi}; break;
      }
      xs[i] = x; ips[i] = ip; prev = x;
    }
    // Streams live in a vector of words here
    std::vector<uint32_t> words;
    const auto emit = [](void* ctx, const uint32_t w) { static_cast<std::vector<uint32_t>*>(ctx)->push_back(w); };
    struct reader_t { const std::vector<uint32_t>* words; size_t pos; };
    const auto fetch = [](void* ctx) { auto& r = *static_cast<reader_t*>(ctx); return r.pos < r.words->size() ? (*r.words)[r.pos++] : 0u; };
    std::vector<uint8_t> caches(hs_caches_bytes());
    hs_caches_init(reinterpret_cast<hs_caches_t*>(caches.data()));
    {
      hs_encoder_t enc(reinterpret_cast<hs_caches_t*>(caches.data()), emit, &words);
      for (int i = 0; i < n; i++) enc.put(xs[i], ips[i]);
      enc.finish();
    }
    hs_caches_init(reinterpret_cast<hs_caches_t*>(caches.data()));
    reader_t reader{&words, 0};
    hs_decoder_t dec(reinterpret_cast<hs_caches_t*>(caches.data()), fetch, &reader);
    for (int i = 0; i < n; i++) {
      const auto x = dec.get(ips[i]);
      ASSERT_TRUE(x.lo == xs[i].lo && x.hi == xs[i].hi) << "trial " << trial << ", entry " << i;
    }
    // Again through take_run, in rows of varying length as the solver does
    hs_caches_init(reinterpret_cast<hs_caches_t*>(caches.data()));
    reader_t reader2{&words, 0};
    hs_decoder_t dec2(reinterpret_cast<hs_caches_t*>(caches.data()), fetch, &reader2);
    for (int i = 0; i < n;) {
      const int row = std::min(n - i, 1 + random.uniform<int>(0, 7));
      for (int c = 0; c < row;) {
        if (const int run = dec2.take_run(row - c)) {
          for (int j = 0; j < run; j++) {
            ASSERT_TRUE(xs[i+c+j].lo == ips[i+c+j].lo && xs[i+c+j].hi == ips[i+c+j].hi) << "trial " << trial << ", run entry " << i+c+j;
            dec2.push_history(ips[i+c+j]);
          }
          dec2.end_run(ips[i+c+run-1]);
          c += run;
        } else {
          const auto x = dec2.get(ips[i+c]);
          ASSERT_TRUE(x.lo == xs[i+c].lo && x.hi == xs[i+c].hi) << "trial " << trial << ", entry " << i+c;
          c++;
        }
      }
      i += row;
    }
  }
}

// The predictive codec on entries that resemble their neighbors to varying degrees, down to pure noise,
// where rare groups overflow or everything is raw
TEST(predict_roundtrip) {
  Random random(8);
  const auto bits = [&](const int halvings) {  // Each bit set with probability 2^-halvings
    u64x2 x = ~u64x2{};
    for (int i = 0; i < halvings; i++) x &= u64x2{random.bits<uint64_t>(), random.bits<uint64_t>()};
    return x;
  };
  static u64x2 open[2400], known[2400], threat[2400], x[2400], y[2400];
  for (const int trial : range(200)) {
    const int ncols = random.uniform<int>(1, 60), rows = random.uniform<int>(1, 40), n = ncols * rows;
    const int noise = trial % 10, closed = trial / 10 % 4;
    for (const int i : range(n)) {
      open[i] = trial % 7 == 6 && random.uniform<int>(0, 3) ? u64x2{} : ~bits(closed);
      if (closed == 0) open[i] = trial % 3 ? ~u64x2{} : u64x2{};
      known[i] = bits(1) & ~open[i];
      threat[i] = bits(1);
      const u64x2 from = i >= ncols && trial & 1 ? x[i - ncols] : i ? x[i - 1] : bits(1);
      // Half the time noise comes in bursts, so that the sampled plan is wrong for some entries
      const bool burst = trial & 2 && i % 3 != 1;
      x[i] = ((from ^ (burst ? bits(1) : noise ? bits(noise) : u64x2{})) & open[i]) | known[i];
    }
    vector<uint32_t> words(predict_words(n), 0xdeadbeef);
    const int used = predict_encode(n, ncols, open, threat, x, words.data());
    ASSERT_LE(used, predict_words(n));
    // The decoder may read past the end, but must not depend on what is there
    for (int i = used; i < int(words.size()); i++) words[i] = random.bits<uint32_t>();
    predict_decode(n, ncols, open, threat, known, words.data(), y);
    for (const int i : range(n))
      ASSERT_TRUE(!any(x[i] ^ y[i])) << "trial " << trial << ", ncols " << ncols << ", rows " << rows << ", entry " << i;
  }
}

// Hashes of midsolve_internal's results for the boards below.  To check them against midsolve_internal, run
//   build/release/tiled_test DISABLED_goldens
const char* const internal_hashes[] = {
  "a5df989fe69918aeaae4fa71afa7a899864fc24a",  // 18 stones
  "0c2270d2cc6dfab65019e3d14775d8cc1fd9e9b9",  // 20 stones
  "3dd1ac6328cf0db3192ff62d9571d2d7fa4bf9b5",  // 21 stones
  "c127e3bcb87bb22941017fd5bccb313b40fc6168",  // 21 stones
  "eee0882ed3c2dd379b7487b69cacccd94f141dd3",  // 22 stones
  "86ed8b3d883b18bb31bac42c692c49b652a7c956",  // 22 stones
  "2dba69e971d110c8cfbc821f947192069116c62d",  // 21 stones
  "8743511b6603c6c758697d7edc773014c162f9d0",  // 20 stones
  "f6fd90fc8bb3e0e096eee898b353a953df1d0c77",  // 20 stones
  "9b2071208cfac7639ec9d4ac5e073b89eefa13a1",  // 20 stones
  "4c0f971867cebe2e64f0e9e34aad753d917290be",  // 22 stones
  "77e32be76d610d48800e6439817a1ce6fcbc098e",  // 20 stones
};

// Check a solver against internal_hashes
template<class Solve> void check_internal(const Solve& solve) {
  Random random(1234);
  int trial = 0;
  for (const string expected : internal_hashes) {
    tiled_options_t opts;
    opts.prefix = trial % 7;  // 0 means automatic
    opts.threads = trial % 3 == 0 ? 4 : 1;
    opts.merged = trial % 2 == 1;
    // 18 stone boards take several seconds each, too slow for CI to do many, so cover one with threads and
    // keep the rest at 20+ stones
    const int stones = trial == 0 ? 18 : random.uniform<int>(20, opts.threads == 1 ? 24 : 22);
    const auto board = high_board_t::from_board(random_board(random, stones), trial & 1);
    const auto results = solve(board, opts);
    ASSERT_EQ(portable_hash(asarray(results).slice(0, mid_supers_size(board))), expected)
        << "trial " << trial << ", stones " << stones << ", prefix " << opts.prefix << ", merged " << opts.merged;
    trial++;
  }
}

// The tiled solver must reproduce midsolve_internal exactly
TEST(matches_midsolve) {
  check_internal([](const high_board_t board, const tiled_options_t& opts) {
    tiled_stats_t stats;
    const auto results = midsolve_tiled_internal(board, opts, &stats);
    slog("stones %d prefix %d threads %d: peak %.1f MB (arena %.1f MB), entries %lld, %.2f s", board.count(), opts.prefix, opts.threads,
         stats.peak_bytes / double(1 << 20), stats.arena_bytes / double(1 << 20), (long long)stats.entries, stats.seconds);
    return results;
  });
}

TEST(DISABLED_goldens) {
  const auto workspace = midsolve_workspace(18);
  check_internal([&](const high_board_t board, const tiled_options_t&) { return midsolve_internal(board, workspace); });
}

// Random small boards in every configuration, against midsolve_internal
TEST(random_boards) {
  Random random(17);
  const auto workspace = midsolve_workspace(24);
  for (const int trial : range(30)) {
    const int stones = random.uniform<int>(24, 28);
    const auto board = high_board_t::from_board(random_board(random, stones), trial & 1);
    const auto correct = midsolve_internal(board, workspace);
    tiled_options_t opts;
    opts.prefix = random.uniform<int>(0, 9);
    opts.threads = random.uniform<int>(1, 5);
    opts.merged = trial % 5 == 0;
    opts.predict = trial % 7 != 0;
    opts.early_exit = trial % 6 != 0;
    const auto results = midsolve_tiled_internal(board, opts);
    for (const int i : range(mid_supers_size(board)))
      ASSERT_TRUE(!memcmp(&results[i], &correct[i], sizeof(results[i])))
          << "board " << board.raw() << ", child " << i << ", prefix " << opts.prefix << ", threads " << opts.threads
          << ", merged " << opts.merged << ", predict " << opts.predict << ", early_exit " << opts.early_exit;
  }
}

// Boards known to be ties need only one pass
TEST(ties) {
  Random random(23);
  const auto workspace = midsolve_workspace(23);
  int ties[2] = {0, 0}, losses = 0;
  for (int trial = 0; min(ties[0], ties[1]) < 12 || !losses; trial++) {
    const bool middle = trial & 1;
    const auto board = high_board_t::from_board(random_board(random, random.uniform<int>(23, 28)), middle);
    if (board.done()) continue;
    const auto correct = midsolve(board, workspace);
    const int value = get<1>(correct[correct.size() - 1]);  // The board itself comes last
    if (value > 0) continue;
    tiled_options_t opts;
    opts.tie = true;
    opts.prefix = random.uniform<int>(0, 7);
    opts.threads = random.uniform<int>(1, 5);
    opts.merged = trial % 5 == 0;  // Ignored
    opts.predict = trial % 7 != 0;
    const auto values = midsolve_tiled(board, opts);
    ASSERT_EQ(values.size(), correct.size());
    if (value < 0) {  // A loss passed off as a tie is noticed
      ASSERT_EQ(get<1>(values[values.size() - 1]), -1) << "board " << board.raw();
      losses++;
      continue;
    }
    for (const int i : range(values.size()))
      ASSERT_TRUE(values[i] == correct[i]) << "board " << board.raw() << ", middle " << middle << ", entry " << i;
    ties[middle]++;
  }
}

// midsolve_tiled should agree with midsolve at the values level too
TEST(values) {
  Random random(99);
  const auto workspace = midsolve_workspace(20);
  for (const int trial : range(4)) {
    const auto board = high_board_t::from_board(random_board(random, 20 + trial), trial & 1);
    const auto a = midsolve(board, workspace);
    tiled_options_t opts;
    const auto b = midsolve_tiled(board, opts);
    ASSERT_EQ(a.size(), b.size());
    for (const int i : range(a.size()))
      ASSERT_TRUE(a[i] == b[i]);
  }
}

// A 17 stone solve must give the values of all 19*8 = 152 children after placing and rotating.  One board
// is enough here, and the hardest has the best mix of values; tiled_bench --check covers more.
TEST(children17) {
  tiled_options_t opts;
  opts.threads = 8;
  opts.merged = true;
  check17(cases17[3], midsolve_tiled(high_board_t::from_raw(cases17[3].raw), opts));
}

// Check cases17 against midsolves of every placement
TEST(DISABLED_goldens17) {
  const auto workspace = midsolve_workspace(18);
  for (const auto& c : cases17) {
    const auto board = high_board_t::from_raw(c.raw);
    mid_values_t values;
    int value = -1;
    for (const int bit : range(64)) {
      if (!(board.empty_mask() & side_t(1) << bit)) continue;
      for (const auto& v : midsolve(board.place(bit), workspace))
        values.append(v);
      value = std::max(value, get<1>(values[values.size() - 1]));
    }
    values.append(std::make_tuple(board.raw(), value));
    check17(c, values);
  }
}

}  // namespace
}  // namespace pentago
