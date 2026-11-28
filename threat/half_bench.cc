// Scratch: halfengine_t vs the superengine, same iterative deepening to a fixed depth, on all
// children of 17 stone boards.  usage: half_bench <max depth> < boards
#include "pentago/cascade/halfengine.h"
#include "pentago/high/board.h"
#include "pentago/search/superengine.h"
#include "pentago/search/supertable.h"
#include "pentago/utility/wall_time.h"
#include <cstdio>
#include <cstdlib>
using namespace pentago;
#include <unordered_map>
#include <signal.h>
#include <sys/time.h>
#include <mach-o/dyld.h>
static uint64_t pc_samples[1 << 20];
static volatile sig_atomic_t npc = 0;
static void on_prof(int, siginfo_t*, void* uc) {
  const int i = npc;
  if (i < (1 << 20)) {
    pc_samples[i] = ((ucontext_t*)uc)->uc_mcontext->__ss.__pc;
    npc = i + 1;
  }
}
static void start_pcprof() {
  struct sigaction sa = {};
  sa.sa_sigaction = on_prof;
  sa.sa_flags = SA_SIGINFO | SA_RESTART;
  sigaction(SIGPROF, &sa, nullptr);
  const itimerval t = {{0, 100}, {0, 100}};  // 10 kHz
  setitimer(ITIMER_PROF, &t, nullptr);
}
static void dump_pcprof(const char* file) {
  const itimerval z = {};
  setitimer(ITIMER_PROF, &z, nullptr);
  std::unordered_map<uint64_t,int> h;
  for (int i = 0; i < npc; i++) h[pc_samples[i]]++;
  FILE* f = fopen(file, "w");
  // Slide of the main image, so addresses can be mapped back to the binary's own addresses
  fprintf(f, "slide %llx\n", (unsigned long long)_dyld_get_image_vmaddr_slide(0));
  for (const auto& [pc, n] : h) fprintf(f, "%llx %d\n", (unsigned long long)pc, n);
  fclose(f);
}


int main(int argc, char** argv) {
  const int max_depth = atoi(argv[1]);
  const bool only_new = getenv("ONLY_NEW");
  if (getenv("PCPROF")) start_pcprof();
  init_supertable(22, false);
  halfengine_t engine(22);
  double t_old = 0, t_new = 0;
  int n = 0, settled = 0;
  unsigned long long raw;
  while (scanf("%llu", &raw) == 1) {
    const auto board = high_board_t::from_raw(raw);
    for (const int c : range(64)) {
      if (!(board.empty_mask() >> c & 1)) continue;
      const auto placed = board.place(c);
      if (placed.done()) continue;
      for (const int r : range(8)) {
        const auto child = placed.rotate(r >> 1, r & 1 ? 1 : -1);
        if (child.done()) continue;
        const side_t s0 = child.side(child.turn()), s1 = child.side(!child.turn());
        const board_t b = flip_board(child.board(), child.turn());
        const int full = 36 - child.count();
        int v_old = 2, v_new = 2;
        auto t0 = wall_time();
        for (int d = 1; d <= min(full, max_depth) && v_old == 2 && !only_new; d++) {
          if (d & 1 || d == full) if ((super_evaluate(true, d, b, Vector<int,4>()) & 3) == 2) v_old = 1;
          if (v_old == 2 && (!(d & 1) || d == full)) if ((super_evaluate(false, d, b, Vector<int,4>()) & 3) == 0) v_old = -1;
        }
        t_old += (wall_time() - t0).seconds();
        t0 = wall_time();
        for (int d = 1; d <= min(full, max_depth) && v_new == 2; d++) {
          if (d & 1 || d == full) if (engine.evaluate(true, d, s0, s1)) v_new = 1;
          if (v_new == 2 && (!(d & 1) || d == full)) if (!engine.evaluate(false, d, s0, s1)) v_new = -1;
        }
        t_new += (wall_time() - t0).seconds();
        GEODE_ASSERT(only_new || v_old == v_new);
        n++, settled += v_new != 2;
      }
    }
  }
  printf("children %d settled %d: superengine %.2f s, halfengine %.2f s, ratio %.2f\n", n, settled, t_old, t_new, t_old / t_new);
  if (getenv("PCPROF")) dump_pcprof(getenv("PCPROF"));
  return 0;
}
