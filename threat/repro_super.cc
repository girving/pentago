// Scratch: find a minimal pair of superengine runs reproducing the supertable inconsistency
#include "pentago/cascade/cascade.h"
#include "pentago/search/supertable.h"
#include "pentago/utility/exceptions.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace pentago;

int main(int argc, char** argv) {
  const auto board = high_board_t::from_raw(strtoull(argv[1], 0, 10));
  cascade_t cascade;
  std::vector<high_board_t> kids;
  for (const int c : range(64)) {
    if (!(board.empty_mask() >> c & 1)) continue;
    const auto placed = board.place(c);
    if (placed.done()) continue;
    for (const int r : range(8)) {
      const auto child = placed.rotate(r >> 1, r & 1 ? 1 : -1);
      if (!child.done()) kids.push_back(child);
    }
  }
  // Find the failing call
  clear_supertable();
  int fail = -1;
  for (int i = 0; i < int(kids.size()) && fail < 0; i++) {
    try { cascade.superengine(kids[i], 0.3); } catch (const RuntimeError&) { fail = i; }
  }
  printf("failing child %d of %zu: %s\n", fail, kids.size(), kids[fail].name().c_str());
  if (fail < 0) return 0;
  // Is a single earlier child enough?
  for (int e = 0; e < fail; e++) {
    clear_supertable();
    cascade.superengine(kids[e], 0.3);
    try { cascade.superengine(kids[fail], 0.3); } catch (const RuntimeError&) {
      printf("pair: %s then %s\n", kids[e].name().c_str(), kids[fail].name().c_str());
      return 0;
    }
  }
  printf("no single earlier child suffices\n");
  return 0;
}
