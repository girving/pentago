// The cascade's production use: children() of real 17 stone positions, checked against stored values.
// Which stage settles a placement, and whether children() gives up, depends on timing, so every case
// asserts only that the cascade either gives up or is exactly right.

#include "pentago/cascade/cascade.h"
#include "pentago/mid/cases17.h"
namespace pentago {
namespace {

// Returns whether children() completed, checking its values if so
bool check(cascade_t& cascade, const case17_t& c) {
  mid_values_t values;
  if (!cascade.children(high_board_t::from_raw(c.raw), values))
    return false;
  check17(c, values);
  return true;
}

TEST(children17) {
  cascade_t fast;  // Default options, as in the web client
  cascade_options_t options;
  options.super_seconds = options.tie_seconds = 0.001;
  options.children_seconds = 0.01;
  options.max_dense = 1;
  cascade_t hurried(options);  // As if on a much slower machine
  int settled = 0;
  for (const auto& c : cases17) {
    settled += check(fast, c);
    check(hurried, c);
  }
  PENTAGO_ASSERT_GE(settled, 2);  // Not vacuous: the client's options settle the easy boards
}

}  // namespace
}  // namespace pentago
