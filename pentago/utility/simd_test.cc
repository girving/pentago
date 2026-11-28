// Checks of the simd.h helpers.  BUILD also compiles this with PENTAGO_FORCE_SCALAR, as
// simd_scalar_test, so the generic branches get checked too; js_test runs the same checks in wasm.

#include "pentago/utility/simd_check.h"
#include "pentago/utility/log.h"
#include "pentago/utility/test_assert.h"
#include "gtest/gtest.h"
namespace pentago {
namespace {

TEST(simd, check) {
  slog("simd branch: %s", simd_name());
  const int failures = simd_check([](const char* what) { ADD_FAILURE() << "simd check failed: " << what; });
  PENTAGO_ASSERT_EQ(failures, 0);
}

}  // namespace
}  // namespace pentago
