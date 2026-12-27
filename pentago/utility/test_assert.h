// Integer-safe test assertions that handle mixed signed/unsigned correctly
#pragma once

#include "pentago/utility/tests.h"
#include <type_traits>
#include <utility>

namespace pentago {

template<class T> constexpr bool is_safe_integer_v =
    std::is_integral_v<T> && !std::is_same_v<T, bool>;

template<class A, class B> bool safe_cmp_eq(const A& a, const B& b) {
  if constexpr (is_safe_integer_v<A> && is_safe_integer_v<B>) return std::cmp_equal(a, b);
  else return a == b;
}
template<class A, class B> bool safe_cmp_lt(const A& a, const B& b) {
  if constexpr (is_safe_integer_v<A> && is_safe_integer_v<B>) return std::cmp_less(a, b);
  else return a < b;
}
template<class A, class B> bool safe_cmp_gt(const A& a, const B& b) {
  if constexpr (is_safe_integer_v<A> && is_safe_integer_v<B>) return std::cmp_greater(a, b);
  else return a > b;
}
template<class A, class B> bool safe_cmp_le(const A& a, const B& b) {
  if constexpr (is_safe_integer_v<A> && is_safe_integer_v<B>) return std::cmp_less_equal(a, b);
  else return a <= b;
}
template<class A, class B> bool safe_cmp_ge(const A& a, const B& b) {
  if constexpr (is_safe_integer_v<A> && is_safe_integer_v<B>) return std::cmp_greater_equal(a, b);
  else return a >= b;
}

}  // namespace pentago

// Statement expressions, so that an assertion can be the body of an if with an else
#define PENTAGO_ASSERT2(a, b, op, nop) ({ \
  ASSERT2(a, b, ([](const auto& x, const auto& y) { return pentago::op(x, y); }), nop); })
#define PENTAGO_ASSERT_EQ(a, b) PENTAGO_ASSERT2(a, b, safe_cmp_eq, "!=")
#define PENTAGO_ASSERT_LT(a, b) PENTAGO_ASSERT2(a, b, safe_cmp_lt, ">=")
#define PENTAGO_ASSERT_GT(a, b) PENTAGO_ASSERT2(a, b, safe_cmp_gt, "<=")
#define PENTAGO_ASSERT_LE(a, b) PENTAGO_ASSERT2(a, b, safe_cmp_le, ">")
#define PENTAGO_ASSERT_GE(a, b) PENTAGO_ASSERT2(a, b, safe_cmp_ge, "<")
