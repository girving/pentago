// Very simple testing infrastructure
//
// Copied from https://github.com/girving/mandelbrot (tests.h), plus ASSERT_GT, ASSERT_DEATH, SCOPED_TRACE,
// DISABLED_ tests, and comparisons of types without <<.  Asserts work in any function called from a
// test, and take extra output via <<.
#pragma once

#include "pentago/utility/format.h"
#include "pentago/utility/noncopyable.h"
#include <exception>
#include <functional>
#include <iostream>
#include <string>
namespace pentago {

using std::cout;
using std::exception;
using std::function;
using std::ostream;
using std::string;

int register_test(const char* name, void (*test)());
void test_throw(const function<bool()>& f, const char* sx, const char* se, const char* function, const int line);
void test_death(const function<void()>& f, const string& message,
                const char* sx, const char* function, const int line);
void test_failed(const char* function, const int line, const string& message);
struct test_error : public exception {};

// Tests whose names start with DISABLED_ run only if named on the command line
#define TEST(name) \
  static void name##_test(); \
  __attribute__((unused)) const int name##_ignored = register_test(#name, name##_test); \
  void name##_test()

struct die_on_assign_t {
  void operator=(const ostream&) { cout << std::endl; throw test_error(); }
};

// Print extra context if a test fails while this is in scope
struct scoped_trace_t : public noncopyable_t {
  const string message;
  const int exceptions;
  scoped_trace_t(const string& message);
  ~scoped_trace_t();
};
#define SCOPED_TRACE(message) const scoped_trace_t scoped_trace(message)

template<class X> static inline bool
test_bool(const char* sx, X&& x, const bool y, const char* function, const int line) {
  const bool r = bool(x) == y;
  if (!r)
    test_failed(function, line, tfm::format("%s != %s", sx, y ? "true" : "false"));
  return r;
}

// Failed comparisons print their arguments, or just ? for types without <<
template<class X> static inline string test_str(const X& x) {
  if constexpr (requires(ostream& out) { out << x; })
    return tfm::format("%s", x);
  else
    return "?";
}

template<class X,class Y,class Op> static inline bool
test_compare(const char* sx, X&& x, const char* sy, Y&& y, Op&& op, const char* nop,
             const char* function, const int line) {
  const bool r = op(x, y);
  if (!r)
    test_failed(function, line, tfm::format("%s %s %s (%s %s %s)", sx, nop, sy, test_str(x), nop, test_str(y)));
  return r;
}

#define ASSERT2(x, y, op, nop) \
  if (test_compare(#x, (x), #y, (y), op, nop, __FUNCTION__, __LINE__)); \
  else die_on_assign_t() = cout

#define ASSERT_TRUE(x) if (test_bool(#x, (x), true, __FUNCTION__, __LINE__)); else die_on_assign_t() = cout
#define ASSERT_FALSE(x) if (test_bool(#x, (x), false, __FUNCTION__, __LINE__)); else die_on_assign_t() = cout

#define ASSERT_EQ(x, y) ASSERT2(x, y, std::equal_to(), "!=")
#define ASSERT_NE(x, y) ASSERT2(x, y, std::not_equal_to(), "!!=")
#define ASSERT_LE(x, y) ASSERT2(x, y, std::less_equal(), "!<=")
#define ASSERT_LT(x, y) ASSERT2(x, y, std::less(), "!<")
#define ASSERT_GT(x, y) ASSERT2(x, y, std::greater(), "!>")

// Require x to throw e or something derived from it
#define ASSERT_THROW(x, e) \
  test_throw([&]() { try { x; } catch (const e&) { return true; } return false; }, \
             #x, #e, __FUNCTION__, __LINE__)

// Require x to exit with an error, printing something containing message to stderr
#define ASSERT_DEATH(x, message) \
  test_death([&]() { x; }, message, #x, __FUNCTION__, __LINE__)

}  // namespace pentago
