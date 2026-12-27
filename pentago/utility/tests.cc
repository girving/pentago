// Very simple testing infrastructure

#include "pentago/utility/tests.h"
#include "pentago/utility/debug.h"
#include "pentago/utility/log.h"
#include "pentago/utility/wall_time.h"
#include <cmath>
#include <sys/wait.h>
#include <tuple>
#include <unistd.h>
#include <unordered_set>
#include <vector>
namespace pentago {

using std::tuple;
using std::unordered_set;
using std::vector;

typedef vector<tuple<string,function<void()>>> Tests;
static Tests& tests() { static Tests tests; return tests; }

int register_test(const char* name, void (*test)()) {
  tests().emplace_back(name, test);
  return 0;
}

// See https://stackoverflow.com/questions/2616906/how-do-i-output-coloured-text-to-a-linux-terminal
static string color(const string& s, const int color) { return tfm::format("\033[%dm%s\033[0m", color, s); }
static string red(const string& s) { return color(s, 31); }
static string green(const string& s) { return color(s, 32); }
static string blue(const string& s) { return color(s, 34); }

void test_failed(const char* function, const int line, const string& message) {
  slog("%s %s", red(tfm::format("%s:%d:", function, line)), message);
}

void test_throw(const function<bool()>& f, const char* sx, const char* se, const char* function, const int line) {
  try {
    if (f())  // True if the expected exception was caught
      return;
  } catch (const exception& e) {
    test_failed(function, line, tfm::format("%s threw %s, not %s", sx, typeid(e).name(), se));
    throw test_error();
  }
  test_failed(function, line, tfm::format("%s didn't throw %s", sx, se));
  throw test_error();
}

void test_death(const function<void()>& f, const string& message,
                const char* sx, const char* function, const int line) {
  // Run f in a child process, with stderr going to a pipe
  fflush(stdout);
  int fds[2];
  GEODE_ASSERT(!pipe(fds));
  const pid_t pid = fork();
  GEODE_ASSERT(pid >= 0);
  if (!pid) {
    dup2(fds[1], 2);
    try { f(); } catch (...) {}
    _exit(0);  // Surviving and throwing both count as not dying
  }
  close(fds[1]);
  string error;
  char buffer[1024];
  for (ssize_t n; (n = read(fds[0], buffer, sizeof(buffer))) > 0;)
    error.append(buffer, n);
  close(fds[0]);
  int status;
  GEODE_ASSERT(waitpid(pid, &status, 0) == pid);
  if (!status)
    test_failed(function, line, tfm::format("%s didn't die", sx));
  else if (error.find(message) == string::npos)
    test_failed(function, line, tfm::format("%s died with '%s', not '%s'", sx, error, message));
  else
    return;
  throw test_error();
}

scoped_trace_t::scoped_trace_t(const string& message)
  : message(message), exceptions(std::uncaught_exceptions()) {}

scoped_trace_t::~scoped_trace_t() {
  if (std::uncaught_exceptions() > exceptions)
    slog("%s %s", red("  trace:"), message);
}

static int run_tests(const vector<string>& args) {
  const auto& tests = pentago::tests();
  const unordered_set<string> chosen(args.begin() + 1, args.end());
  const auto skip = [&chosen](const string& name) {
    return chosen.size() ? chosen.find(name) == chosen.end() : name.starts_with("DISABLED_");
  };

  // Run a subset of the tests if meson.build splits this binary into shards, dealing them out round-robin
  const auto env = [](const char* name, const int missing) { const char* s = getenv(name); return s ? atoi(s) : missing; };
  const int shards = env("TEST_TOTAL_SHARDS", 1), shard = env("TEST_SHARD_INDEX", 0);
  GEODE_ASSERT(0 <= shard && shard < shards);

  const auto count = [](const int n) { return tfm::format("%d %s", n, n == 1 ? "test" : "tests"); };
  wall_time_t total;
  slog("%s %s: %s", green("[==========]"), args[0], count(tests.size()));

  // Log skipped tests
  for (const auto& [name, test] : tests)
    if (skip(name))
      slog("%s %s", blue("[   SKIP   ]"), name);

  // Run non-skipped tests
  int passed = 0, ticket = 0;
  vector<string> failed;
  for (const auto& [name, test] : tests) {
    if (skip(name) || ticket++ % shards != shard) continue;
    slog("%s %s", green("[ RUN      ]"), name);
    const auto start = wall_time();
    bool good;
    try {
      test();
      good = true;
    } catch (const test_error& e) {
      good = false;
    } catch (const exception& e) {
      slog("  %s %s, %s", red("exception:"), typeid(e).name(), e.what());
      good = false;
    }
    const auto elapsed = wall_time() - start;
    total += elapsed;
    slog("%s %s (%d ms)", good ? green("[       OK ]") : red("[  FAILED  ]"),
         name, int(rint(elapsed.milliseconds())));
    if (good) passed++;
    else failed.push_back(name);
  }

  // Finish up
  slog("%s %s ran (%d ms total)", green("[==========]"), count(passed + failed.size()),
       int(rint(total.milliseconds())));
  slog("%s %s", green("[  PASSED  ]"), count(passed));
  if (failed.size()) {
    slog("%s %s", red("[  FAILED  ]"), count(failed.size()));
    for (const auto& name : failed)
      slog("%s %s", red("[  FAILED  ]"), name);
  }
  return failed.size() ? 1 : 0;
}

}  // namespace pentago
using namespace pentago;

int main(int argc, char** argv) {
  try {
    return run_tests({argv, argv + argc});
  } catch (const exception& e) {
    die("%s", e.what());
  }
}
