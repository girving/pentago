# Pentago

A massively parallel solver for the board game Pentago. Results at perfect-pentago.net.

## Build

Meson, in the style of ~/mandelbrot: one top level `meson.build` lists every C++ target.

    ./setup                                   # Configure build/{debug,release} (wipes build/)
    meson compile -C build/release            # Build everything, wasm and web client included
    meson test -C build/release               # Run all tests
    meson test -C build/release children17    # Run one test binary (children17_test)
    meson test -C build/release 'tiled_*'     # Run every shard of a sharded one (tiled_test)
    build/release/tiled_test name1 name2      # Run specific tests within a binary, from the repo root

Always test `build/release`: some tests are slow without optimizations. Plain `meson setup <dir>` is also
a release build (-O2, `NDEBUG`).

- System libraries (zlib, liblzma, libcurl, libcrypto, and optionally MPI) come from Homebrew, macOS, or
  apt. Without MPI, `endgame-mpi` and `mpi_test` are silently left out.
- snappy, xz's sources (for `xz.wasm`), and esbuild are pinned with checksums in
  `subprojects/*.wrap`, with their build files in `subprojects/packagefiles`. The first setup downloads
  them; after that builds work offline. A new worktree can copy `subprojects/packagecache` instead.
- Meson has no globs: add new `.cc` files to `meson.build` (headers are found automatically).
- Generated tables are in `build/release/pentago/base/gen`; the only `meson.build` files in
  subdirectories are there (so the includes work), `pentago/blocks`, `web/client`, `web/server`,
  and `web/worker`.

In Claude remote containers (claude.ai/code), run `bin/sandbox-setup` once first: it installs meson, the
libraries, clang/lld, and MPI, and clones snappy, which the container's network proxy blocks.

## CI (.github/workflows/build.yml)

- `ubuntu-latest` (Ubuntu 26.04 since 2026-11) compiles natively with GCC 15 and builds wasm with
  apt clang 21, so anything in the wasm source set must compile under both. Guard clang-only
  builtins with `__has_builtin` and give GCC a fallback (`__builtin_elementwise_popcount` is clang
  19+, `__builtin_reduce_min` has no GCC equivalent). GCC also rejects exported structs with anonymous-namespace members
  (`-Wsubobject-linkage`) and `memset` of non-trivial types (`-Wclass-memaccess`).
- The runner's CPU varies by job: AMD Zen 3 (AVX2 only), Zen 4 or 5, or Intel Emerald or Granite
  Rapids (AVX-512), so CI is the only place GCC's AVX-512 code generation runs. GCC 14 and 15
  miscompile `if (c) v |= w` loops on vector types there, which `meson.build` works around with
  `-fno-tree-loop-if-convert`.
- The runner is roughly 5x slower than the dev Mac for single threaded work (tiled_test: 20 s
  locally, 107 s there). Keep a test with a 300 s timeout under about 60 s locally, or give it
  a 900 s one in `meson.build`.
- CI test times aren't benchmarks: the CPU differs per run and the test step runs tests in parallel,
  so a test's time can double between runs with no code change (benchmark_test: 8 s, then 16 to 22 s,
  while taking 4 to 7 s alone). To time x86, build old and new binaries in one job (they
  link our code statically, so copies run) and alternate them; a matrix of several jobs covers several CPUs.
- A test that runs out its whole budget on CI but finishes quickly here is more likely a hang than
  slowness. Thread startup races in particular never reproduce on this Mac; reproduce them by
  temporarily delaying worker startup (e.g. a `sleep_for` at the top of the worker loop).

## Branches

- Older deleted branches live on as `archive/<name>` tags. Branches whose work is on main, and
  temporary `claude/*` session branches, are deleted without a tag.
- git-annex is retired: it held the old `data/` run outputs, whose symlinks left main in 2026-04.
  Its branches are `archive/git-annex` and `archive/synced-git-annex`, and the file contents stay in
  `gs://pentago-annex`, named by SHA-256.

## Project structure

- `pentago/utility/` — general utilities (threads, arrays, memory, etc.)
- `pentago/base/` — core game logic (boards, moves, symmetries, scoring)
- `pentago/search/` — forward tree search
- `pentago/data/` — file I/O, compression, serialization
- `pentago/end/` — backward endgame solver (retrograde analysis)
- `pentago/mid/` — midgame solver: dense midsolve for 18+ stones, tiled compressed solver (`tiled.h`)
  for 16 and 17 stones in a few hundred MB, threaded, whose largest slices use the predictive codec
  in `predict.h` (except in merged mode, which is faster but needs up to twice the memory)
- `pentago/cascade/` — exact values of 18+ stone boards by cheap provers first: a halfsuper_t forward
  search (`halfengine.h`), then an undo-strategy tie prover (`tie.h`), then midsolve. `children()`
  does a 17 stone board and all its children, or gives up so the client falls back to the tiled solver
- `pentago/high/` — high-level public API
- `pentago/mpi/` — MPI distributed computation
- `pentago/shard/` — shuffled ML training shards of win/tie/loss values (slices 0-17, in
  gs://pentago-shards): the sharder, `iterate` for streaming them, and `strip` for dropping slices
- `pentago/gcs/` — Google Cloud Storage client (libcurl, service account JWT) used by the sharder and `convert`
- `subprojects/` — pinned external dependencies: meson wraps and build files
- `third_party/` — tinyformat, and freestanding libc++ headers for the wasm builds
- `pentago/blocks/` — recompressed values for fast single lookups: file format (`format.md`), codec, its
  trained model, the wasm decoder, and `convert`, which makes the files
- `web/worker/` — Cloudflare worker that answers lookups from R2
- `web/server/` — the older Node.js backend (Google Cloud Functions), whose board code the worker shares
- `web/client/` — JavaScript + WebAssembly frontend

## IMPORTANT: Do not commit until the user has reviewed the code

Always wait for explicit user approval before running `git commit`. Show the
user what changed and let them review. Never auto-commit after implementing,
even if all tests pass.

## Build conventions

- C++20, `-Wall -Werror`
- Compiler flags are set at the top of `meson.build`, split into Clang (macOS) and GCC (Linux)
- Use `tfm::format` (tinyformat), not bare `format`
- Prefer fixing root causes over suppressing warnings
- Preserve existing comments when rewriting files — don't silently delete comments, speed logs, or explanatory notes
- Don't add includes speculatively — only if the build actually fails
- System includes go after project includes, sorted alphabetically
- Mark const arguments as const
- In tests, use `PENTAGO_ASSERT_EQ/LT/GT/LE/GE` instead of `ASSERT_EQ` etc. to avoid sign-compare and dangling-else warnings
- Tests use our own tiny layer, `pentago/utility/tests.h` (copied from ~/mandelbrot): `TEST(name)`, asserts
  that throw and take extra output via `<<`, `SCOPED_TRACE`, and `DISABLED_` names, which run only when
  named. Test names must be unique within a file.
- Never use `std::` prefix when a `using` declaration suffices
- Prefer `Array`/`RawArray` over `vector` for POD types
- Even trivial destructors should be declared in the header and defined in the .cc to reduce code size
- Order function arguments with slowly-varying parameters first
- Use unnamed namespaces for file-local types; use `static` for file-local functions
- Do not commit until the user has reviewed the code
- SIMD goes through `pentago/utility/simd.h`: GCC/clang vector types (`u64x4` etc.) plus helpers whose
  per-target branches (AVX2/SSE4, Neon, wasm SIMD, generic) live only there, so other code has no
  intrinsics or target `#if`s. Targets come from `-march=native` and `-msimd128`; no
  `__attribute__((target(...)))`. Where a tuned AVX2 loop picked an instruction, the helper's AVX2 branch
  keeps it. Add a check to `simd_check.h` for every new helper: it runs natively, with
  `PENTAGO_FORCE_SCALAR` (`simd_scalar_test`), and in wasm (`simd_test` in `js_test.cc`, run by `unit.js`).
- simd.h gotchas: the wide types are only 16 byte aligned, so never pass them by reference through a
  deduced template (`auto&`), which claims their natural 32/64 byte alignment (clang's
  `-Walign-mismatch` catches it, but only when targeting x86); pass by value or through `void*`. GCC 16
  on arm64 crashes on `aligned(16)` before `may_alias` in a 128 bit vector typedef, and GCC can't mangle
  `typeof` in a template signature.
- This Mac is arm64 (Apple M5 Pro), so native builds here take the Neon branches. x86 branches can be
  compiled here (`/usr/bin/clang++ -target x86_64-apple-macos13 -march=haswell`) but not run natively
  (no Rosetta). To run them, use colima's docker: in an arm64 `ubuntu:26.04` container,
  `g++-x86-64-linux-gnu` (versions 11 to 16 as `g++-N-x86-64-linux-gnu`) cross compiles with `-static`
  and `qemu-x86_64` (from `qemu-user`) runs AVX2 code. No QEMU emulates AVX-512, so for CI's AVX-512
  build read the assembly. Estimate x86 speed with Homebrew's `llvm-mca` on that assembly (replace
  `LCPI` constant pool operands with a register first).
- Don't allocate large intermediate buffers when direct access suffices
- Merge consecutive `GEODE_ASSERT`s into one (each assert has overhead, so `GEODE_ASSERT(a && b)` is better than two separate calls)
- Validate untrusted input upfront (e.g. assert stream lengths sum correctly) rather than clamping during use
- When changing a serialization format, commit the format change first with determinism hashes, then optimize — hashes must not change during optimization
- `-march=native` is already set in `meson.build`
- Simplify loops: iterate over containers directly instead of indices into them, and avoid intermediate variables when the expression is clear (e.g. `for (const auto& r : readers)` not `for (const int i : range(readers.size())) { ... readers[i] ... }`)

## Scratch files

Write scratch/throwaway C++ programs to `tmp/` in the repo (not `/tmp`). The sandbox allows writing within the repo but blocks `/tmp/claude-1000` for `g++` output. Compile and run from there:

    g++ -O2 -std=c++20 -march=native -o tmp/foo tmp/foo.cc && tmp/foo

## Profiling

Use `perf` for line-level profiling. Requires `sudo sysctl kernel.perf_event_paranoid=-1` first (sandbox blocks this, so the user must run it via `!`). Then:

    perf record -g -o /tmp/claude-1000/perf.data build/release/some_test name
    perf annotate -i /tmp/claude-1000/perf.data -s 'pentago::function_name' --stdio
    perf report -i /tmp/claude-1000/perf.data --stdio --sort=symbol --no-children

The `perf record` command must run with `dangerouslyDisableSandbox: true` in Claude Code. `perf report` and `perf annotate` can run inside the sandbox.

On macOS, `sample <pid> <seconds> -file out.txt` gives a call tree and a "sort by top of stack" list. For
wasm, build `mid.wasm` without `--strip-all` (so it keeps function names) and run node with
`--cpu-prof`.

## SIMD optimization lessons

- On Cascade Lake (where the rANS code was tuned), `vpmulld` (mullo_epi32) is **10 cycles latency** — the dominant bottleneck in rANS encode/decode. On Zen2+ it's 5 cycles.
- `permutevar8x32` (3c) is better than `cmpeq`+`blendv` chains for 3-element table lookups. Don't try to replace it with comparison-based selection — more ops at lower latency still loses.
- Derive values instead of looking them up when cheap: e.g. `xmax = freq << 17` saves one permutevar.
- For encoder renorm (emit bytes), SIMD extract+blend beats scalar spill/reload because state8 feeds directly into the encode step.
- For decoder renorm (read bytes), scalar spill/reload beats SIMD cmpeq/blend per lane — the byte reads are inherently scalar anyway.
- Scatter-write to precomputed offsets (8 indexed byte stores per group) is cheaper than a bulk 160-byte transpose pass. Same for scatter-read on the encoder side.
- Benchmark with min-of-N iterations (N=10) for stable numbers. Single runs have ~15% noise on this machine.
- `#pragma GCC unroll N` is critical for loops over `constexpr` arrays in SIMD code — GCC won't constant-fold array indices through unrolled iterations without it. Measured 44% speedup for forward8.
- Write tests that measure the actual use case, not proxy metrics. E.g. batch diversity (how many distinct positions per training batch) is more relevant than chi-squared uniformity for ML training quality.
- Check `uptime` before timing anything: other builds often run on this machine, and a load average
  above the core count makes single runs vary by 30% or more. Alternate the binaries under
  comparison rather than running all of one and then all of the other.
- Profile with `perf annotate` before guessing at bottlenecks — intuition about what's slow is often wrong (e.g. the 160-byte transpose was assumed cheap but was 15% of decoder time).

## Settled design decisions (don't re-investigate)

- **Forward search for 18+ stone boards is a dead end; the backward midsolve (`pentago/mid`) stays.**
  Re-examined in 2026 and the original rejection holds for structural reasons, not old-engine
  inefficiency. From an 18-stone root there are 86.6M downstream positions (rotations abstracted)
  vs 18! = 6.4e15 raw tree leaves, so the DAG collapses the tree by ~10^11 while best-case
  alpha-beta only collapses it by ~10^8 (sqrt(18!) = 80M leaves, about the size of the whole DAG).
  The midsolve visits every position via a perfect hash-free combinatorial index at ~18 ns per
  position per pass covering 128 rotation states; a forward node (superstandardize, hashed TT,
  super win detection) costs 100-1000x more, so forward only wins when it visits under ~1% of
  positions. Random boards do; boards on best-play lines don't, because a node is cut only when
  all 128 rotation states are decided and different rotations want different refutations, so the
  proof DAG approaches the full reachable set. Ties also need two proofs. df-pn, a lazy top-down
  memoized midsolve, forward-then-midsolve hybrids (18 children x 29.6M positions = 6x the root
  sweep), and threat-space search all fail on the same tail. Real speedups are parallelizing the
  backward sweep (outer `s0` loop in `midsolve_loop` is embarrassingly parallel per slice; Web
  Workers or a WebGPU port of the existing Metal kernel). Since 2026-11 the client solves 17 stone
  boards itself (cascade first, then the threaded tiled solver), and since
  2026-12 16 stone boards too (tiled solver), so the backend reads only slices up to 16. Slices 17 and 18
  are deleted everywhere.

## Lookup worker (web/worker)

- Answers `https://perfect-pentago.net/backend/<board>` from block files in the R2 bucket `pentago`, with the
  same responses as `web/server`. It is part of the site's one Cloudflare worker, so `web/client/deploy`
  publishes it (`web/client/wrangler.jsonc` has its bindings).
- **Costs are bounded by design, so keep them so**: the free plan stops at 100,000 requests a day, and every
  R2 read is first counted by one of 16 `Lookups` Durable Objects, which allow 300,000 a day in total to stay
  within R2's 10 million free reads a month. Past that, uncached lookups get a 503 until midnight UTC.
  Retries count too. Durable Objects also stop, rather than cost money, past the free plan's 13,000 GB-s a day.
- There are 16 objects because each does only about 6 R2 reads at a time: with one, 25 lookups at once took 32 s
  each. An object does the whole lookup, because the free plan gives a worker only 10 ms of CPU per request
  (waiting is free) but a Durable Object 30 s. They are placed near the bucket (western North America): from
  across the Pacific, lookups done in the worker took 2.8 s at the median, and in an object 0.9 s.
- **Response time is nearly all R2 reads.** Measured from an object, a read of an index entry takes about 100 ms and
  one of data about 300 ms, whether it is 1.5 KB or 1 MB. So lookups of more than 6 blocks are shared by two
  objects (0.8 s); sharing among more doesn't help, and nor would storing blocks in larger groups.
- Cloudflare's CPUs are about 4 times slower than the dev Mac's at SIMD, and JavaScript there is 10 to 20
  times slower, even once warm. So time changes there, not in node (`wrangler tail --format json` gives
  `cpuTime`). A lookup takes about 10 ms of CPU per object at the median, up to about 45 ms.
- A lookup reads two ranges per 8^4 block, 21 on average and 46 at most in tests. A board about to rotate always
  needs just one block, since rotating a quadrant only changes the local rotation.
- Workers run even for cached responses, so `backend.js` uses the Cache API itself, keyed by canonical board.
- `pentago/blocks/codec.h` and `model.bin` are part of the file format: any change to the codec's arithmetic
  makes the files in R2 unreadable. `convert_test` pins a hash of the encoder's output.
- `convert` rereads every chunk it writes. All of slices 0-16 take 48 Arm Neoverse N1 cores about 5 hours; run
  it on a Google Cloud machine in us-central1 with `--credentials metadata`, as the input is there. A slice
  can't be resumed, so expect to lose work on spot machines.
- Tests: `meson test -C build/release worker_unit`. To run the real worker locally, `wrangler dev --local` in a
  directory from `web/client/stage`, after filling its simulated bucket with
  `wrangler r2 object put pentago/slice-N.blocks --file ... --local`.

## Web server (web/server)

- Replaced by `web/worker`, which nothing on the site bypasses any more: the old Firebase copy, which visitors with
  old DNS data still reach, redirects `/backend` to the worker's `workers.dev` address. To be turned off. It is the
  1st gen function `pentago` in project `naml-148801`, at `cloudfunctions.net/pentago/<board>`; `board_name` in
  `index.js` strips the `/backend` prefix that Firebase used to send.
- **Zero npm dependencies, by design.** Auth (`auth.js`), HTTP (`request.js`), logging (`log.js`), the
  LRU cache (`lru.js`), and xz decoding (`xz.js` + meson-built `xz.wasm`) are all small in-repo modules.
  Don't add packages; extend these instead. `package.json` stays because Cloud Functions requires it.
- The original format's slices 0-16 (873 GB) are in two Google buckets with identical contents,
  `pentago-us-central1`, which this server and `convert` read, and `pentago-archive` (Archive class: about $44 to
  read it all back).
- `make test` runs the offline suite, `make test-all` adds lookups against the real bucket (needs
  `gcloud auth application-default login`). Both build `xz.wasm` via meson first.
- `./deploy` needs a gcloud project: set `CLOUDSDK_CORE_PROJECT` to the project of the service account
  in `deploy` (the local gcloud config has no default). Cloud Functions gen1 installs only
  `dependencies`, never devDependencies, and ships its own functions-framework.
  `gcloud meta list-files-for-upload .` shows exactly what a deploy uploads.
- Smoke test a deploy with boards the function has never served (responses carry a one-year
  cache-control, so repeats may not reach the function), compare against a local `Values.values`
  run, and read `gcloud functions logs read pentago --region us-central1`.
- Add ad hoc checks to `unit.js` as permanent tests when generally useful; `token_source` takes
  `{adc, metadata_host}` options so tests never touch global environment.
- `maxSlice` in `values.js` is 16, and boards that need a deeper slice (`slice_needed`) get a 400
  ("computed locally"). That leaves 15 or fewer stones, plus 16 about to rotate, exactly what the client
  looks up (`remote` in `app.js`). The site no longer reads slice 17, which was
  deleted from both buckets on 2026-12-28.
- Cost exposure: the function is public; `--max-instances` in `deploy` is the spend bound (gen1
  serves one request per instance). Slices 15-16 are Coldline, so cache-miss floods cost retrieval
  plus 2.5x per-op fees. A kill switch that only revokes `allUsers` invoker on the function (not
  billing) was discussed but not built.

## Web client (web/client)

- Hosted on Cloudflare since 2026-12-28 (moved from Firebase, which has no spending cap): static files are
  free and unmetered, and only `/backend` runs the Worker, which on the free plan fails past 100,000
  requests a day rather than costing money. Keep it on the free plan. It is the `perfect-pentago` Worker in
  a personal account; `wrangler whoami` before deploying if several logins are around.
- Deploy with `./deploy` (stages, then `wrangler deploy`); `./serve` serves a staged build at
  http://127.0.0.1:8686 with the same isolation headers, without `/backend`. A new version also shows at
  https://perfect-pentago.girving.workers.dev.
- DNS is at Cloudflare; the registrar is Squarespace. Set in the dashboard, not in `wrangler.jsonc`: Always
  Use HTTPS, the redirect from `www`, and Web Analytics off (it injects a script into pages by default, but
  only for browser-like requests, so plain curl doesn't show it).
- `firebase.json` describes the old Firebase site (`perfect-pentago` in project `naml-148801`), kept as a
  fallback until it is turned off. The project's default site `naml-148801` is unrelated: never deploy to it.
- One wasm module, `mid.wasm`, built with shared memory and atomics: it serves the cascade, dense
  midsolve, and tiled solver, single threaded solves included (no slower than a plain build).
- Threads need cross-origin isolation: COOP `same-origin` and COEP `require-corp` in `public/_headers`
  (Safari lacks `credentialless`).
- Helper workers are started by the page (`start_helper` in `app.js`), not by `mid_worker.js`: some
  browsers, including the desktop app's built-in browser, can't start workers from a worker.
- `app.js` runs one solve at a time, in workers it terminates afterwards: a 16 stone solve takes
  30 s on the dev Mac, 79 s on an iPhone 18 Pro, and up to 420 MB, so moving on to another board must
  stop it. Keep 16 stone solves under 512 MB, for phones.
- The value of the board to solve is usually known, from the page before or, for a 16 stone board, a
  slice 16 lookup (`value_hint` in `app.js`). A loss then needs no solve, and a tie one pass instead of
  two (`tie` in `tiled.h`), about 55% of the time; the times above are for both passes.
- Caching: `index.html` loads `app.js?v=<hash>`, and the hash covers `app.js`, `mid_worker.js`,
  `mid_helper.js`, and `mid.wasm`, which all get the same `?v=`. Those are cached for a year; pages
  revalidate every time, so a reload picks up a deploy. The server ignores the query, so a
  page cached from before a deploy can still fetch a not-yet-loaded file's new version.
- Phone layout is CSS only, below 800px: the menu is a label toggling a hidden checkbox. `details.html`
  and `404.html` each carry their own copy of the layout css from `cc/site.cc`.
- `404.html` is what Cloudflare serves, with status 404, for any path matching no file (`./serve` does
  the same). It is static, with no script, and every url in it is absolute since it shows at any depth.
- The built-in browser pane has run solves about 4x slower than node while the user was away from the
  Mac (likely throttling); time solves in node (`mid_sync.js`, run from a tree like the one
  `web/client/unit_test.sh` assembles).

## Freestanding wasm builds (web/client/build-wasm, web/server/build-wasm)

- `web/client/build-wasm` writes a depfile, so ninja rebuilds `mid.wasm` when any source or header changes.
- clang's builtin `inttypes.h` does `#include_next <inttypes.h>` and fails without a libc one; supply
  a one-line shim that includes `<stdint.h>`. `-ffreestanding` implies `-fno-builtin`, so hand-written
  `mem*` loops won't be compiled back into calls to themselves.
- Wasm SIMD (`-msimd128`, simd.h's wasm branches under halfsuper_t and the codec's cache scans) speeds
  the dense midsolve by only about 2%, since it is memory bound, and a SIMD mid.wasm refuses to load on
  Safari before 16.4. It ships because the tiled solver's codec needs it.
- Size: keep cold code `WASM_SMALL` and invariant asserts `NON_WASM_ASSERT` (assert strings cost
  bytes). Whole-file `minsize` on `tie.cc`, `halfengine.cc`, `codec.cc`, or `tiled.cc` saves 5-13 KB
  each but slows the cascade or tiled solve by 1-11%, so don't.
- liblzma: define `HAVE_CONFIG_H` and supply `config.h` (its fallback header includes `<inttypes.h>`
  unconditionally otherwise); `filter_decoder.c` includes the simple/delta filter headers even when
  those filters are compiled out, so keep their `-I` paths.
