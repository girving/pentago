project('pentago', 'cpp',
        version: '0.1',
        meson_version: '>=1.3',
        default_options: [
            'cpp_std=c++20',
            'warning_level=1',
            'werror=true',
            'buildtype=release',
            'optimization=2',
            'b_ndebug=if-release',
            'default_library=static',
        ])

add_project_arguments('-march=native', language: 'cpp')
add_project_arguments('-fno-stack-check', language: 'cpp')

# GCC warns whenever a vector wider than the target's registers (simd.h's u64x8 without AVX-512, u64x4
# without AVX) is passed or returned by value, since translation units built with different -march flags
# would disagree on how; ours never mix.
add_project_arguments('-Wno-psabi', language: 'cpp')

cpp = meson.get_compiler('cpp')
if cpp.get_id() == 'clang'
  add_project_arguments('-Wno-vla-cxx-extension', language: 'cpp')
  add_project_arguments('-Wno-deprecated-volatile', language: 'cpp')
else
  # GCC 14.3 and 15.2 (not 13.4 or 16.0.1) miscompile a loop doing `if (c) v |= w` on a vector type with
  # AVX-512: loop if-conversion turns it into .COND_IOR with the scalar condition as the lane mask, so a
  # masked vpor whose mask is 0 or 1 updates only lane 0, and GCC keeps the converted loop even when it
  # doesn't vectorize it.  super_test's transform_exhaustive caught it on CI.  Without loop if-conversion,
  # GCC 15 vectorizes three fewer loops, none of them hot.
  add_project_arguments('-fno-tree-loop-if-convert', language: 'cpp')
  add_project_arguments('-Wno-volatile', language: 'cpp')
endif

# System libraries
threads = dependency('threads')
zlib = dependency('zlib')
lzma = dependency('liblzma')
curl = dependency('libcurl')
crypto = dependency('libcrypto')
mpi_dep = dependency('mpi', language: 'cpp', required: false)

# Pinned source dependencies, downloaded into subprojects/ by the first setup
snappy = subproject('snappy').get_variable('snappy')

inc = include_directories('.')

# tinyformat, copied into third_party
tinyformat = declare_dependency(include_directories: include_directories('third_party', is_system: true))

utility = declare_dependency(
    link_with: library('utility', [
        'pentago/utility/aligned.cc', 'pentago/utility/debug.cc', 'pentago/utility/exceptions.cc',
        'pentago/utility/large.cc', 'pentago/utility/log.cc', 'pentago/utility/memory.cc',
        'pentago/utility/mmap.cc', 'pentago/utility/nested.cc', 'pentago/utility/permute.cc',
        'pentago/utility/portable_hash.cc', 'pentago/utility/range.cc', 'pentago/utility/temporary.cc',
        'pentago/utility/thread.cc', 'pentago/utility/threefry.cc', 'pentago/utility/uint128.cc',
        'pentago/utility/wasm_alloc.cc'],
        include_directories: inc, dependencies: [threads, tinyformat]),
    include_directories: inc, dependencies: [threads, tinyformat])
tests = declare_dependency(
    link_with: library('tests', ['pentago/utility/tests.cc'], dependencies: [utility]),
    compile_args: ['-Wsign-compare'], dependencies: [utility])

precompute = executable('precompute', ['pentago/base/precompute.cc'], dependencies: [utility])
subdir('pentago/base/gen')
base = declare_dependency(
    link_with: library('base', [
        'pentago/base/all_boards.cc', 'pentago/base/analyze.cc', 'pentago/base/board.cc',
        'pentago/base/count.cc', 'pentago/base/hash.cc', 'pentago/base/moves.cc', 'pentago/base/score.cc',
        'pentago/base/section.cc', 'pentago/base/superscore.cc', 'pentago/base/symmetry.cc',
        tables[0], tables[1], tables[3]], dependencies: [utility]),
    sources: [tables[0], tables[3]], dependencies: [utility])
data = declare_dependency(
    link_with: library('data', [
        'pentago/data/block_cache.cc', 'pentago/data/compress.cc', 'pentago/data/file.cc',
        'pentago/data/filter.cc', 'pentago/data/numpy.cc', 'pentago/data/supertensor.cc'],
        dependencies: [base, lzma, zlib]),
    dependencies: [base])
search = declare_dependency(
    link_with: library('search', [
        'pentago/search/engine.cc', 'pentago/search/stat.cc', 'pentago/search/superengine.cc',
        'pentago/search/supertable.cc', 'pentago/search/table.cc', 'pentago/search/trace.cc'],
        dependencies: [data]),
    dependencies: [data])

end = declare_dependency(
    link_with: library('end', [
        'pentago/end/block_store.cc', 'pentago/end/compacting_store.cc', 'pentago/end/compute.cc',
        'pentago/end/fast_compress.cc', 'pentago/end/history.cc', 'pentago/end/line.cc',
        'pentago/end/load_balance.cc', 'pentago/end/partition.cc', 'pentago/end/predict.cc',
        'pentago/end/random_partition.cc', 'pentago/end/sections.cc', 'pentago/end/simple_partition.cc',
        'pentago/end/sparse_store.cc', 'pentago/end/store_block_cache.cc', 'pentago/end/trace.cc',
        'pentago/end/verify.cc'], dependencies: [search, snappy]),
    dependencies: [search])
end_check = declare_dependency(
    link_with: library('end_check', ['pentago/end/check.cc'], dependencies: [end]),
    dependencies: [end])
end_options = declare_dependency(
    link_with: library('end_options', ['pentago/end/options.cc'], dependencies: [base]),
    dependencies: [base])

halfsuper = declare_dependency(
    link_with: library('halfsuper', ['pentago/mid/halfsuper.cc'], dependencies: [data]),
    dependencies: [data])
high = declare_dependency(
    link_with: library('high', ['pentago/high/board.cc', 'pentago/high/index.cc'],
                       dependencies: [end, halfsuper]),
    dependencies: [end, halfsuper])
high_check = declare_dependency(
    link_with: library('high_check', ['pentago/high/check.cc'], dependencies: [high]),
    dependencies: [high])
mid = declare_dependency(
    link_with: library('mid', ['pentago/mid/midengine.cc'], dependencies: [high]),
    dependencies: [high])
tiled = declare_dependency(
    link_with: library('tiled', ['pentago/mid/codec.cc', 'pentago/mid/predict.cc', 'pentago/mid/tiled.cc'], dependencies: [mid]),
    dependencies: [mid])

tie = declare_dependency(
    link_with: library('tie', ['pentago/cascade/tie.cc'], dependencies: [high]),
    dependencies: [high])
halfengine = declare_dependency(
    link_with: library('halfengine', ['pentago/cascade/halfengine.cc'], dependencies: [tie]),
    dependencies: [tie])
cascade = declare_dependency(
    link_with: library('cascade', ['pentago/cascade/cascade.cc'], dependencies: [halfengine, mid]),
    dependencies: [halfengine, mid])

shard = declare_dependency(
    link_with: library('shard', [
        'pentago/shard/arithmetic.cc', 'pentago/shard/parallel.cc', 'pentago/shard/shard.cc',
        'pentago/shard/ternary.cc'], dependencies: [data]),
    dependencies: [data])
gcs = declare_dependency(
    link_with: library('gcs', ['pentago/gcs/gcs.cc', 'pentago/gcs/stream.cc'],
                       dependencies: [crypto, curl, data]),
    dependencies: [data])


# Block files for the backend, read by web/worker
blocks = declare_dependency(
    link_with: library('blocks', ['pentago/blocks/output.cc', 'pentago/blocks/pack.cc'],
                       dependencies: [crypto, curl, end]),
    dependencies: [end])

executable('roundtrip', ['pentago/data/roundtrip.cc'], dependencies: [data, end_options])
executable('meaningless', ['pentago/end/meaningless.cc'], dependencies: [end])
executable('make-indices', ['pentago/end/make-indices.cc'], dependencies: [high])
check = executable('check', ['pentago/end/check_main.cc'], dependencies: [end_check, end_options, high_check])

# Times the tiled solver on a file of raw boards
executable('tiled_bench', ['pentago/mid/tiled_bench.cc'], dependencies: [tiled])

# Generators for the stored test positions
executable('gen_tie_cases', ['pentago/cascade/gen_tie_cases.cc'], dependencies: [mid, tie])
executable('gen_cascade_cases', ['pentago/cascade/gen_cascade_cases.cc'], dependencies: [cascade])

executable('shard_sizes', ['pentago/shard/shard_sizes.cc'], dependencies: [shard])
executable('shard_permute_search', ['pentago/shard/shard_permute_search.cc'], dependencies: [shard])
sharder = executable('sharder', ['pentago/shard/sharder.cc'], dependencies: [gcs, shard])
iterate = executable('iterate', ['pentago/shard/iterate.cc'], dependencies: [shard])

# Drop high slices from shard files, verifying each output
executable('strip', ['pentago/shard/strip.cc'], dependencies: [shard])

# Convert supertensor files to block files
convert = executable('convert', ['pentago/blocks/convert.cc'], dependencies: [blocks, gcs])

# Run by hand, since it needs credentials
executable('gcs_sharder_test', ['pentago/gcs/gcs_sharder_test.cc'],
           cpp_args: ['-DSHARDER="' + sharder.full_path() + '"'], dependencies: [gcs, shard])

# Tests by size: small ones get 60 s, medium 300 s, and large 900 s
root = meson.project_source_root()  # Tests read data/
foreach t : [
    ['aligned', 'utility', utility],
    ['random', 'utility', utility],
    ['range', 'utility', utility],
    ['simd', 'utility', utility],
    ['thread', 'utility', utility],
    ['compress', 'data', data],
    ['filter', 'data', data],
    ['lru', 'data', data],
    ['numpy', 'data', data],
    ['supertensor', 'data', data],
    ['supertable', 'search', search],
    ['high', 'high', high_check],
    ['tie', 'cascade', tie],
    ['halfengine', 'cascade', [halfengine, search]],
    ['arithmetic', 'shard', shard],
    ['parallel', 'shard', shard],
    ['shard', 'shard', shard],
    ['ternary', 'shard', shard],
    ['mpmc_queue', 'gcs', utility],
    ['stream', 'gcs', gcs],
    ['gcs', 'gcs', gcs],
    ['pack', 'blocks', blocks],
  ]
  test(t[0], executable(t[0] + '_test', ['pentago' / t[1] / t[0] + '_test.cc'], dependencies: [t[2], tests]),
       timeout: 60, workdir: root)
endforeach

# simd_test on the generic branches of simd.h, which no target we build for takes otherwise
test('simd_scalar', executable('simd_scalar_test', ['pentago/utility/simd_test.cc'],
                               cpp_args: ['-DPENTAGO_FORCE_SCALAR'], dependencies: [utility, tests]),
     timeout: 60, workdir: root)

# Time the super_t primitives and shard encoding
test('super_bench', executable('super_bench', ['pentago/base/super_bench.cc'], dependencies: [data, tests]),
     timeout: 60, workdir: root)
test('shard_bench', executable('shard_bench', ['pentago/shard/shard_bench.cc'], dependencies: [shard, tests]),
     timeout: 60, workdir: root)

foreach t : [
    ['all_boards', 'base', base],
    ['pentago', 'base', base],
    ['super', 'base', base],
    ['end', 'end', end_check],
    ['halfsuper', 'mid', [high_check, tiled]],
    ['mid', 'mid', [high_check, tiled]],
    ['benchmark', 'mid', [high_check, tiled]],
    ['shard_permute', 'shard', shard],
    ['children17', 'cascade', cascade],
  ]
  test(t[0], executable(t[0] + '_test', ['pentago' / t[1] / t[0] + '_test.cc'], dependencies: [t[2], tests]),
       timeout: 300, workdir: root)
endforeach
test('sharder', executable('sharder_test', ['pentago/shard/sharder_test.cc'],
                           cpp_args: ['-DSHARDER="' + sharder.full_path() + '"',
                                      '-DITERATE="' + iterate.full_path() + '"'],
                           dependencies: [shard, tests]),
     depends: [iterate, sharder], timeout: 300, workdir: root)
test('convert', executable('convert_test', ['pentago/blocks/convert_test.cc'],
                           cpp_args: ['-DCONVERT="' + convert.full_path() + '"'], dependencies: [blocks, tests]),
     depends: [convert], timeout: 300, workdir: root)

# Slow binaries, with their tests dealt out to shards that run in parallel
foreach t : [
    ['cascade', 'cascade', cascade, 2],
    ['tiled', 'mid', [high_check, tiled], 4],
  ]
  sharded = executable(t[0] + '_test', ['pentago' / t[1] / t[0] + '_test.cc'], dependencies: [t[2], tests])
  foreach i : range(t[3])
    test('@0@_@1@'.format(t[0], i), sharded, timeout: 300, workdir: root,
         env: ['TEST_TOTAL_SHARDS=@0@'.format(t[3]), 'TEST_SHARD_INDEX=@0@'.format(i)])
  endforeach
endforeach
test('full', executable('full_test', ['pentago/shard/full_test.cc'], dependencies: [curl, shard, tiled, tests]),
     timeout: 900, workdir: root)

if mpi_dep.found()
  mpi = declare_dependency(
      link_with: library('mpi', [
          'pentago/mpi/flow.cc', 'pentago/mpi/ibarrier.cc', 'pentago/mpi/io.cc', 'pentago/mpi/requests.cc',
          'pentago/mpi/toplevel.cc', 'pentago/mpi/utility.cc'],
          dependencies: [end_check, end_options, mpi_dep]),
      dependencies: [end_check, end_options, mpi_dep])
  endgame_mpi = executable('endgame-mpi', ['pentago/mpi/main.cc'], dependencies: [mpi])
  test('mpi', executable('mpi_test', ['pentago/mpi/mpi_test.cc'],
                         cpp_args: ['-DENDGAME_MPI="' + endgame_mpi.full_path() + '"',
                                    '-DCHECK="' + check.full_path() + '"'],
                         dependencies: [base, tests]),
       # OpenMPI refuses to run as root without these, which containers need
       env: ['OMPI_ALLOW_RUN_AS_ROOT=1', 'OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1'],
       depends: [check, endgame_mpi], timeout: 300, workdir: root)
endif

subdir('pentago/blocks')
subdir('web/client')
subdir('web/server')
subdir('web/worker')
