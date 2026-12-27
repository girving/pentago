# Pentago web server.  The Node.js code in this directory is deployed as-is (see ./deploy);
# meson builds only the WebAssembly xz decoder that block_cache.js loads via xz.js.

# Freestanding wasm xz decoder from liblzma's sources, compiled with homebrew clang (not
# hermetic), the same way web/client builds its midsolver.
custom_target('xz_wasm', output: 'xz.wasm',
              input: ['xz/xz.c', 'xz/include/assert.h', 'xz/include/config.h', 'xz/include/inttypes.h',
                      'xz/include/stdlib.h', 'xz/include/string.h'],
              command: [files('build-wasm'), '@OUTPUT@', subproject('xz').get_variable('xz_src')],
              build_by_default: true)
