# Generated tables.  This directory exists so that they build into pentago/base/gen, where the C++, wasm,
# and iOS builds include them from.

tables = custom_target('tables', output: ['tables.h', 'tables.cc', 'tables.js', 'halfsuper_wins.h'],
                       command: [precompute, '@OUTPUT@'])
