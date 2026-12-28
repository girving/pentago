# The Cloudflare worker that answers board value lookups.  It is deployed along with the site: see
# web/client/wrangler.jsonc, stage, and deploy.

# Bundled into one file.  Wrangler adds the wasm and text.
edge = custom_target('edge', output: 'edge.js', input: 'edge.js',
                     depend_files: files('backend.js', 'blocks.js', 'board.js', 'sections.js', 'tables.js'),
                     command: esbuild + ['--bundle', '--external:./blocks.wasm', '--external:./usage.txt', '@INPUT@'])

# Everything ../client/stage needs built
alias_target('backend', [blocks_wasm, edge])

test('worker_unit', find_program('node'), args: [files('unit.js'), blocks_wasm])
