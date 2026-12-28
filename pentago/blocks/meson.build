# Freestanding wasm decoder for block files, used by the Cloudflare worker
blocks_wasm = custom_target('blocks_wasm', output: 'blocks.wasm', depfile: 'blocks.wasm.d',
                            command: [files('build-wasm'), '@OUTPUT@', '@DEPFILE@'], build_by_default: true)
