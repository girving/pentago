// Cloudflare worker for perfect-pentago.net: static files, and board value lookups (see backend.js)
//
// Imports of wasm and text files are a Cloudflare extension, so tests load backend.js instead.

import { lookups, worker } from './backend.js'
import module from './blocks.wasm'
import usage from './usage.txt'

export const Lookups = lookups(new WebAssembly.Instance(module))
export default worker(usage)
