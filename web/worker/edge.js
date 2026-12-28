// Cloudflare worker for perfect-pentago.net: static files, and board value lookups (see backend.js)
//
// Imports of wasm and text files are a Cloudflare extension, so tests load backend.js instead.

import { Budget, worker } from './backend.js'
import module from './blocks.wasm'
import usage from './usage.txt'

export { Budget }
export default worker(new WebAssembly.Instance(module), usage)
