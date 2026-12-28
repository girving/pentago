// Board value lookups at /backend/<board>, answered by the Cloudflare worker itself from block files in R2
//
// Costs are bounded: past 100,000 requests a day the free plan stops running the worker, and before reading
// anything from R2 a lookup must get all its reads approved by Budget, which allows few enough a day to stay
// within R2's free allowance.

import board_t from '../server/board.js'
import { blocks, max_slice, slice_needed } from './blocks.js'

const day_ms = 24 * 60 * 60 * 1000

// R2 reads allowed per day (UTC).  R2 includes 10 million a month, and 31 days of this are 9.3 million.
export const daily_reads = 300000

// Durable object that counts R2 reads.  There is one instance, so its count covers the whole world.
export class Budget {
  constructor(ctx) {
    this.storage = ctx.storage
  }

  // POST /<reads> answers 200 if that many more reads are allowed today, and counts them, or 429 if not.
  // Requests don't interleave between the get and the put: the runtime holds back others while storage is busy.
  async fetch(request) {
    const reads = +new URL(request.url).pathname.slice(1)
    if (!(Number.isInteger(reads) && reads > 0))
      return new Response(null, {status: 400})
    const day = Math.floor(Date.now() / day_ms)
    const last = await this.storage.get('used')
    const used = (last?.day == day ? last.reads : 0) + reads
    if (used > daily_reads)
      return new Response(null, {status: 429})
    await this.storage.put('used', {day, reads: used})
    return new Response(null)
  }
}

const failure = (status, message) => Object.assign(Error(message), {status})

async function spend(env, reads) {
  const {status} = await env.BUDGET.get(env.BUDGET.idFromName('budget')).fetch('https://budget/' + reads, {method: 'POST'})
  if (status == 429)
    throw failure(503, 'the daily limit on lookups has been reached, and resets at midnight UTC')
  if (status != 200)
    throw Error('budget failed with status ' + status)
}

async function read(env, file, offset, size) {
  const object = await env.BLOCKS.get(file, {range: {offset, length: size}})
  const data = object && new Uint8Array(await object.arrayBuffer())
  if (data?.length != size)
    throw Error('read of ' + file + ' returned ' + data?.length + ' bytes, expected ' + size)
  return data
}

const text = {'content-type': 'text/plain; charset=utf-8', 'x-content-type-options': 'nosniff'}

// Given an instance of blocks.wasm and the usage message, make a function to answer a GET for
// /backend/<name>, where the name is empty for just /backend.
function backend(instance, usage) {
  const plan = blocks(instance)

  // Values of a board and its children, trying once more if a read fails or returns corrupt data
  async function lookup(board, env) {
    const needed = slice_needed(board)
    if (needed > max_slice)
      throw failure(400, 'board ' + board.name + ' has ' + board.count + ' stones and needs slice ' + needed +
                         ' > ' + max_slice + ', and should be computed locally')
    const {reads, run} = plan(board)
    for (let attempt = 1;; attempt++) {
      if (reads)
        await spend(env, reads)
      try {
        return await run((...args) => read(env, ...args))
      } catch (e) {
        console.error('lookup of', board.name, 'failed on attempt', attempt, e.message)
        if (attempt == 2)
          throw e
      }
    }
  }

  return async (name, url, env, ctx) => {
    if (!name)  // Cached only briefly, so deploys show up soon
      return new Response(usage, {headers: {...text, 'cache-control': 'public, max-age=3600'}})

    // Errors must not be cached
    const fail = (status, message) => new Response(message, {status, headers: {...text, 'cache-control': 'no-store'}})
    let board
    try {
      board = new board_t(name.replace(/^0+(?=\d)/, ''))
      if (board.quads.some(q => q >= 3**9))
        throw Error('bad quadrant')
    } catch (e) {
      return fail(404, 'bad url ' + new URL(url).pathname +
                       ': expected (\\d+)m? representing valid board as described below\n\n' + usage)
    }

    // The worker runs even for cached lookups, so look in the cache ourselves.  Each board has only one key,
    // so that queries and leading zeros can't dodge the cache.
    const key = new URL('/backend/' + board.name, url).href
    const cached = await caches.default.match(key)
    if (cached)
      return cached

    let values
    try {
      values = await lookup(board, env)
    } catch (e) {
      return fail(e.status || 500, 'lookup failed: ' + e.message + '\n')
    }
    const response = new Response(JSON.stringify(values), {headers: {
      'content-type': 'application/json; charset=utf-8',
      'cache-control': 'public, max-age=31536000',  // Values never change
      'access-control-allow-origin': '*'}})         // All access from javascript is safe
    ctx.waitUntil(caches.default.put(key, response.clone()))
    return response
  }
}

// The whole worker.  It runs only for /backend and /backend/<board> (wrangler.jsonc), but passes on the rest.
export function worker(instance, usage) {
  const answer = backend(instance, usage)
  return {
    async fetch(request, env, ctx) {
      const {pathname} = new URL(request.url)
      const m = pathname.match(/^\/backend(?:\/(.*))?$/)
      if (!m)
        return env.ASSETS.fetch(request)
      if (request.method != 'GET' && request.method != 'HEAD')
        return new Response('method not allowed\n', {status: 405, headers: {allow: 'GET, HEAD'}})
      const response = await answer(m[1], request.url, env, ctx)
      return request.method == 'HEAD' ? new Response(null, response) : response
    }
  }
}
