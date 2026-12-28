// Board value lookups at /backend/<board>, answered by Cloudflare itself from block files in R2
//
// The worker checks requests and its cache, and passes real lookups to durable objects, Lookups, since
// decoding needs more than the 10 ms of CPU that the free plan gives a worker.  Durable objects get 30 s.
//
// Costs are bounded: past 100,000 requests a day the free plan stops running the worker, and Lookups reads
// few enough times a day from R2 to stay within R2's free allowance.

import board_t from '../server/board.js'
import { blocks, max_slice, reads_per_block, slice_needed } from './blocks.js'

const day_ms = 24 * 60 * 60 * 1000

// R2 reads allowed per day (UTC).  R2 includes 10 million a month, and 31 days of this are 9.3 million.
export const daily_reads = 300000

// Lookups are spread over this many durable objects, since each does only about 6 reads at a time, and a
// lookup needs about 20.  Each may do its share of the day's reads.
export const objects = 16

// Lookups of more blocks than this are shared by two objects, so that fewer reads wait for others
const max_alone = 6

// For half a minute after a deploy, objects can run different versions.  Change this whenever plan in blocks.js
// would order blocks or boards differently, so that they don't share lookups.
const protocol = '1'

// Object i.  Most lookups wait on R2, so stay near the bucket.
const stub = (env, i) => env.LOOKUPS.get(env.LOOKUPS.idFromName('lookups-' + i), {locationHint: 'wnam'})

const failure = (status, message) => Object.assign(Error(message), {status})

async function read(env, file, offset, size) {
  const object = await env.BLOCKS.get(file, {range: {offset, length: size}})
  const data = object && new Uint8Array(await object.arrayBuffer())
  if (data?.length != size)
    throw Error('read of ' + file + ' returned ' + data?.length + ' bytes, expected ' + size)
  return data
}

// Make the durable object class that looks up boards, given an instance of blocks.wasm.  Only one copy of
// each object exists in the world, so their counts cover all R2 reads.
export function lookups(instance) {
  const plan = blocks(instance)

  return class Lookups {
    constructor(ctx, env) {
      this.storage = ctx.storage
      this.env = env
    }

    // Count reads we are about to do, or fail if that is too many for today.  Requests don't interleave
    // between the get and the put: the runtime holds back others while storage is busy.
    async spend(reads) {
      const day = Math.floor(Date.now() / day_ms)
      const last = await this.storage.get('used')
      const used = (last?.day == day ? last.reads : 0) + reads
      if (used > daily_reads / objects)
        throw failure(503, 'the daily limit on lookups has been reached, and resets at midnight UTC')
      await this.storage.put('used', {day, reads: used})
    }

    // Look up blocks lo to hi-1 of a planned lookup, trying once more if a read fails or returns corrupt data
    async look_up({look_up}, name, lo, hi) {
      for (let attempt = 1;; attempt++) {
        if (lo < hi)
          await this.spend(reads_per_block * (hi - lo))
        try {
          return await look_up((...args) => read(this.env, ...args), lo, hi)
        } catch (e) {
          console.error('lookup of', name, 'failed on attempt', attempt, e.message)
          if (attempt == 2)
            throw e
        }
      }
    }

    // GET /<board>?object=<our number> answers with values as json, or an error message.  The worker has
    // checked the board.  With ?from=<block>&protocol=<protocol> we do just the blocks from there on, for
    // another object.
    async fetch(request) {
      try {
        const {pathname, searchParams} = new URL(request.url)
        const name = pathname.slice(1)
        const planned = plan(new board_t(name))
        const {count, finish} = planned
        if (searchParams.has('from') && searchParams.get('protocol') != protocol)
          throw failure(409, 'different version')
        if (searchParams.has('from'))
          return Response.json(await this.look_up(planned, name, +searchParams.get('from'), count))
        const half = count > max_alone ? Math.ceil(count / 2) : count
        const other = (+searchParams.get('object') + objects / 2) % objects
        const rest = async () => {
          const response = await stub(this.env, other).fetch('https://lookups/' + name + '?from=' + half + '&protocol=' + protocol)
          if (response.status == 409)
            return this.look_up(planned, name, half, count)
          if (response.status != 200)
            throw failure(response.status, await response.text())
          return response.json()
        }
        const results = await Promise.all([this.look_up(planned, name, 0, half), half < count ? rest() : []])
        return Response.json(finish(results.flat()))
      } catch (e) {
        return new Response(e.message, {status: e.status || 500})
      }
    }
  }
}

const text = {'content-type': 'text/plain; charset=utf-8', 'x-content-type-options': 'nosniff'}

// Given the usage message, make a function to answer a GET for /backend/<name>, where the name is empty for
// just /backend.
function backend(usage) {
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

    const needed = slice_needed(board)
    if (needed > max_slice)
      return fail(400, 'lookup failed: board ' + board.name + ' has ' + board.count + ' stones and needs slice ' +
                       needed + ' > ' + max_slice + ', and should be computed locally\n')
    let status = 500, values
    try {
      const object = Math.floor(Math.random() * objects)
      const answer = await stub(env, object).fetch('https://lookups/' + board.name + '?object=' + object)
      status = answer.status
      values = await answer.text()
    } catch (e) {
      values = e.message
    }
    if (status != 200)
      return fail(status, 'lookup failed: ' + values + '\n')
    const response = new Response(values, {headers: {
      'content-type': 'application/json; charset=utf-8',
      'cache-control': 'public, max-age=31536000',  // Values never change
      'access-control-allow-origin': '*'}})         // All access from javascript is safe
    ctx.waitUntil(caches.default.put(key, response.clone()))
    return response
  }
}

// The whole worker.  It runs only for /backend and /backend/<board> (wrangler.jsonc), but passes on the rest.
export function worker(usage) {
  const answer = backend(usage)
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
