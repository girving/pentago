#!/usr/bin/env node
// Unit tests for the Cloudflare worker (see meson.build):
//   unit.js <blocks.wasm> [test names]

import { strict as assert } from 'assert'
import { readFileSync } from 'fs'
import { crc32 } from 'zlib'
import board_t from '../server/board.js'
import all_games from '../server/games.js'
import { daily_reads, lookups, objects, worker } from './backend.js'
import { blocks, locate } from './blocks.js'

const game_boards = () => all_games().flatMap(g => g.path).map(n => new board_t(n))
const blocks_wasm = new WebAssembly.Module(readFileSync(process.argv[2]))

// Real reads from the block files in R2, and the values the original server gave for the same boards
const recorded = JSON.parse(readFileSync(new URL('blocks.json', import.meta.url), 'utf8'))

// Stand-ins for the parts of Cloudflare that the worker uses
function fake_cloudflare(read, change_url = url => url) {
  const stats = {reads: 0, requests: 0, cached: new Map(), pending: []}
  const storage = new Map()  // By object
  const made = new Map()
  const env = {
    ASSETS: {fetch: async request => 'asset ' + new URL(request.url).pathname},
    LOOKUPS: {idFromName: name => name, get: name => ({fetch: url => { stats.requests++; return object(name).fetch(new Request(change_url(url))) }})},
    BLOCKS: {get: async (file, {range: {offset, length}}) => {
      stats.reads++
      const data = await read(file, offset, length)
      return data && {arrayBuffer: async () => new Uint8Array(data).buffer}
    }}
  }
  const ctx = {waitUntil: p => stats.pending.push(p)}
  const Lookups = lookups(new WebAssembly.Instance(blocks_wasm))
  const object = name => {
    if (!made.has(name))
      made.set(name, new Lookups({storage: {
        get: async k => storage.get(name + ' ' + k),
        put: async (k, v) => storage.set(name + ' ' + k, v)
      }}, env))
    return made.get(name)
  }
  // Pretend that every object has used some reads, and see how many they have used in total on a day
  const set_used = (day, reads) => {
    for (let i = 0; i < objects; i++)
      storage.set('lookups-' + i + ' used', {day, reads})
  }
  const total_used = day => [...storage.values()].reduce((n, used) => n + (used.day == day ? used.reads : 0), 0)
  globalThis.caches = {default: {
    match: async key => stats.cached.get(key)?.clone(),
    put: async (key, response) => { stats.cached.set(key, response) }
  }}
  const site = worker('usage')
  const get = (path, options) => site.fetch(new Request('https://perfect-pentago.net' + path, options), env, ctx)
  return {get, stats, set_used, total_used}
}

const recorded_read = (file, offset, length) => {
  for (const {reads} of recorded)
    for (const [f, o, data] of reads)
      if (f == file && o == offset && Buffer.from(data, 'base64').length == length)
        return Buffer.from(data, 'base64')
  throw Error('unexpected read of ' + file)
}

async function quietly(f) {
  const real = console.error
  console.error = () => {}
  try {
    return await f()
  } finally {
    console.error = real
  }
}

const today = () => Math.floor(Date.now() / (24 * 60 * 60 * 1000))

async function test_backend() {
  const {get, stats, total_used} = fake_cloudflare(recorded_read)
  let reads = 0
  for (const {board, values, reads: r} of recorded) {
    const response = await get('/backend/' + board)
    assert.equal(response.status, 200)
    assert.equal(response.headers.get('content-type'), 'application/json; charset=utf-8')
    assert.equal(response.headers.get('cache-control'), 'public, max-age=31536000')
    assert.equal(response.headers.get('access-control-allow-origin'), '*')
    assert.deepEqual(await response.json(), values)
    reads += r.length
    assert.equal(stats.reads, reads)
    assert.equal(total_used(today()), reads)  // Every read was counted
  }

  // Large lookups were shared, and small ones weren't
  assert(recorded.some(r => r.reads.length > 12) && recorded.some(r => r.reads.length <= 12))
  const shared = recorded.filter(r => r.reads.length > 12).length
  assert.equal(stats.requests, 2 * shared + recorded.length - shared)

  // From now on they come from the cache, whatever the spelling
  await Promise.all(stats.pending)
  const {board, values} = recorded.at(-1)
  for (const path of [board, board + '?x=1', '00' + board]) {
    assert.deepEqual(await (await get('/backend/' + path)).json(), values)
    const head = await get('/backend/' + path, {method: 'HEAD'})
    assert.equal(head.status, 200)
    assert.equal(await head.text(), '')
  }
  assert.equal(stats.reads, reads)
  assert.equal(stats.cached.size, recorded.length)

  // Everything else
  for (const path of ['/backend', '/backend/']) {
    const response = await get(path)
    assert.equal(response.headers.get('cache-control'), 'public, max-age=3600')
    assert.equal(await response.text(), 'usage')
  }
  for (const [path, status] of [['x', 404], ['27mm', 404], ['19683', 404], ['2', 404], ['9'.repeat(30), 404],
                                ['0/0', 404], [game_boards().find(b => b.count == 16 && !b.middle).name, 400]]) {
    const response = await get('/backend/' + path)
    assert.equal(response.status, status, path)
    assert.equal(response.headers.get('cache-control'), 'no-store')
  }
  assert.equal((await get('/backend/0', {method: 'POST', body: 'x'})).status, 405)
  assert.equal(await get('/backendx'), 'asset /backendx')
  assert.equal(await get('/app.js'), 'asset /app.js')
  assert.equal(stats.reads, reads)
}

async function test_budget() {
  // Once the day's reads are used up, lookups fail without reading anything, until the next day
  const {board, reads: {length: n}} = recorded.at(-1)
  const {get, stats, set_used, total_used} = fake_cloudflare(recorded_read)
  const limit = daily_reads / objects
  const day = today()
  set_used(day, limit - 1)
  const response = await get('/backend/' + board)
  assert.equal(response.status, 503)
  assert.equal(response.headers.get('cache-control'), 'no-store')
  assert.match(await response.text(), /daily limit/)
  assert.equal(stats.reads, 0)
  assert.equal(stats.cached.size, 0)
  assert.equal(total_used(day), objects * (limit - 1))
  set_used(day, limit - n)
  assert.equal((await get('/backend/' + board)).status, 200)
  assert.equal(total_used(day), objects * (limit - n) + n)
  stats.cached.clear()
  set_used(day - 1, limit)
  assert.equal((await get('/backend/' + board)).status, 200)
  assert.equal(total_used(day), n)
  assert(31 * daily_reads < 10e6)  // R2's free allowance per month
}

async function test_versions() {
  // An object that shares a lookup with one of another version does it all itself
  const {board, values, reads} = recorded.find(r => r.reads.length > 12)
  const {get, stats, total_used} = fake_cloudflare(recorded_read, url => url.replace('protocol=', 'protocol=x'))
  assert.deepEqual(await (await get('/backend/' + board)).json(), values)
  assert.equal(stats.requests, 2)
  assert.equal(stats.reads, reads.length)
  assert.equal(total_used(today()), reads.length)
}

async function test_corrupt() {
  // One bad read is retried along with the others its object does, and all are counted again.  Any damage to a chunk is caught.
  const {board, values, reads} = recorded.at(-1)
  await quietly(async () => {
    for (const damage of [d => { d[d.length - 1] ^= 1 }, d => { d[0] ^= 128 }, d => d.subarray(1), () => null,
                          () => { throw Error('R2 is down') }]) {
      for (const always of [false, true]) {
        let left = always ? Infinity : 1
        const {get, stats, total_used} = fake_cloudflare((...args) => {
          const data = recorded_read(...args)
          if (!/blocks$/.test(args[0]) || left-- <= 0)
            return data
          const r = damage(data)
          return r === undefined ? data : r
        })
        const response = await get('/backend/' + board)
        assert.equal(response.status, always ? 500 : 200)
        if (!always)
          assert.deepEqual(await response.json(), values)
        await new Promise(resolve => setTimeout(resolve, 10))  // Let the other object finish, if one failed
        const used = total_used(today())
        if (always)
          assert.equal(used, 2 * reads.length)
        else
          assert(reads.length < used && used < 2 * reads.length)
        assert.equal(stats.cached.size, always ? 0 : 1)
      }
    }
  })
}

async function test_raw() {
  // Chunks stored raw, with made up values.  Each state's value is a hash of where it is stored, so reading
  // the wrong place would show.
  const plan = blocks(new WebAssembly.Instance(blocks_wasm))
  const hash = (...xs) => xs.reduce((h, x) => Math.imul(h ^ x, 0x9e3779b1) >>> 7 ^ h << 5, 1) >>> 0
  const made_up = (at, entry, r) => hash(at.slice, at.block, at.position, entry, r) % 3
  let checked = 0
  for (const root of game_boards().filter((b, i) => b.count < 16 && i % 5 == 0).slice(0, 60)) {
    // Find each leaf's chunk with locate, then store just those chunks
    const chunks = new Map(), leaves = []
    const visit = (b, top) => {
      if (b.done())
        return
      if (!top && !b.middle) {
        const at = locate(b)
        chunks.set([at.slice, at.block, at.position] + '', at)
        leaves.push([b, at])
      } else
        b.moves().forEach(m => visit(m, false))
    }
    visit(root, true)
    const stored = at => {
      const w = at.index.map((x, d) => Math.min(4, at.shape[d] - (x & ~3)))
      const payload = [255]
      for (let e = 0; e < 256; e++)
        if ([e >> 6, e >> 4 & 3, e >> 2 & 3, e & 3].every((x, d) => x < w[d]))
          for (let r = 0; r < 256; r += 4)
            payload.push([0, 1, 2, 3].reduce((b, k) => b | made_up(at, e, r + k) << 2*k, 0))
      const id = Buffer.alloc(8)
      id.writeBigUInt64LE(BigInt(at.slice) << 56n | BigInt(at.block) << 4n | BigInt(at.position))
      const crc = Buffer.alloc(4)
      crc.writeUInt32LE(crc32(Buffer.from(payload), crc32(id)))
      return Buffer.concat([crc, Buffer.from(payload)])
    }
    const position = i => chunks.get([...i] + '')
    const get = async (file, offset, size) => {
      const [, slice, kind] = file.match(/^slice-(\d+)\.(\w+)$/)
      if (kind == 'index') {  // Say that block b's record starts at b << 14, which run hands back below
        const block = (offset - 64) / 37
        const d = Buffer.alloc(37)
        d.writeUIntLE(block * 2**14, 0, 5)
        for (let i = 0; i < 16; i++)
          d.writeUInt16LE(position([slice, block, i]) ? stored(position([slice, block, i])).length : 0, 5 + 2*i)
        return d
      }
      const parts = [], found = [...chunks.values()].filter(at => at.slice == slice && at.block * 2**14 == offset)
      for (const at of found.sort((a, b) => a.position - b.position))
        parts.push(stored(at))
      const data = Buffer.concat(parts)
      assert.equal(data.length, size)
      return data
    }
    const {count, look_up, finish} = plan(root)
    const middle = count >> 1
    const values = finish([...await look_up(get, 0, middle), ...await look_up(get, middle, count)])
    for (const [b, at] of leaves) {
      assert.equal(values[b.name], [0, 1, -1][made_up(at, at.entry, at.rotations)])
      checked++
    }
  }
  assert(checked > 1000)
}

// Run all tests, or those named
const names = process.argv.slice(3)
for (const test of [test_backend, test_budget, test_versions, test_corrupt, test_raw]) {
  if (names.length && !names.includes(test.name.slice(5)))
    continue
  await test()
  console.log('  ' + test.name + ': \x1b[1;32mpass\x1b[00m')
}
