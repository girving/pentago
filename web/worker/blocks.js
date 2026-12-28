// Lookups in the recompressed block files (pentago/blocks/format.md)
//
// This has no way to get data of its own, and uses only plain Javascript and blocks.wasm, so that it runs
// both in a Cloudflare worker (edge.js) and in node for tests.

import { board_section, descendent_sections, global_transform_board, section_shape, section_sum,
         standardize_section } from '../server/sections.js'
import tables from '../server/tables.js'
const {ceil, max, min} = Math

// Slices up to this one are served.  Deeper boards are solved on the client (web/client/src/app.js).
export const max_slice = 16

// Values are stored for boards about to place a stone, so a board about to rotate reads its own slice, and
// one about to place a stone reads the next.
export const slice_needed = board => board.count + 1 - board.middle

// File format (pentago/blocks/format.md)
const header_size = 64
const record_size = 37
const block_size = 8
const chunk_size = 4
const max_chunk_bytes = 4 + 1 + 64 * chunk_size**4  // As big as decode.cc's input buffer allows

// Which row of the quadrant tables has the given numbers of black and white stones
const quadrant_row = ([black, white]) => (black * (21 - black) >> 1) + white

// The quadrants of each row, in the order that indexes entries, as [black, white] 9 bit masks
const row_quadrants = (() => {
  const {rotation_minimal_quadrants_offsets: offsets, rotation_minimal_quadrants_inverse: inverse} = tables
  const rows = offsets.slice(1).map((end, i) => Array(end - offsets[i]))
  inverse.forEach((ir, quad) => {
    if (ir & 3)  // Not minimal
      return
    const sides = [0, 0]
    const counts = [0, 0]
    for (let i = 0, q = quad; i < 9; i++, q = q / 3 | 0)
      if (q % 3) {
        sides[q % 3 - 1] |= 1 << i
        counts[q % 3 - 1]++
      }
    rows[quadrant_row(counts)][ir >> 2] = sides
  })
  return rows
})()

// The first block of each section, by slice
const section_starts = descendent_sections(max_slice).map(sections => {
  const starts = new Map()
  let blocks = 0
  for (const s of sections) {
    starts.set('' + s, blocks)
    blocks += section_shape(s).reduce((n, size) => n * ceil(size / block_size), 1)
  }
  return starts
})

// Where the value of a board about to place a stone is stored
export function locate(board) {
  const [section, symmetry] = standardize_section(board_section(board))
  const quads = global_transform_board(symmetry, board)
  const slice = section_sum(section)
  const shape = section_shape(section)
  const index = []  // Along each dimension of the section
  let rotations = 0
  let block = 0     // Within the section, then within the slice
  let position = 0  // Of the chunk within its block
  let entry = 0     // Within the chunk
  for (let i = 0; i < 4; i++) {
    const ir = tables.rotation_minimal_quadrants_inverse[quads[i]]
    const x = ir >> 2
    index.push(x)
    rotations |= (ir & 3) << 2*i
    block = block * ceil(shape[i] / block_size) + (x >> 3)
    position = position * 2 + (x >> 2 & 1)
    entry = entry * chunk_size + (x & 3)
  }
  block += section_starts[slice].get('' + section)
  return {slice, section, shape, index, block, position, entry, rotations}
}

// Lookups given an instance of blocks.wasm:
//   const plan = blocks(instance)
//   const {count, look_up, finish} = plan(board)
//   const values = finish(await look_up(get, 0, count))
// Here get(file, offset, size) resolves to a Uint8Array.  look_up(get, lo, hi) calls it reads_per_block times
// for each of blocks lo to hi-1 out of count, and results for successive ranges can be concatenated.  The values are of the board, its children, and any others computed along the way: 1 if the
// player to move wins, 0 for a tie, and -1 for a loss.
export const reads_per_block = 2
export function blocks(instance) {
  const wasm = instance.exports
  wasm.setup()
  const input = wasm.input_ptr()
  const chunk = wasm.chunk_ptr()

  // Describe a chunk to the decoder, mirroring Chunk in pentago/blocks/codec.h
  function describe({slice, section, shape, index}) {
    const view = new DataView(wasm.memory.buffer)
    view.setInt32(chunk, slice, true)
    for (let d = 0; d < 4; d++) {
      const first = index[d] & -chunk_size
      const width = min(chunk_size, shape[d] - first)
      const quads = row_quadrants[quadrant_row(section[d])]
      view.setInt32(chunk + 4 + 4*d, width, true)
      for (let i = 0; i < chunk_size; i++)
        for (let side = 0; side < 2; side++)  // Side to move first
          view.setUint16(chunk + 20 + 16*d + 4*i + 2*side, i < width ? quads[first + i][side ^ slice & 1] : 0, true)
    }
  }

  // Read and decode the chunks we need from one block.  leaves are nodes with locations in that block.
  async function read_block(leaves, get) {
    const {slice, block} = leaves[0].at
    const record = await get('slice-' + slice + '.index', header_size + record_size * block, record_size)
    const view = new DataView(record.buffer, record.byteOffset, record.byteLength)
    const ends = []  // Relative to the start of the block
    let offset = 0
    for (let i = 0; i < 16; i++)
      ends.push(offset += view.getUint16(5 + 2*i, true))
    const start = i => i ? ends[i - 1] : 0

    // Chunks of a block are adjacent, so get all those we need at once, along with any between them
    const chunks = new Map()
    for (const leaf of leaves) {
      const i = leaf.at.position
      chunks.set(i, [...chunks.get(i) || [], leaf])
    }
    const lo = start(min(...chunks.keys()))
    const hi = ends[max(...chunks.keys())]
    if (lo >= hi)
      throw Error('corrupt index: slice ' + slice + ', block ' + block)
    const base = view.getUint32(0, true) + view.getUint8(4) * 2**32
    const data = await get('slice-' + slice + '.blocks', base + lo, hi - lo)

    // Synchronous from here, since the decoder holds one chunk at a time
    for (const [i, wanted] of chunks) {
      const bytes = data.subarray(start(i) - lo, ends[i] - lo)
      describe(wanted[0].at)
      if (bytes.length > max_chunk_bytes)
        throw Error('corrupt index: slice ' + slice + ', block ' + block + ', chunk ' + i)
      new Uint8Array(wasm.memory.buffer).set(bytes, input)
      if (!wasm.decode(bytes.length, block, i, max(...wanted.map(leaf => leaf.at.entry))))
        throw Error('corrupt chunk: slice ' + slice + ', block ' + block + ', chunk ' + i)
      for (const leaf of wanted)
        leaf.value = wasm.value(leaf.at.entry, leaf.at.rotations)
    }
    return leaves.map(leaf => leaf.value)
  }

  return board => {
    // Build the tree of boards to evaluate, and collect those we need to look up by block
    const nodes = []  // Children come before their parents
    const by_block = new Map()
    function traverse(board, children) {
      const node = {name: board.name}
      if (board.done()) {  // Done, so no lookup required
        node.value = board.immediate_value()
      } else if (!children && !board.middle) {
        node.at = locate(board)
        const key = node.at.slice + ' ' + node.at.block
        if (!by_block.has(key))
          by_block.set(key, [])
        by_block.get(key).push(node)
      } else {
        node.scale = board.middle ? -1 : 1
        node.children = board.moves().map(m => traverse(m, false))
      }
      nodes.push(node)
      return node
    }
    traverse(board, true)

    const groups = [...by_block.values()]
    const look_up = (get, lo, hi) => Promise.all(groups.slice(lo, hi).map(leaves => read_block(leaves, get)))
    const finish = results => {
      groups.forEach((leaves, i) => leaves.forEach((leaf, j) => { leaf.value = results[i][j] }))
      const values = {}
      for (const node of nodes) {
        if (node.children)
          node.value = node.children.reduce((v, c) => max(v, node.scale * c.value), -1)
        values[node.name] = node.value
      }
      return values
    }
    return {count: groups.length, look_up, finish}
  }
}
