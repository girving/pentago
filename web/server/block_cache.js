// Asynchronous block cache
//
// A Javascript version of block_cache_t that does not know how to get its own
// data.  This is used to lift control flow into the asynchronous world of
// node.js, which is responsible to actually retrieving the data via
// asynchronous range requests.

'use strict'
const board_t = require('./board.js')
const tables = require('./tables.js')
const {LRU} = require('./lru.js')
const xz = require('./xz.js')
const {board_section, transform_section, section_sig, standardize_section, section_sum, section_shape,
       global_transform_board, descendent_sections} = require('./sections.js')
const ceil = Math.ceil
const floor = Math.floor
const max = Math.max
const min = Math.min

// Parameters
const block_size = 8

// Useful types
//   type section_t: see sections.js
//   type block_t = [section_t, [int]*4]

// Flakiness for unit tests
let flake_probability = 0
const set_flaky = p => { flake_probability = p }

function block_shape(section, block) {  // → int
  return section_shape(section).map((s, i) => min(block_size, s - block_size * block[i]))
}

// Uninterleave buffer viewed as Array<Vector<super_t,2>>
function uninterleave(data) {
  // Each 512 bit sequence of the form
  //   a0 b0 a1 b1 ... a255 b255
  // is turned into
  //   a0 a1 ... a255 b0 b1 ... b255
  if (data.length % 64)
    throw Error('uninterleave: length ' + data.length + ' not a multiple of 64')
  const out = Buffer.alloc(data.length)
  for (let i = 0; i < data.length; i += 64) {
    for (let j = 0; j < 32; j++) {
      let x = data[i + j * 2] | data[i + j * 2 + 1] << 8
      x = (x | x << 15) & 0x55555555
      x = (x | x >> 1) & 0x33333333
      x = (x | x >> 2) & 0x0f0f0f0f
      x = (x | x >> 4)
      out[i + j] = x & 0xff
      out[i + j + 32] = x >> 16 & 0xff
    }
  }
  return out
}

function supertensor_index_t(sections) {
  const compact_blob_size = 12
  const section_blocks = s => section_shape(s).map(n => ceil(n / block_size))

  // Offsets into the index file
  let offset = 24
  const section_offset = {}
  for (const s of sections) {
    section_offset['' + s] = offset
    const blocks = section_blocks(s)
    offset += compact_blob_size * blocks[0] * blocks[1] * blocks[2] * blocks[3]
  }

  // Where is the compact_blob_t for this block in the index file?
  this.blob_location = block => {
    const [section, I] = block
    const shape = section_blocks(section)
    for (let i = 0; i < 4; i++)
      if (!(0 <= I[i] && I[i] < shape[i]))
        throw Error('section [' + section + '], shape [' + shape + '], invalid block [' + I + ']')
    return {offset: section_offset['' + section] +
                    compact_blob_size * ((((I[0] * shape[1]) + I[1]) * shape[2] + I[2]) * shape[3] + I[3]),
            size: compact_blob_size}
  } 

  // Decode a compact_blob_t
  this.block_location = blob => {
    if (blob.length != compact_blob_size)
      throw Error('expected size ' + compact_blob_size + ', got size ' + blob.length)
    return {offset: blob.readUInt32LE(0) + blob.readUInt32LE(4) * 4294967296,
            size: blob.readUInt32LE(8)}
  }
}

function block_cache_t(memory_limit) {
  // block_t → uncompressed Buffer (may be empty to indicate pending)
  const lru = LRU(memory_limit, data => data.length)

  // Do we have a block?
  this.contains = block => lru.has('' + block)

  // Add data for a block
  const set = async (block, compressed) => {
    if (Math.random() < flake_probability)
      throw Error('flaking for unit test purposes')
    const shape = block_shape(block[0], block[1])
    const expected = 64 * shape[0] * shape[1] * shape[2] * shape[3]
    const data = xz.decompress(compressed, expected)
    lru.set('' + block, uninterleave(data))
  }

  // Location information about a board
  const board_info = board => {
    if (board.middle)
      throw Error('board_info: middle board ' + board.name + ' not supported')

    // Account for global symmetries
    const [section, symmetry1] = standardize_section(board_section(board))
    const quads = global_transform_board(symmetry1, board)

    // Account for local symmetries
    const index = [0,0,0,0]
    let local_rotations = 0
    for (let i = 0; i < 4; i++) {
      const ir = tables.rotation_minimal_quadrants_inverse[quads[i]]
      index[i] = ir >> 2
      local_rotations |= (ir&3) << 2*i
    }

    // Collect location info
    const block = index.map(i => floor(i / block_size))
    const shape = block_shape(section, block)
    const I = index.map(i => i % block_size)
    const flat = I[3] + shape[3] * (I[2] + shape[2] * (I[1] + shape[1] * I[0]))
    return [section, block, flat, local_rotations]
  }

  // Look up the section and block containing a given board
  const board_block = board => {
    const [section, block, flat, local_rotations] = board_info(board)
    return [section, block]
  }

  // 1 if the player to move wins, 0 for tie, -1 if the player to move loses
  // Works only if !middle and !done.
  const value_helper = board => {
    const [section, block, flat, local_rotations] = board_info(board)
    const data = lru.get('' + [section, block])
    if (!data)
      throw Error('block_cache_t: section [' + section + '], block [' + block + '] missing')
    const turn = section_sum(section) & 1
    const bit = i => data[i >> 3] >> (i & 7) & 1
    const offset = flat * 512 + local_rotations
    return bit(offset + 256 * turn) - bit(offset + 256 * (1 - turn))
  }

  // 1 if the player to move wins, 0 for tie, -1 if the player to move loses
  const value = board => {
    if (board.done())
      return board.immediate_value()
    else if (!board.middle) {
      // If we're not at a half move, look up the result
      return value_helper(board)
    } else {
      let best = -1
      for (const move of board.moves()) {
        best = max(best, -value(move))
        if (best == 1)
          break
      }
      return best
    }
  }

  // Public methods
  this.set = set
  this.board_block = board_block
  this.value = value
}

// Primary exports
exports.descendent_sections = descendent_sections
exports.supertensor_index_t = supertensor_index_t
exports.block_cache_t = block_cache_t

// Unit test exports
exports.set_flaky = set_flaky
exports.board_section = board_section
exports.transform_section = transform_section
exports.standardize_section = standardize_section
exports.section_sum = section_sum
exports.section_shape = section_shape
exports.block_shape = block_shape
exports.global_transform_board = global_transform_board
exports.uninterleave = uninterleave
exports.section_sig = section_sig
