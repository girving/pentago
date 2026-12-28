// WebAssembly interface to the chunk decoder, for web/worker/blocks.js.  See format.md for the file format.

#include "pentago/blocks/chunk.h"
namespace pentago::blocks {

// The model is embedded, so that the module is all a decoder needs
alignas(16) static const uint8_t model_bytes[] = {
#embed "pentago/blocks/model.bin"
};
static_assert(sizeof(model_bytes) == sizeof(Model));
static const Model& M = *reinterpret_cast<const Model*>(model_bytes);

static Tables T;
static Work W;
static Chunk chunk;
static Crc32 crc32;
alignas(16) static uint8_t input[max_chunk_size + decode_padding];

#define EXPORT(name) extern "C" __attribute__((export_name(#name)))

// Call once, before anything else
EXPORT(setup) void setup() {
  init(M, T);
  crc32.init();
}

// Where to put a stored chunk, and its slice, shape, and quadrants
EXPORT(input_ptr) void* input_ptr() { return input; }
EXPORT(chunk_ptr) void* chunk_ptr() { return &chunk; }

// Decode a stored chunk of the given size, up to entry last.  Returns whether it is intact and is the chunk
// asked for
EXPORT(decode) int decode(const int size, const int block, const int position, const int last) {
  return decode_chunk(M, T, crc32, chunk, block, position, input, size, W, last);
}

// Value of one state of the last chunk decoded: 1 if the side to move wins, 0 for a tie, -1 for a loss
EXPORT(value) int value(const int entry, const int rotations) {
  const uint8_t x = ((const uint8_t*)W.T[entry])[lane(rotations)];
  return (x & 1) - (x >> 2);
}

}  // namespace pentago::blocks
