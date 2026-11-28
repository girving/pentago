// rANS coding of ternary arrays using 8 concatenated streams
#pragma once

#include "pentago/shard/ternary.h"
#include "pentago/utility/vector.h"
namespace pentago {

static const int arithmetic_lanes = 8;

// Arithmetic-coded ternary data: symbol counts + compressed bytes
struct arithmetic_t {
  uint32_t version;
  Vector<uint64_t,3> counts;                       // measured counts of {0, 1, 2}
  Vector<uint32_t,arithmetic_lanes> stream_lengths; // bytes per stream
  Array<const uint8_t> data;                        // streams concatenated

  uint64_t total() const { return counts[0] + counts[1] + counts[2]; }

  // Size of the serialized form in bytes
  int serialized_size() const;
};

// Encode: measures distribution internally.  simd = false forces the scalar coder, for tests: both
// produce the same bytes.
arithmetic_t arithmetic_encode(const ternaries_t data, const bool simd = true);

// Decode: uses stored counts as weights.  simd = false forces the scalar decoder, for tests.
ternaries_t arithmetic_decode(const arithmetic_t encoded, const bool simd = true);

// Serialize an arithmetic_t to a self-contained byte buffer
Array<uint8_t> arithmetic_serialize(const arithmetic_t& group);

// Deserialize an arithmetic_t from a byte buffer
arithmetic_t arithmetic_deserialize(RawArray<const uint8_t> data);

}  // namespace pentago
