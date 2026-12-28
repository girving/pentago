// Writing block files (format.md): the encoder, and packing of whole blocks into records
#pragma once

#include "pentago/base/section.h"
#include "pentago/base/superscore.h"
#include "pentago/utility/array.h"
#include "pentago/utility/noncopyable.h"
#include <memory>
#include <unordered_map>
#include <vector>
namespace pentago::blocks {

using std::unique_ptr;
using std::unordered_map;
using std::vector;

const int max_slice = 16;     // The model covers slices up to this
const int block_size = 8;     // Blocks have up to this many entries along each dimension
const int block_chunks = 16;  // Chunks of up to 4 entries along each dimension per block
const int header_size = 64;
const int record_size = 5 + 2 * block_chunks;  // Per block in the index

struct Model;
struct Tables;
struct Crc32;

// A model file and what is derived from it.  Immutable once loaded, so threads can share one.
struct codec_t : public noncopyable_t {
  const unique_ptr<const Model> model;
  const unique_ptr<const Tables> tables;
  const unique_ptr<const Crc32> crc32;

  codec_t(const string& path);
  ~codec_t();

  RawArray<const uint8_t> model_bytes() const;
};

// How blocks of one slice are numbered: sections in the order of descendent_sections, then in C order
struct numbering_t {
  const int slice;
  unordered_map<section_t,uint64_t> starts;
  uint64_t total;

  numbering_t(const int slice);
  ~numbering_t();

  uint64_t operator()(const section_t section, const Vector<uint8_t,4> block) const;
};

// Packs blocks into records.  Each thread needs its own.
class packer_t : public noncopyable_t {
  struct impl_t;
  const codec_t& codec;
  const unique_ptr<impl_t> impl;
public:
  // How many chunks were stored raw, either since the codec would expand them or since it failed on them
  uint64_t raw = 0;
  uint64_t failed = 0;

  packer_t(const codec_t& codec);
  ~packer_t();

  // Append the record for a block of (black wins, white wins) to out, and return its chunks' sizes.  Every
  // chunk is decoded from its stored form and compared with data.
  Vector<uint16_t,block_chunks> pack(const section_t section, const Vector<uint8_t,4> block, const uint64_t number,
                                     RawArray<const Vector<super_t,2>,4> data, vector<uint8_t>& out);

  // Decode a chunk and compare it with data.  This needs no padding after the chunk.
  bool check(const section_t section, const Vector<uint8_t,4> block, const uint64_t number, const int position,
             RawArray<const Vector<super_t,2>,4> data, RawArray<const uint8_t> chunk);
};

}  // namespace pentago::blocks
