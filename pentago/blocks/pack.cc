// Writing block files (format.md): the encoder, and packing of whole blocks into records

#include "pentago/blocks/pack.h"
#include "pentago/blocks/chunk.h"
#include "pentago/end/sections.h"
#include "pentago/utility/ceil_div.h"
#include "pentago/utility/debug.h"
#include <algorithm>
#include <cstdio>
namespace pentago::blocks {

using std::get;
using std::make_unique;
using std::reverse;

static_assert(block_chunks == (block_size / C) * (block_size / C) * (block_size / C) * (block_size / C));

static unique_ptr<const Model> load_model(const string& path) {
  auto model = make_unique<Model>();
  FILE* const f = fopen(path.c_str(), "rb");
  if (!f) die("can't open model '%s'", path);
  if (fread(model.get(), sizeof(Model), 1, f) != 1 || fgetc(f) != EOF)
    die("model '%s' is not %d bytes", path, sizeof(Model));
  fclose(f);
  return model;
}

static unique_ptr<const Tables> derive_tables(const Model& model) {
  auto tables = make_unique<Tables>();
  init(model, *tables);
  return tables;
}

static unique_ptr<const Crc32> make_crc32() {
  auto crc32 = make_unique<Crc32>();
  crc32->init();
  return crc32;
}

codec_t::codec_t(const string& path)
  : model(load_model(path)), tables(derive_tables(*model)), crc32(make_crc32()) {}

codec_t::~codec_t() {}

RawArray<const uint8_t> codec_t::model_bytes() const {
  return {int(sizeof(Model)), reinterpret_cast<const uint8_t*>(model.get())};
}

static Vector<int,4> section_blocks(const section_t section) {
  const auto shape = section.shape();
  return vec(ceil_div(shape[0], block_size), ceil_div(shape[1], block_size),
             ceil_div(shape[2], block_size), ceil_div(shape[3], block_size));
}

numbering_t::numbering_t(const int slice)
  : slice(slice), total(0) {
  GEODE_ASSERT(0 <= slice && slice <= max_slice);
  const auto slices = end::descendent_sections(section_t(), slice);
  for (const auto section : slices.at(slice)->sections) {
    starts[section] = total;
    const auto blocks = section_blocks(section);
    total += uint64_t(blocks[0]) * blocks[1] * blocks[2] * blocks[3];
  }
}

numbering_t::~numbering_t() {}

uint64_t numbering_t::operator()(const section_t section, const Vector<uint8_t,4> block) const {
  const auto blocks = section_blocks(section);
  uint64_t n = 0;
  for (int d = 0; d < 4; d++) {
    GEODE_ASSERT(block[d] < blocks[d]);
    n = n * blocks[d] + block[d];
  }
  return starts.at(section) + n;
}

namespace {

// The encoding counterpart of Dec.  run() visits states in decoding order, but rANS encodes backwards, so
// first record every symbol, then code them for whichever set of tables we like.
struct Enc {
  const u8x16 (*truth)[16];  // By entry
  const u8x16* current;
  bool broken;                // Did the rules contradict the truth?
  vector<uint32_t> symbols;   // Frequency table index | symbol << 16, where symbols are 0 = loss, 1 = tie, 2 = win
  vector<uint16_t> words;

  void start(const u8x16 (*truth)[16]) {
    this->truth = truth;
    broken = false;
    symbols.clear();
  }

  void entry(const int e) { current = truth[e]; }

  void step(const int stage, const int group, const uint16_t* cells, const u8x16 known, u8x16& values) {
    const u8x16 x = current[group];
    broken |= any((values ^ x) & known);
    for (int i = 0; i < 16; i++)
      if (cells[i] != CLOSED)
        symbols.push_back((stage * 2049 + cells[i]) | (x[i] == 1 ? 2 : x[i] == 4 ? 0 : 1) << 16);
      else  // Keep the lanes in step
        symbols.push_back(skip);
    values = x;
  }

  // Write a payload using one set of frequency tables
  void finish(const uint32_t (*tab)[2049], const int set, vector<uint8_t>& out) {
    uint32_t lanes[NL];
    for (auto& x : lanes) x = 1 << 16;
    words.clear();
    for (size_t i = symbols.size(); i--;) {
      if (symbols[i] == skip) continue;
      const int cell = symbols[i] & 0xffff, symbol = symbols[i] >> 16;
      const uint32_t e = tab[cell / 2049][cell % 2049], c1 = e & 0xffff, c2 = e >> 16;
      const uint32_t lo = symbol == 0 ? 0 : symbol == 1 ? c1 : c2;
      const uint32_t freq = (symbol == 0 ? c1 : symbol == 1 ? c2 : 4096) - lo;
      uint32_t& x = lanes[i % NL];
      if (x >= uint64_t(freq) << 20) {
        words.push_back(x);
        x >>= 16;
      }
      x = (x / freq << 12) + x % freq + lo;
    }
    reverse(words.begin(), words.end());
    out.resize(coded_overhead + 2 * words.size());
    out[0] = set;
    memcpy(&out[1], lanes, 4 * NL);
    if (words.size()) memcpy(&out[coded_overhead], words.data(), 2 * words.size());
  }

private:
  static constexpr uint32_t skip = ~uint32_t(0);
};

// One chunk's contents
struct contents_t {
  Chunk chunk;
  u8x16 values[entries][16];      // In the layout of Work::T
  uint8_t raw[1 + 64 * entries];  // As a raw payload
  int raw_size;
};

}  // namespace

struct packer_t::impl_t {
  Work work;
  contents_t contents;
  Enc enc;
  vector<uint8_t> best, trial, padded;

  // Cut one chunk out of a block
  void cut(const section_t section, const Vector<uint8_t,4> block, const int position,
           RawArray<const Vector<super_t,2>,4> data) {
    Chunk& chunk = contents.chunk;
    const auto shape = data.shape();
    const int slice = section.sum();
    const int turn = slice & 1;
    int lo[4];
    chunk.n = slice;
    for (int d = 0; d < 4; d++) {
      lo[d] = (position >> (3 - d) & 1) * C;
      chunk.w[d] = std::min(C, shape[d] - lo[d]);
      const auto quadrants = get<0>(rotation_minimal_quadrants(section.counts[d]));
      for (int i = 0; i < chunk.w[d]; i++) {
        const auto q = quadrants[block_size * block[d] + lo[d] + i];
        for (int s = 0; s < 2; s++) chunk.q[d][i][s] = unpack(q, s ^ turn);
      }
    }
    contents.raw_size = 1 + 64 * count_entries(chunk);
    memset(contents.raw, 0, contents.raw_size);
    contents.raw[0] = raw_tag;
    uint8_t* raw = contents.raw + 1;
    for (int a = 0; a < chunk.w[0]; a++)
      for (int b = 0; b < chunk.w[1]; b++)
        for (int c = 0; c < chunk.w[2]; c++)
          for (int d = 0; d < chunk.w[3]; d++, raw += 64) {
            const auto& wins = data(lo[0] + a, lo[1] + b, lo[2] + c, lo[3] + d);
            const uint8_t *mine = reinterpret_cast<const uint8_t*>(&wins[turn]),
                          *theirs = reinterpret_cast<const uint8_t*>(&wins[1 - turn]);
            uint8_t* values = (uint8_t*)contents.values[entry_index(a, b, c, d)];
            for (int r = 0; r < 256; r++) {
              const int win = mine[r >> 3] >> (r & 7) & 1, loss = theirs[r >> 3] >> (r & 7) & 1;
              values[lane(r)] = win | loss << 2;
              raw[r >> 2] |= (win | loss << 1) << 2 * (r & 3);
            }
          }
  }

  // Does a stored chunk decode to the current contents?
  bool check(const codec_t& codec, const uint64_t number, const int position, RawArray<const uint8_t> data) {
    padded.assign(data.begin(), data.end());
    padded.resize(data.size() + decode_padding);
    memset(work.T, 0xa5, sizeof(work.T));  // So that values left over from encoding can't pass
    const Chunk& chunk = contents.chunk;
    if (!decode_chunk(*codec.model, *codec.tables, *codec.crc32, chunk, number, position, padded.data(), data.size(),
                      work))
      return false;
    for (int a = 0; a < chunk.w[0]; a++)
      for (int b = 0; b < chunk.w[1]; b++)
        for (int c = 0; c < chunk.w[2]; c++) {
          const int e = entry_index(a, b, c, 0);
          if (memcmp(work.T[e], contents.values[e], sizeof(work.T[e]) * chunk.w[3])) return false;
        }
    return true;
  }
};

packer_t::packer_t(const codec_t& codec)
  : codec(codec), impl(new impl_t) {}

packer_t::~packer_t() {}

Vector<uint16_t,block_chunks> packer_t::pack(const section_t section, const Vector<uint8_t,4> block,
                                             const uint64_t number, RawArray<const Vector<super_t,2>,4> data,
                                             vector<uint8_t>& out) {
  const Model& model = *codec.model;
  const auto shape = data.shape();
  auto& contents = impl->contents;
  auto& best = impl->best;
  Vector<uint16_t,block_chunks> sizes;
  for (int position = 0; position < block_chunks; position++) {
    bool present = true;
    for (int d = 0; d < 4; d++) present &= (position >> (3 - d) & 1) * C < shape[d];
    if (!present) continue;
    impl->cut(section, block, position, data);

    // Code it with each set of tables, and keep the smallest
    Enc& enc = impl->enc;
    enc.start(contents.values);
    run(model, *codec.tables, contents.chunk, impl->work, enc);
    best.clear();
    for (int set = 0; set < KT; set++) {
      enc.finish(model.tab[slot(contents.chunk.n)][set], set, impl->trial);
      if (best.empty() || impl->trial.size() < best.size()) best.swap(impl->trial);
    }

    // Store it, then check that it reads back
    const auto store = [&](RawArray<const uint8_t> payload) {
      const uint32_t crc = codec.crc32->chunk(contents.chunk.n, number, position, payload.data(), payload.size());
      const size_t start = out.size();
      const auto* const c = reinterpret_cast<const uint8_t*>(&crc);
      out.insert(out.end(), c, c + 4);
      out.insert(out.end(), payload.begin(), payload.end());
      const int size = out.size() - start;
      if (!impl->check(codec, number, position, {size, &out[start]})) {
        out.resize(start);
        return false;
      }
      sizes[position] = size;
      return true;
    };
    const bool expands = int(best.size()) > contents.raw_size;
    const bool coded = !enc.broken && !expands && store(asarray(best));
    if (!coded) {
      raw++;
      failed += enc.broken || !expands;
      GEODE_ASSERT(store({contents.raw_size, contents.raw}));
    }
  }
  return sizes;
}

bool packer_t::check(const section_t section, const Vector<uint8_t,4> block, const uint64_t number, const int position,
                     RawArray<const Vector<super_t,2>,4> data, RawArray<const uint8_t> chunk) {
  impl->cut(section, block, position, data);
  return impl->check(codec, number, position, chunk);
}

}  // namespace pentago::blocks
