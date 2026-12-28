#include "pentago/blocks/pack.h"
#include "pentago/data/supertensor.h"
#include "pentago/utility/random.h"
#include "pentago/utility/range.h"
#include "pentago/utility/test_assert.h"
#include "pentago/utility/thread.h"
namespace pentago::blocks {
namespace {

typedef Array<const Vector<super_t,2>,4> block_data_t;

const codec_t& test_codec() {
  static const codec_t codec("pentago/blocks/model.bin");
  return codec;
}

// Call f(section, block, data) on some blocks of a real slice
template<class F> void real_blocks(const int slice, const int limit, F&& f) {
  int seen = 0;
  for (const auto& reader : open_supertensors(tfm::format("data/slice-%d.pentago", slice))) {
    const auto blocks = Vector<int,4>(reader->header.blocks);
    for (const int a : range(blocks[0]))
      for (const int b : range(blocks[1]))
        for (const int c : range(blocks[2]))
          for (const int d : range(blocks[3])) {
            if (seen++ >= limit) return;
            const auto block = Vector<uint8_t,4>(vec(a, b, c, d));
            f(reader->header.section, block, reader->read_block(block));
          }
  }
}

// Check each chunk of a record, given its sizes
void check_record(packer_t& packer, const section_t section, const Vector<uint8_t,4> block, const uint64_t number,
                  const block_data_t data, const vector<uint8_t>& record, const Vector<uint16_t,block_chunks>& sizes) {
  size_t start = 0;
  for (const int k : range(block_chunks)) {
    if (!sizes[k]) continue;
    ASSERT_TRUE(packer.check(section, block, number, k, data, {sizes[k], &record[start]}));
    start += sizes[k];
  }
  PENTAGO_ASSERT_EQ(start, record.size());
}

TEST(numbering) {
  // Every block has its own number, and they fill the range
  for (const int slice : range(7)) {
    const numbering_t numbering(slice);
    PENTAGO_ASSERT_LT(0, numbering.total);
    vector<bool> seen(numbering.total);
    for (const auto& [section, start] : numbering.starts) {
      const auto shape = section.shape();
      for (const int a : range((shape[0] + 7) / 8))
        for (const int b : range((shape[1] + 7) / 8))
          for (const int c : range((shape[2] + 7) / 8))
            for (const int d : range((shape[3] + 7) / 8)) {
              const uint64_t n = numbering(section, Vector<uint8_t,4>(vec(a, b, c, d)));
              PENTAGO_ASSERT_LT(n, numbering.total);
              ASSERT_FALSE(seen[n]);
              seen[n] = true;
            }
    }
    for (const bool s : seen) ASSERT_TRUE(s);
  }
}

TEST(real) {
  init_threads(-1, -1);
  packer_t packer(test_codec());
  uint64_t raw_size = 0, size = 0;
  for (const int slice : range(9))
    real_blocks(slice, 200, [&](const section_t section, const Vector<uint8_t,4> block, const block_data_t data) {
      vector<uint8_t> record;
      const auto sizes = packer.pack(section, block, 7, data, record);
      check_record(packer, section, block, 7, data, record, sizes);
      raw_size += 64 * data.flat().size();
      size += record.size();
    });
  PENTAGO_ASSERT_EQ(packer.failed, 0);
  PENTAGO_ASSERT_LT(size, raw_size / 4);
}

// Values the model finds absurd, or that break its rules, are stored raw
TEST(noise) {
  init_threads(-1, -1);
  Random random(8131);
  packer_t packer(test_codec());
  for (const int slice : {2, 8}) {
    const auto raw = packer.raw, failed = packer.failed;
    real_blocks(slice, 400, [&](const section_t section, const Vector<uint8_t,4> block, const block_data_t data) {
      const auto noise = data.copy();
      for (auto& wins : noise.flat()) {
        const auto a = random_super(random), b = random_super(random);
        wins = vec(a, b & ~a);
      }
      vector<uint8_t> record;
      const auto sizes = packer.pack(section, block, 3, noise, record);
      check_record(packer, section, block, 3, noise, record, sizes);
    });
    PENTAGO_ASSERT_LT(raw, packer.raw);
    if (slice == 2)  // No lines are complete, so there are no rules to break
      PENTAGO_ASSERT_EQ(failed, packer.failed);
    else
      PENTAGO_ASSERT_LT(failed, packer.failed);
  }
}

TEST(corrupt) {
  init_threads(-1, -1);
  packer_t packer(test_codec());
  real_blocks(8, 3, [&](const section_t section, const Vector<uint8_t,4> block, const block_data_t data) {
    vector<uint8_t> record;
    const int size = packer.pack(section, block, 5, data, record)[0];
    record.resize(size);
    const auto check = [&](const uint64_t number, const int position, const int size) {
      return packer.check(section, block, number, position, data, {size, record.data()});
    };
    ASSERT_TRUE(check(5, 0, size));
    ASSERT_FALSE(check(6, 0, size));  // Another block's chunk
    ASSERT_FALSE(check(5, 0, size - 1));
    ASSERT_FALSE(check(5, 0, 0));
    for (const int i : range(size)) {
      record[i] ^= 1 << i % 8;
      ASSERT_FALSE(check(5, 0, size));
      record[i] ^= 1 << i % 8;
    }
  });
}

}  // namespace
}  // namespace pentago::blocks
