// Convert small slices with the real program, then read them back
//
// Runs from the source root, since it reads data/.  meson.build defines the path CONVERT.

#include "pentago/blocks/output.h"
#include "pentago/blocks/pack.h"
#include "pentago/data/supertensor.h"
#include "pentago/utility/exceptions.h"
#include "pentago/utility/log.h"
#include "pentago/utility/range.h"
#include "pentago/utility/temporary.h"
#include "pentago/utility/test_assert.h"
#include "pentago/utility/thread.h"
#include <cstring>
#include <fstream>
namespace pentago::blocks {
namespace {

vector<uint8_t> read(const string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f.good()) throw OSError(tfm::format("can't open '%s'", path));
  return vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

string hex(const vector<uint8_t>& data) {
  string s;
  for (const int x : data) s += tfm::format("%02x", x);
  return s;
}

TEST(convert) {
  init_threads(-1, -1);
  const int slices = 8;
  tempdir_t tmp("convert");
  string cmd = tfm::format("%s --threads 4 data %s", CONVERT, tmp.path);
  for (const int slice : range(slices)) cmd += tfm::format(" %d", slice);
  slog(cmd);
  PENTAGO_ASSERT_EQ(system(cmd.c_str()), 0);

  const codec_t codec(tmp.path + "/model.bin");
  const auto model_hash = sha256(codec.model_bytes());
  packer_t packer(codec);
  vector<uint8_t> everything;  // Sizes and chunks in order of block number, since records can be in any order
  for (const int slice : range(slices)) {
    const auto blocks = read(tfm::format("%s/slice-%d.blocks", tmp.path, slice));
    const auto index = read(tfm::format("%s/slice-%d.index", tmp.path, slice));
    const numbering_t numbering(slice);
    for (const auto& file : {blocks, index}) {
      PENTAGO_ASSERT_LE(header_size, file.size());
      PENTAGO_ASSERT_EQ(int(file[20]), slice);
      ASSERT_TRUE(std::equal(model_hash.begin(), model_hash.end(), file.begin() + 32));
    }
    PENTAGO_ASSERT_EQ(index.size(), header_size + record_size * numbering.total);

    vector<string> chunks(numbering.total);
    for (const auto& reader : open_supertensors(tfm::format("data/slice-%d.pentago", slice))) {
      const auto section = reader->header.section;
      const auto shape = Vector<int,4>(reader->header.blocks);
      for (const int a : range(shape[0]))
        for (const int b : range(shape[1]))
          for (const int c : range(shape[2]))
            for (const int d : range(shape[3])) {
              const auto block = Vector<uint8_t,4>(vec(a, b, c, d));
              const auto data = reader->read_block(block);
              const uint64_t number = numbering(section, block);
              const uint8_t* const record = &index[header_size + record_size * number];
              uint64_t offset = 0;
              Vector<uint16_t,block_chunks> sizes;
              memcpy(&offset, record, 5);
              memcpy(sizes.data(), record + 5, 2 * block_chunks);
              const uint64_t start = offset;
              for (const int k : range(block_chunks)) {
                if (!sizes[k]) continue;
                PENTAGO_ASSERT_LE(offset + sizes[k], blocks.size());
                ASSERT_TRUE(packer.check(section, block, number, k, data, {sizes[k], &blocks[offset]}));
                offset += sizes[k];
              }
              chunks[number] = string(record + 5, record + record_size) + string(&blocks[start], &blocks[offset]);
            }
    }
    for (const auto& c : chunks) everything.insert(everything.end(), c.begin(), c.end());
  }

  // Any change here means that new files would differ from the ones the backend reads
  PENTAGO_ASSERT_EQ(hex(sha256(asarray(everything))), "1f13f4350dd4c790f18ccebacb73a087c75fb8d3610b77c15c6257f4b4949b9a");
}

}  // namespace
}  // namespace pentago::blocks
