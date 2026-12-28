// Convert supertensor files into block files (format.md), checking every chunk as it is written

#include "pentago/blocks/output.h"
#include "pentago/blocks/pack.h"
#include "pentago/gcs/gcs.h"
#include "pentago/gcs/stream.h"
#include "pentago/utility/debug.h"
#include "pentago/utility/log.h"
#include "pentago/utility/range.h"
#include "pentago/utility/thread.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <getopt.h>
#include <mutex>
#include <thread>
namespace pentago::blocks {
namespace {

using std::atomic;
using std::min;
using std::mutex;
using std::pair;
using std::sort;
using std::thread;
using std::unique_lock;

struct options_t {
  string model = "pentago/blocks/model.bin";
  string input, output;
  vector<int> slices;
  int threads = 0;            // 0 for one per CPU
  int uploads = 24;           // Threads sending parts to R2
  uint64_t max_blocks = 0;    // If nonzero, stop each slice early, to time a sample
  string credentials;
};

options_t parse_options(int argc, char** argv) {
  options_t o;
  static const option options[] = {
      {"help", no_argument, 0, 'h'},
      {"model", required_argument, 0, 'm'},
      {"threads", required_argument, 0, 't'},
      {"uploads", required_argument, 0, 'u'},
      {"max-blocks", required_argument, 0, 'n'},
      {"credentials", required_argument, 0, 'c'},
      {0, 0, 0, 0},
  };
  for (;;) {
    int option = 0;
    const int c = getopt_long(argc, argv, "", options, &option);
    if (c == -1) break;
    switch (c) {
      case 'h':
        slog("usage: convert [options] <input> <output> <slice>...");
        slog("Convert slice-N.pentago to slice-N.blocks and slice-N.index, and copy the model alongside.");
        slog("Input is a directory or gs://bucket.  Output is a directory or r2:<account id>:<bucket>, which needs");
        slog("R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY in the environment.");
        slog("  -h, --help              Display usage information and quit");
        slog("  --model FILE            Codec model (default: pentago/blocks/model.bin)");
        slog("  --threads N             CPU worker threads (default: one per CPU)");
        slog("  --uploads N             Parts to upload at once (default: 24)");
        slog("  --max-blocks N          Stop each slice after N blocks, leaving an incomplete index, to time a sample");
        slog("  --credentials FILE      GCS service account JSON key file, or 'metadata' to use the service account");
        slog("                          of the Google Cloud machine we are on (required for gs:// paths)");
        exit(0);
      case 'm': o.model = optarg; break;
      case 't': o.threads = atoi(optarg); break;
      case 'u': o.uploads = atoi(optarg); break;
      case 'n': o.max_blocks = atoll(optarg); break;
      case 'c': o.credentials = optarg; break;
      default: die("bad options: see convert --help");
    }
  }
  if (argc - optind < 3) die("expected an input, an output, and slices: see convert --help");
  o.input = argv[optind++];
  o.output = argv[optind++];
  for (; optind < argc; optind++) {
    char* end;
    const long slice = strtol(argv[optind], &end, 10);
    if (*end || end == argv[optind] || slice < 0 || slice > max_slice)
      die("bad slice '%s': expected 0 to %d", argv[optind], max_slice);
    o.slices.push_back(slice);
  }
  if (!o.threads) o.threads = thread::hardware_concurrency();
  if (o.threads < 1 || o.uploads < 1) die("--threads and --uploads must be positive");
  if (is_gcs_path(o.input) && o.credentials.empty()) die("--credentials is required for gs:// paths");
  return o;
}

vector<uint8_t> file_header(const char* magic, const int slice, const vector<uint8_t>& model_hash) {
  vector<uint8_t> header(header_size);
  GEODE_ASSERT(strlen(magic) == 20 && model_hash.size() == 32);
  memcpy(&header[0], magic, 20);
  header[20] = slice;
  memcpy(&header[32], model_hash.data(), 32);
  return header;
}

// Check that records cover a block file of the given size exactly
void check_index(const vector<uint8_t>& index, const uint64_t file_size) {
  const uint64_t blocks = (index.size() - header_size) / record_size;
  vector<pair<uint64_t,uint32_t>> records(blocks);
  for (uint64_t i = 0; i < blocks; i++) {
    const uint8_t* const p = &index[header_size + record_size * i];
    uint16_t sizes[block_chunks];
    memcpy(&records[i].first, p, 5);
    memcpy(sizes, p + 5, sizeof(sizes));
    for (const auto size : sizes) records[i].second += size;
  }
  sort(records.begin(), records.end());
  uint64_t end = header_size;
  for (const auto& [offset, size] : records) {
    if (offset != end || !size) die("the index has a gap or overlap at %d", end);
    end += size;
  }
  if (end != file_size) die("the index covers %d of %d bytes", end, file_size);
}

double seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void convert_slice(const options_t& o, const codec_t& codec, const destination_t& to, const int slice) {
  const double start = seconds();
  const auto model_hash = sha256(codec.model_bytes());
  const numbering_t numbering(slice);
  auto index = file_header("pentago index v2   \n", slice, model_hash);
  index.resize(header_size + record_size * numbering.total);

  supertensor_stream_t stream(tfm::format("%s/slice-%d.pentago", o.input, slice), 6LL << 30, 16);
  GEODE_ASSERT(uint64_t(stream.total_blocks()) == numbering.total);
  const uint64_t todo = o.max_blocks ? min(o.max_blocks, numbering.total) : numbering.total;

  output_t file(to, tfm::format("slice-%d.blocks", slice), o.uploads);
  file.append(asarray(file_header("pentago blocks v1  \n", slice, model_hash)));

  atomic<uint64_t> claimed(0), done(0), old_size(0), raw(0), failed(0);
  mutex progress_mutex;
  double last_progress = start;

  const auto convert_blocks = [&]() {
    packer_t packer(codec);

    // Records are gathered into a buffer, then appended together
    const size_t enough = 1 << 20;
    struct record_t {
      uint64_t number;
      uint64_t start;  // In buffer
      Vector<uint16_t,block_chunks> sizes;
    };
    vector<uint8_t> buffer;
    vector<record_t> records;
    const auto flush = [&]() {
      if (records.empty()) return;
      const uint64_t base = file.append(asarray(buffer));
      for (const auto& r : records) {
        uint8_t* const p = &index[header_size + record_size * r.number];
        if (std::any_of(p, p + record_size, [](const uint8_t x) { return x; })) die("block %d seen twice", r.number);
        const uint64_t offset = base + r.start;
        memcpy(p, &offset, 5);
        memcpy(p + 5, r.sizes.data(), 2 * block_chunks);
      }
      buffer.clear();
      records.clear();
    };

    while (claimed++ < todo) {
      const auto block = stream.next();
      if (!block) break;
      const auto data = supertensor_stream_t::decompress(block);
      const uint64_t number = numbering(block.section, block.block);
      const uint64_t start = buffer.size();
      records.push_back({number, start, packer.pack(block.section, block.block, number, data, buffer)});
      if (buffer.size() >= enough) flush();

      old_size += block.compressed.size();
      const uint64_t n = ++done;
      if (n % 1000 == 0) {
        unique_lock<mutex> lock(progress_mutex);
        const double now = seconds();
        if (now - last_progress > 15) {
          last_progress = now;
          slog("slice %d: %.1f%%, %d of %d blocks, %.0f s, %.0f s left", slice, 100. * n / todo, n, todo, now - start,
               (now - start) * (todo - n) / n);
        }
      }
    }
    flush();
    raw += packer.raw;
    failed += packer.failed;
  };
  vector<thread> pool;
  for (int i = 0; i < o.threads; i++)
    pool.emplace_back([&]() {
      try {
        convert_blocks();
      } catch (const std::exception& e) {
        die("slice %d: %s", slice, e.what());
      }
    });
  for (auto& t : pool) t.join();
  stream.check_reader_error();
  if (done != todo) die("slice %d: converted %d of %d blocks", slice, done.load(), todo);
  file.finish();

  // Write the index last, since without it the slice isn't there
  if (todo == numbering.total) check_index(index, file.size());
  output_t index_file(to, tfm::format("slice-%d.index", slice), min(o.uploads, 8));
  index_file.append(asarray(index));
  index_file.finish();
  slog("slice %d done: %d blocks, %.4f GB to %.4f GB plus %.4f GB of index, %d raw chunks, %d failed, %.1f s", slice,
       todo, old_size / 1e9, file.size() / 1e9, index.size() / 1e9, raw.load(), failed.load(), seconds() - start);
}

void toplevel(int argc, char** argv) {
  const auto o = parse_options(argc, argv);
  if (o.credentials.size()) gcs_init(o.credentials);
  const codec_t codec(o.model);
  const destination_t to(o.output);
  to.write("model.bin", codec.model_bytes());
  for (const int slice : o.slices)
    convert_slice(o, codec, to, slice);
}

}  // namespace
}  // namespace pentago::blocks

int main(int argc, char** argv) {
  try {
    pentago::blocks::toplevel(argc, argv);
    return 0;
  } catch (const std::exception& e) {
    pentago::die("%s", e.what());
  }
}
