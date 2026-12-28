// Write large files in order, to a local directory or an R2 bucket

#include "pentago/blocks/output.h"
#include "pentago/utility/debug.h"
#include "pentago/utility/log.h"
#include <chrono>
#include <condition_variable>
#include <curl/curl.h>
#include <deque>
#include <map>
#include <mutex>
#include <openssl/evp.h>
#include <strings.h>
#include <thread>
namespace pentago::blocks {

using std::condition_variable;
using std::deque;
using std::map;
using std::min;
using std::mutex;
using std::thread;
using std::unique_lock;

static vector<uint8_t> digest(const EVP_MD* kind, RawArray<const uint8_t> data) {
  vector<uint8_t> hash(EVP_MAX_MD_SIZE);
  unsigned size;
  GEODE_ASSERT(EVP_Digest(data.data(), data.size(), hash.data(), &size, kind, nullptr) == 1);
  hash.resize(size);
  return hash;
}

vector<uint8_t> md5(RawArray<const uint8_t> data) { return digest(EVP_md5(), data); }
vector<uint8_t> sha256(RawArray<const uint8_t> data) { return digest(EVP_sha256(), data); }

static string hex(const vector<uint8_t>& data) {
  string s;
  for (const int x : data) s += tfm::format("%02x", x);
  return s;
}

static RawArray<const uint8_t> bytes(const string& s) {
  return {int(s.size()), reinterpret_cast<const uint8_t*>(s.data())};
}

namespace {

struct reply_t {
  long status = 0;
  string body, etag, error;
};

}  // namespace

static size_t append_body(char* data, size_t size, size_t n, void* body) {
  static_cast<string*>(body)->append(data, size * n);
  return size * n;
}

static size_t find_etag(char* data, size_t size, size_t n, void* etag) {
  const string line(data, size * n);
  const auto lo = line.find('"'), hi = line.rfind('"');
  if (line.size() > 5 && !strncasecmp(line.c_str(), "etag:", 5) && lo < hi && hi != string::npos)
    *static_cast<string*>(etag) = line.substr(lo + 1, hi - lo - 1);
  return size * n;
}

// One request to R2's S3 compatible interface
static reply_t request_once(const destination_t& to, const string& method, const string& path,
                            RawArray<const uint8_t> data) {
  reply_t r;
  CURL* const curl = curl_easy_init();
  GEODE_ASSERT(curl);
  const string url = tfm::format("https://%s/%s/%s", to.host, to.bucket, path);
  char error[CURL_ERROR_SIZE] = "";
  curl_slist* headers = nullptr;
  for (const char* h : {"x-amz-content-sha256: UNSIGNED-PAYLOAD", "Content-Type: application/octet-stream", "Expect:"})
    headers = curl_slist_append(headers, h);
  curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl, CURLOPT_CUSTOMREQUEST, method.c_str());
  curl_easy_setopt(curl, CURLOPT_AWS_SIGV4, "aws:amz:auto:s3");
  curl_easy_setopt(curl, CURLOPT_USERPWD, to.user.c_str());
  curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, curl_off_t(data.size()));
  curl_easy_setopt(curl, CURLOPT_POSTFIELDS, data.size() ? (const char*)data.data() : "");
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
  curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, error);
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, append_body);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &r.body);
  curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, find_etag);
  curl_easy_setopt(curl, CURLOPT_HEADERDATA, &r.etag);
  curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 10000L);  // Give up on connections that stall
  curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 60L);
  curl_easy_setopt(curl, CURLOPT_UPLOAD_BUFFERSIZE, 2000000L);
  const CURLcode code = curl_easy_perform(curl);
  if (code == CURLE_OK)
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &r.status);
  else
    r.error = tfm::format("%s %s", curl_easy_strerror(code), error);
  curl_slist_free_all(headers);
  curl_easy_cleanup(curl);
  return r;
}

// Retry until success, and until the etag is right if one is given
static reply_t request(const destination_t& to, const string& method, const string& path,
                       RawArray<const uint8_t> data, const string& etag = "") {
  const int tries = 8;
  const string name = path.substr(0, 60);  // Upload ids are long
  for (int attempt = 0;; attempt++) {
    const auto r = request_once(to, method, path, data);
    // Completing an upload can fail with status 200
    if (r.status == 200 && r.body.find("<Error>") == string::npos && (etag.empty() || r.etag == etag))
      return r;
    const string problem = tfm::format("%s %s: status %d, etag '%s' %s %s", method, name, r.status, r.etag, r.error,
                                       r.body.substr(0, 300));
    const bool permanent = 400 <= r.status && r.status < 500 && r.status != 408 && r.status != 429;
    if (permanent || attempt == tries - 1)
      die("%s", problem);
    slog("retrying after %s", problem);
    std::this_thread::sleep_for(std::chrono::milliseconds(1000 << attempt));
  }
}

static string between(const string& s, const string& lo, const string& hi) {
  const auto i = s.find(lo);
  const auto j = i == string::npos ? i : s.find(hi, i);
  if (j == string::npos) die("no %s in '%s'", lo, s);
  return s.substr(i + lo.size(), j - i - lo.size());
}

destination_t::destination_t(const string& path) {
  if (path.rfind("r2:", 0)) {
    directory = path;
    return;
  }
  const auto colon = path.find(':', 3);
  if (colon == string::npos) die("expected r2:<account id>:<bucket>, got '%s'", path);
  const char *key = getenv("R2_ACCESS_KEY_ID"), *secret = getenv("R2_SECRET_ACCESS_KEY");
  if (!key || !secret) die("writing to R2 needs R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY in the environment");
  host = path.substr(3, colon - 3) + ".r2.cloudflarestorage.com";
  bucket = path.substr(colon + 1);
  user = tfm::format("%s:%s", key, secret);
  curl_global_init(CURL_GLOBAL_DEFAULT);
}

destination_t::~destination_t() {}

void destination_t::write(const string& name, RawArray<const uint8_t> data) const {
  if (remote()) {
    request(*this, "PUT", name, data, hex(md5(data)));
    return;
  }
  const string path = tfm::format("%s/%s", directory, name);
  FILE* const f = fopen(path.c_str(), "wb");
  if (!f) die("can't write '%s'", path);
  GEODE_ASSERT(fwrite(data.data(), 1, data.size(), f) == size_t(data.size()) && !fclose(f));
}

struct output_t::impl_t {
  static constexpr size_t part_size = 64 << 20;  // R2 wants all parts but the last to be the same size
  struct part_t {
    int number = 0;  // From 1
    vector<uint8_t> data;
  };

  const destination_t to;
  const string name;
  const size_t max_ready;  // Bounds memory
  FILE* file = nullptr;    // If local
  string upload_id;        // If remote

  mutable mutex mu;
  condition_variable cond;
  vector<uint8_t> current;
  deque<part_t> ready;
  uint64_t size = 0;
  int parts = 0;
  bool done = false;
  map<int,vector<uint8_t>> hashes;
  vector<thread> pool;

  impl_t(const destination_t& to, const string& name, const int uploads)
    : to(to), name(name), max_ready(2 * uploads) {
    GEODE_ASSERT(uploads > 0);
    if (to.remote()) {
      const auto id = between(request(to, "POST", name + "?uploads=", {}).body, "<UploadId>", "</UploadId>");
      char* const escaped = curl_easy_escape(nullptr, id.c_str(), id.size());
      upload_id = escaped;
      curl_free(escaped);
    } else {
      const string path = tfm::format("%s/%s", to.directory, name);
      file = fopen(path.c_str(), "wb");
      if (!file) die("can't write '%s'", path);
    }
    for (int i = 0; i < (to.remote() ? uploads : 1); i++)  // Local parts must be written in order
      pool.emplace_back([this]() { send_parts(); });
  }

  void send_parts() {
    for (;;) {
      part_t part;
      {
        unique_lock<mutex> lock(mu);
        cond.wait(lock, [this]() { return ready.size() || done; });
        if (ready.empty()) return;
        part = std::move(ready.front());
        ready.pop_front();
        cond.notify_all();
      }
      if (file) {
        GEODE_ASSERT(fwrite(part.data.data(), 1, part.data.size(), file) == part.data.size());
        continue;
      }
      const RawArray<const uint8_t> data(int(part.data.size()), part.data.data());
      const auto hash = md5(data);
      request(to, "PUT", tfm::format("%s?partNumber=%d&uploadId=%s", name, part.number, upload_id), data, hex(hash));
      unique_lock<mutex> lock(mu);
      hashes[part.number] = hash;
    }
  }

  // Call with the lock held
  void flush() {
    ready.push_back({++parts, std::move(current)});
    current = {};
    cond.notify_all();
  }

  uint64_t append(RawArray<const uint8_t> data) {
    unique_lock<mutex> lock(mu);
    GEODE_ASSERT(!done);
    cond.wait(lock, [this]() { return ready.size() < max_ready; });
    const uint64_t offset = size;
    size += data.size();
    for (const uint8_t* p = data.begin(); p != data.end();) {
      const size_t n = min(size_t(data.end() - p), part_size - current.size());
      if (current.empty()) current.reserve(part_size);
      current.insert(current.end(), p, p + n);
      p += n;
      if (current.size() == part_size) flush();
    }
    return offset;
  }

  void finish() {
    {
      unique_lock<mutex> lock(mu);
      GEODE_ASSERT(!done);
      if (current.size() || !parts) flush();
      done = true;
      cond.notify_all();
    }
    for (auto& t : pool) t.join();
    pool.clear();
    if (file) {
      GEODE_ASSERT(!fclose(file));
      return;
    }
    GEODE_ASSERT(int(hashes.size()) == parts);
    string body = "<CompleteMultipartUpload>";
    vector<uint8_t> all;
    for (const auto& [number, hash] : hashes) {
      body += tfm::format("<Part><PartNumber>%d</PartNumber><ETag>\"%s\"</ETag></Part>", number, hex(hash));
      all.insert(all.end(), hash.begin(), hash.end());
    }
    body += "</CompleteMultipartUpload>";
    // The whole file's etag is a hash of the parts' hashes, so this checks that they are all there in order
    const auto reply = request(to, "POST", tfm::format("%s?uploadId=%s", name, upload_id), bytes(body)).body;
    const auto expected = tfm::format("%s-%d", hex(md5(asarray(all))), parts);
    if (reply.find(expected) == string::npos) die("%s: expected etag %s, got '%s'", name, expected, reply);
  }
};

output_t::output_t(const destination_t& to, const string& name, const int uploads)
  : impl(new impl_t(to, name, uploads)) {}

output_t::~output_t() {
  GEODE_ASSERT(impl->pool.empty(), "output_t destroyed before finish");
}

uint64_t output_t::append(RawArray<const uint8_t> data) { return impl->append(data); }

uint64_t output_t::size() const {
  unique_lock<mutex> lock(impl->mu);
  return impl->size;
}

void output_t::finish() { impl->finish(); }

}  // namespace pentago::blocks
