// Write large files in order, to a local directory or an R2 bucket
#pragma once

#include "pentago/utility/array.h"
#include "pentago/utility/noncopyable.h"
#include <memory>
#include <string>
#include <vector>
namespace pentago::blocks {

using std::string;
using std::unique_ptr;
using std::vector;

vector<uint8_t> md5(RawArray<const uint8_t> data);
vector<uint8_t> sha256(RawArray<const uint8_t> data);

// Where output files go: either a directory, or r2:<account id>:<bucket>, with an API token's keys in the
// environment as R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY.
struct destination_t {
  string directory;
  string host, bucket, user;  // For R2

  destination_t(const string& path);
  ~destination_t();

  bool remote() const { return host.size(); }

  // Write a small file at once
  void write(const string& name, RawArray<const uint8_t> data) const;
};

// A file written in order.  In R2 it appears only once finished, and is a multipart upload: each part is sent
// by a pool of threads as soon as it is full, and is checked against its md5.  Any failure that outlasts
// retries is fatal.
class output_t : public noncopyable_t {
  struct impl_t;
  const unique_ptr<impl_t> impl;
public:
  output_t(const destination_t& to, const string& name, const int uploads);
  ~output_t();

  // Append, and return the offset where the data starts.  Thread safe.  Blocks if uploads fall behind.
  uint64_t append(RawArray<const uint8_t> data);

  uint64_t size() const;

  // Call once, after every append
  void finish();
};

}  // namespace pentago::blocks
