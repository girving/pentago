// Google Cloud Storage access via libcurl + service account JWT auth
//
// Provides gcs_download() for reading whole objects and gcs_upload() for writes.
// Authentication uses either a service account JSON key file with RS256 JWT signing, or the credentials of the
// Google Cloud machine we are running on.
#pragma once

#include "pentago/utility/array.h"
#include <cstdint>
namespace pentago {

// Initialize GCS auth from a service account JSON key file, or from this machine's own service account if
// credentials_path is "metadata".
// Must be called before any GCS operations. Not thread-safe.
void gcs_init(const string& credentials_path);

// Is this a gs:// URI?
bool is_gcs_path(const string& path);

// Parse "gs://bucket/object" into (bucket, object). Throws on invalid format.
std::pair<string, string> parse_gcs_uri(const string& path);

// Download a complete GCS object into memory.
// Path format: "gs://bucket/object"
Array<const uint8_t> gcs_download(const string& path);

// Upload a complete byte array as a GCS object. Retries on transient errors.
// Path format: "gs://bucket/object"
void gcs_upload(const string& path, RawArray<const uint8_t> data);

}  // namespace pentago
