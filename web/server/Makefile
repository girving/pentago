# The server is plain Node.js except for xz.wasm, the WebAssembly xz decoder that meson builds
# from liblzma (see meson.build).  Tests and ./deploy both need it.

BUILD = ../../build/release

all: test

.PHONY: all test test-all FORCE

# Always ask meson, which knows the real dependencies and is quick when nothing has changed
xz.wasm: FORCE
	[ -e $(BUILD)/build.ninja ] || meson setup $(BUILD) ../..
	meson compile -C $(BUILD) xz_wasm
	cp -f $(BUILD)/web/server/xz.wasm $@

# Offline tests
test: xz.wasm
	node unit.js

# All tests, including lookups against the Google Cloud Storage database
test-all: xz.wasm
	node unit.js all

FORCE:
