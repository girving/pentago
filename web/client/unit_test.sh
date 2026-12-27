#!/bin/bash
# Run the client unit tests under node (see meson.build):
#   unit_test.sh <mid.wasm> <tests.wasm>

set -e
# unit.js expects cwd src/, with the wasm binaries in ../public and ../build, so assemble such a tree
tree=$(mktemp -d)
trap 'rm -rf "$tree"' EXIT
cp -R "$(dirname "$0")/." "$tree"
mkdir -p "$tree/build"
cp "$1" "$tree/public/"
cp "$2" "$tree/build/"
cd "$tree/src"
node unit.js
