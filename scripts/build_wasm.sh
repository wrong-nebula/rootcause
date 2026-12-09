#!/usr/bin/env sh
# Build the zero-dependency WASM into pkg/ without leaking build-machine paths.
# Dependency panic messages embed absolute source paths (e.g. the cargo
# registry under the builder's home directory); remap them to neutral
# prefixes so the committed pkg/rootcause_wasm.wasm is machine-independent.
set -eu
cd "$(dirname "$0")/.."
cargo_home="${CARGO_HOME:-$HOME/.cargo}"
RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$HOME=/home --remap-path-prefix=$cargo_home=/cargo --remap-path-prefix=$PWD=/rootcause" \
  cargo build --target wasm32-unknown-unknown --release -p rootcause-wasm
cp target/wasm32-unknown-unknown/release/rootcause_wasm.wasm pkg/rootcause_wasm.wasm
if strings pkg/rootcause_wasm.wasm | grep -qF "$HOME"; then
  echo "error: pkg/rootcause_wasm.wasm still contains $HOME" >&2
  exit 1
fi
echo "pkg/rootcause_wasm.wasm: $(wc -c < pkg/rootcause_wasm.wasm | tr -d ' ') bytes, no home paths"
