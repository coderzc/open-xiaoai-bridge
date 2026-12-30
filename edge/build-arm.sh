#!/bin/sh
set -eu
cd "$(dirname "$0")"
target=armv7-unknown-linux-musleabihf
# Use Zig for ring's C and assembly sources and Rust's bundled musl linker.
export CRATE_CC_NO_DEFAULTS=1
export CFLAGS_armv7_unknown_linux_musleabihf="-Os -ffunction-sections -fdata-sections -DNDEBUG"
export CC_armv7_unknown_linux_musleabihf="zig cc -target arm-linux-musleabihf -mcpu=generic+v7a"
export AR_armv7_unknown_linux_musleabihf="zig ar"
export CARGO_TARGET_ARMV7_UNKNOWN_LINUX_MUSLEABIHF_LINKER=rust-lld
zig_lib=$(zig env | sed -n 's/.*"lib_dir": "\([^"]*\)".*/\1/p')
includes="$zig_lib/libc/include"
export BINDGEN_EXTRA_CLANG_ARGS_armv7_unknown_linux_musleabihf="-nostdinc -I$includes/arm-linux-musl -I$includes/generic-musl -I$zig_lib/include"
./prepare-kws.sh
cargo build --features neon,bundled-kws --locked --release --target "$target"
file "target/$target/release/xiaoai-bridge-edge"
