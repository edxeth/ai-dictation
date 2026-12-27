#!/usr/bin/env bash
# Fetches and builds transcribe.cpp 0.6.0 as static libraries in native/lib,
# where package.blood links them from. Git ignores native/. Run it once per
# checkout, before the first "blood test" or "blood build" of this package.
#
# Needs: bash, curl, cmake, ninja, a C++ compiler and glslc (shaderc). The
# Vulkan headers are fetched, and the Vulkan loader is opened at run time
# (vulkan_loader.c), so neither has to be installed to build.
set -euo pipefail

# The version the Python app pins (transcribe-cpp==0.6.0), and the Khronos
# release that transcribe.cpp 0.6.0 builds its own wheels with.
TRANSCRIBE_TAG=v0.6.0
TRANSCRIBE_SHA256=ae169b69f2406878d61401c2779f7ba33e7de9328b6703362add4aabfcb28253
KHRONOS_TAG=vulkan-sdk-1.4.350.0
VULKAN_HEADERS_SHA256=70270d10bf2c1e074a06ee37a50b75d332993d1b80a1d9526eeed2da6d82ed22
SPIRV_HEADERS_SHA256=9905d9341f20388adb852c77dd982f2c4d539fd68e6c1f1bcebf034715f2d1d5

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/native
work=$root/build
mkdir -p "$work"

# fetch <directory> <repository> <tag> <sha256>
fetch() {
  local archive=$work/$1.tar.gz
  if ! echo "$4  $archive" | sha256sum --check --status 2>/dev/null; then
    curl -fsSL "https://github.com/$2/archive/refs/tags/$3.tar.gz" -o "$archive"
    echo "$4  $archive" | sha256sum --check --quiet
  fi
  rm -rf "${work:?}/$1"
  mkdir "$work/$1"
  tar -xzf "$archive" -C "$work/$1" --strip-components=1
}

fetch transcribe handy-computer/transcribe.cpp "$TRANSCRIBE_TAG" "$TRANSCRIBE_SHA256"
fetch vulkan-headers KhronosGroup/Vulkan-Headers "$KHRONOS_TAG" "$VULKAN_HEADERS_SHA256"
fetch spirv-headers KhronosGroup/SPIRV-Headers "$KHRONOS_TAG" "$SPIRV_HEADERS_SHA256"

cmake -S "$work/spirv-headers" -B "$work/spirv-headers/build" -G Ninja \
  -DSPIRV_HEADERS_ENABLE_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$work/prefix"
cmake --install "$work/spirv-headers/build"

# GGML_NATIVE=OFF leaves ggml's AVX2 tier on: the CPU floor of a Blood binary
# (x86-64-v3), and the build runs on other machines. Static libraries link no
# loader, so Vulkan_LIBRARY only has to be set for CMake to accept Vulkan.
cmake -S "$work/transcribe" -B "$work/transcribe/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_INSTALL_PREFIX="$root" -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_PREFIX_PATH="$work/prefix" \
  -DTRANSCRIBE_VULKAN=ON -DGGML_NATIVE=OFF \
  -DTRANSCRIBE_BUILD_TESTS=OFF -DTRANSCRIBE_BUILD_EXAMPLES=OFF \
  -DVulkan_INCLUDE_DIR="$work/vulkan-headers/include" \
  -DVulkan_LIBRARY=opened-at-run-time
cmake --build "$work/transcribe/build"
rm -rf "$root/lib" "$root/include"
cmake --install "$work/transcribe/build"

# The C++ runtime beside them, so the linker takes it statically as well.
for library in libstdc++.a libgcc_eh.a; do
  cp "$("${CXX:-c++}" -print-file-name="$library")" "$root/lib/"
done

rm -rf "$work"
echo "Built transcribe.cpp $TRANSCRIBE_TAG in $root"
