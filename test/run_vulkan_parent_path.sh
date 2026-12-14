#!/bin/sh
set -eu

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/vulkan"
cp -R "$1/CMakeLists.txt" "$1/src" "$1/test" "$tmp/vulkan/"

# Configuration fails if the parent directory filters out the ordinary test targets.
"$2" -S "$tmp/vulkan" -B "$tmp/build" -DVULKAN_HEADERS="$3"
