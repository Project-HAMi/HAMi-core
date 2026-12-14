#!/bin/sh
set -eu

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
src="$tmp/source tree"
mkdir -p "$src/build"
cp "$1" "$src/build.sh"
printf 'all:\n\t@echo OK > passed\n' > "$src/build/Makefile"

HOME="$tmp" J=2 CMAKE=true sh "$src/build.sh"
test -f "$src/build/passed"
