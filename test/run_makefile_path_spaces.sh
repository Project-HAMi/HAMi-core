#!/bin/sh
set -eu

unset CUDA_IMAGE

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

src="$tmp/source tree"
bin="$tmp/bin"
mkdir -p "$src/dockerfiles" "$bin"
cp "$1" "$src/Makefile"
printf 'FROM example.com/cuda:test\n' > "$src/dockerfiles/Dockerfile"

cat > "$bin/docker" <<'EOF'
#!/bin/sh
printf '%s\n' "$@" > "$DOCKER_ARGS_FILE"
EOF
chmod +x "$bin/docker"

args_run="$tmp/run_args"
(cd "$src" && PATH="$bin:$PATH" DOCKER_ARGS_FILE="$args_run" make build-in-docker)
grep -Fx -- "$src:/libvgpu" "$args_run" >/dev/null
grep -Fx -- "example.com/cuda:test" "$args_run" >/dev/null

args_build="$tmp/build_args"
PATH="$bin:$PATH" DOCKER_ARGS_FILE="$args_build" make -f "$src/Makefile" docker-build
grep -Fx -- "$src/dockerfiles/Dockerfile" "$args_build" >/dev/null
grep -Fx -- "$src" "$args_build" >/dev/null
