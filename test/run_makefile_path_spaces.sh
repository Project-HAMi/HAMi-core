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

# 1. Default invocation from inside a checkout path containing spaces.
args_run="$tmp/run_args"
(cd "$src" && PATH="$bin:$PATH" DOCKER_ARGS_FILE="$args_run" make build-in-docker)
grep -Fx -- "$src:/libvgpu" "$args_run" >/dev/null
grep -Fx -- "example.com/cuda:test" "$args_run" >/dev/null

# 2. External -f invocation with spaces in path.
args_build="$tmp/build_args"
PATH="$bin:$PATH" DOCKER_ARGS_FILE="$args_build" make -f "$src/Makefile" docker-build
grep -Fx -- "$src/dockerfiles/Dockerfile" "$args_build" >/dev/null
grep -Fx -- "$src" "$args_build" >/dev/null

# 3. Relative -f invocation with CDPATH set.
args_cdpath="$tmp/cdpath_args"
(cd "$tmp" && CDPATH=. PATH="$bin:$PATH" DOCKER_ARGS_FILE="$args_cdpath" make -f "source tree/Makefile" docker-build)
grep -Fx -- "$src/dockerfiles/Dockerfile" "$args_cdpath" >/dev/null
grep -Fx -- "$src" "$args_cdpath" >/dev/null

# 4. Preloaded MAKEFILES entry alongside spaced Makefile path.
preload="$tmp/preload.mk"
printf '# preloaded makefile\n' > "$preload"
args_preload="$tmp/preload_args"
PATH="$bin:$PATH" MAKEFILES="$preload" DOCKER_ARGS_FILE="$args_preload" make -f "$src/Makefile" docker-build
grep -Fx -- "$src/dockerfiles/Dockerfile" "$args_preload" >/dev/null
grep -Fx -- "$src" "$args_preload" >/dev/null

# 5. Directory with a leading space in its actual name.
lead="$tmp/ leading"
mkdir -p "$lead/dockerfiles"
cp "$1" "$lead/Makefile"
printf 'FROM example.com/cuda:lead\n' > "$lead/dockerfiles/Dockerfile"
args_lead="$tmp/lead_args"
(cd "$tmp" && PATH="$bin:$PATH" DOCKER_ARGS_FILE="$args_lead" make -f " leading/Makefile" docker-build)
grep -Fx -- "$lead/dockerfiles/Dockerfile" "$args_lead" >/dev/null
grep -Fx -- "$lead" "$args_lead" >/dev/null

# 6. Directory containing quotes and shell metacharacters must stay literal data.
meta="$tmp/source'dir\`touch marker\`"
mkdir -p "$meta/dockerfiles"
cp "$1" "$meta/Makefile"
printf 'FROM example.com/cuda:meta\n' > "$meta/dockerfiles/Dockerfile"
args_meta="$tmp/meta_args"
(cd "$tmp" && PATH="$bin:$PATH" DOCKER_ARGS_FILE="$args_meta" make -f "$meta/Makefile" docker-build)
test ! -e "$tmp/marker"
grep -Fx -- "$meta/dockerfiles/Dockerfile" "$args_meta" >/dev/null
grep -Fx -- "$meta" "$args_meta" >/dev/null
