.DEFAULT_GOAL := build

sq = '$(subst ','\'',$(1))'
current_dir := $(shell sh -c ' \
	ml=$$1; mf=$$2; mv=$$3; \
	old=$$(printf "%s\n" "$$mv" | awk -F. "{print (\$$1 < 4 || (\$$1 == 4 && \$$2 < 3)) ? 1 : 0}"); \
	if [ "$$old" = 1 ]; then ml=$$(printf "%s\n" "$$ml" | sed "s/^ //"); fi; \
	for f in $$mf; do \
		ml=$$(ML="$$ml" PFX="$$f " awk "BEGIN { s = ENVIRON[\"ML\"]; p = ENVIRON[\"PFX\"]; if (index(s, p) == 1) s = substr(s, length(p) + 1); print s }"); \
	done; \
	CDPATH= cd -- "$$(dirname -- "$$ml")" >/dev/null && pwd \
' _ $(call sq,$(MAKEFILE_LIST)) $(call sq,$(MAKEFILES)) $(call sq,$(MAKE_VERSION)))

# Derived from dockerfiles/Dockerfile (kept in sync with Project-HAMi/HAMi's NVIDIA_IMAGE).
CUDA_IMAGE ?= $(shell awk '/^FROM / {print $$2; exit}' $(call sq,$(current_dir)/dockerfiles/Dockerfile))
DOCKER_IMAGE ?= hami-core:dev

build:
	sh ./build.sh
.PHONY: build

build-in-docker:
	docker run -i --rm \
		-v $(call sq,$(current_dir):/libvgpu) \
		-w /libvgpu \
		$(call sq,$(CUDA_IMAGE)) \
		sh -c "dnf install -y cmake git && \
           git config --global --add safe.directory /libvgpu && \
           rm -rf /libvgpu/build && \
           bash ./build.sh && \
           echo /usr/local/cuda/lib64/stubs > /etc/ld.so.conf.d/zz-cuda-stubs.conf && \
           ldconfig && \
           ctest --test-dir /libvgpu/build --output-on-failure --no-tests=error"
.PHONY: build-in-docker

docker-build:
	docker build -f $(call sq,$(current_dir)/dockerfiles/Dockerfile) -t $(call sq,$(DOCKER_IMAGE)) $(call sq,$(current_dir))
.PHONY: docker-build

check-cuda-hook-consistency:
	python3 hack/check_cuda_hook_consistency.py
.PHONY: check-cuda-hook-consistency
