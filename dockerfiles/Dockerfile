FROM nvidia/cuda:13.5.0-cudnn-devel-ubi8@sha256:25ec0bcb3b5bfaf567a105e07268ef685ef81e0a02c79142f4fea3e32d11a7f3

WORKDIR /libvgpu
COPY . /libvgpu

RUN dnf install -y cmake git && \
    dnf clean all

RUN bash ./build.sh

# Install the Vulkan layer where its manifest points, next to the
# libvgpu.so it links.
RUN install -D -m 0755 /libvgpu/build/libvgpu.so /usr/local/vgpu/libvgpu.so && \
    install -D -m 0755 /libvgpu/build/libvgpu_vk.so /usr/local/vgpu/libvgpu_vk.so && \
    install -D -m 0644 /libvgpu/etc/vulkan/implicit_layer.d/hami.json \
        /etc/vulkan/implicit_layer.d/hami.json
