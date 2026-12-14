FROM nvidia/cuda:13.5.1-cudnn-devel-ubi8@sha256:c5697e79fcd32d0fd31fe52d22cc14a7beba972d34925afaacb45f4cb4dfecba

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
