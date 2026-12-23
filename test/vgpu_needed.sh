#!/bin/sh
# libvgpu.so loads without libcuda.so.1 but still needs libnvidia-ml.so.1.
needed=$(readelf -d "$1" | grep NEEDED) || exit 1
echo "$needed"
echo "$needed" | grep -q 'libnvidia-ml\.so\.1' || { echo "FAIL libnvidia-ml.so.1 is not needed"; exit 1; }
if echo "$needed" | grep -q 'libcuda\.so'; then echo "FAIL libcuda is needed"; exit 1; fi
