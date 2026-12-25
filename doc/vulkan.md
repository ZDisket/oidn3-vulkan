# The Vulkan device

How to use the Vulkan backend from a renderer, and what to know about it. The API itself is described in [api.md](api.md).

## Devices of the application

`oidnNewVulkanDevice` takes the `VkDevice` of the application and a queue for internal operations. The library cannot see which
features are enabled on that device, so it uses the optional ones only if it is told to. The header `oidn_vulkan.h` finds out what
is supported, enables it at `vkCreateDevice` and sets the parameters; it contains an example.

| Feature | Device parameter | Effect |
|---|---|---|
| `bufferDeviceAddress` | | required |
| `VK_KHR_cooperative_matrix` with what it needs | `vulkanCooperativeMatrix` | about 4 times faster on NVIDIA |
| `shaderIntegerDotProduct` | `vulkanIntegerDotProduct` | about 2 times faster without cooperative matrices |
| `shaderFloat16` | `vulkanShaderFloat16`, and `vulkanFloat16Input` | about 9 % faster, output not bit-identical |
| `shaderStorageImageWriteWithoutFormat` | `vulkanStorageImageWriteWithoutFormat` | textures in formats such as BGRA |

With `vulkanMemoryModel` enabled, `vulkanMemoryModelDeviceScope` must be enabled too.

## Recording

- `oidnExecuteVulkanFilterAsync(filter, commandBuffer)` records into a command buffer of the application, which must insert the
  barriers before and after it, and bind its own pipeline and descriptor sets again afterwards.
- Submit such a command buffer once, in the order of recording. It must have finished before the OIDN objects are released or the
  filter is committed with another size.
- Textures are read in `SHADER_READ_ONLY_OPTIMAL` and written in `GENERAL`.
- `oidnNewSharedBufferFromVulkan` imports buffers. Half-float images in buffers are accessed in words of 4 bytes, so round the
  size of the buffer up to 4 bytes.

## Conventions which are easy to get wrong

| Input of the temporal filter | Convention |
|---|---|
| `jitterOffset` | the offset of the pixel centers from the samples, i.e. usually the negated jitter of the camera. A wrong sign costs about 5 dB |
| `motion.xy` | from the current to the previous position, in pixels of the input after multiplying by `motionScale` |
| `motion.z` | previous minus current linear depth. `motionScale` has no z |
| `depth` | linear and positive, infinity for the sky; or hardware depth with `hwDepth` |
| `resetHistory` | true for the first frame and after cuts |

What matters for the picture:

- The noise must be independent from pixel to pixel. Checkerboard patterns, or rays traced for every other pixel, leave sparkles
  and worm-shaped specks.
- Smooth mirrors need the motion, albedo and normal of what is mirrored.
- Depth of field belongs after the filter.

`RTViewportSpatialDenoise` requires color, albedo and normal; `cleanAux` is not supported.

## How the convolutions are computed

There are three implementations with identical output. The fastest one that is known to be fast on the GPU is selected:

1. Cooperative matrices. These are used only on GPUs which have the hardware for them: NVIDIA; AMD since RDNA3; Intel since Xe2 with
   Mesa. Only NVIDIA was measured, the rest of the rule comes from the source code of drivers and of llama.cpp.
2. Integer dot products.
3. FP32 arithmetic on integers, which works on any device with Vulkan 1.2 and `bufferDeviceAddress`.

**Direct access to the matrices.** On NVIDIA, faster kernels access the elements of the cooperative matrices directly.
Vulkan does not define which elements an invocation has, so the first commit of a filter runs a small kernel
(`coopmat_probe.comp`) which checks it. If the driver has another layout, the generic kernels are used. The results are
bit-identical. They need no other extension or feature. This was only run on the RTX 5090.

**FP16 input (optional).** With the device parameter `vulkanFloat16Input`, the first two layers use FP16 matrices, as
Intel's own backend does, which saves another 0.13 ms at 1080p and 0.45 ms at 4K (spatial 0.08 and 0.24). It is off by
default because the output is not bit-identical to that of the other paths. The PSNR between them is 64 to 67 dB for the
temporal filter and 53 to 62 dB for the spatial one. This is about the same as adding the FP32 numbers in the reverse
order (65 to 67 and 53 to 62 dB), because the network amplifies each different rounding. The difference to the
reference is the same as with FP32 within 0.3 dB in all 9 cases. On a device of the application, enable `shaderFloat16`
and also set `vulkanShaderFloat16`; otherwise the parameter has no effect.

**Smaller weights.** `weights/rtvtdu_col_dsalb_nrm_rgh_z_mvzb_lite_i8.tza` makes the temporal filter 3 to 4 % faster
with cooperative matrices and about 10 % with dot products, and works on all devices. It is
used only if the application loads the file and passes it before committing the filter:

```
oidnSetSharedFilterData(filter, "weights", ptr, byteSize); // the memory must stay valid while the filter uses it
```

It has half of the expansion channels in enc0, enc1 and dec1, and three quarters in dec0; the next layers were refitted by
least squares, without training. On generated scenes it was not fitted to, the quality against the clean image is 0.1 to
0.3 dB lower, and the output differs from that of the full weights by 47 to 49 dB PSNR, mostly at the edges of shadows.
**It was not tested with images of a real renderer.** `devices/vulkan/tests/make_lite_weights.py` made it, and can fit
it to frames of the application (`--frames`).

## Start

`oidnCommitFilter` compiles all kernels in parallel and waits for them: 0.8 s without a driver cache (1.4 s with
the generic kernels), 0.05 s with one. The first image then takes no longer than 6 ms, unless images change between buffers and textures after the commit.
Creating the device takes another 0.3 s, and submits nothing. `oidnCommitFilter` submits its uploads and the
probe to the internal queue. So a commit in the background needs a queue which the application does not use meanwhile.
`OIDN_VULKAN_PROFILE=1` prints the GPU time of each kernel. See [vulkan-performance.md](vulkan-performance.md) for what
made the kernels fast, and what did not.

## Development

| Path | Content |
|---|---|
| `devices/vulkan/` | the backend; `shaders/` has the GLSL sources |
| `devices/vulkan/vulkan_shaders.cpp` | generated by `compile_shaders.py`; **run it after every change of a shader** |
| `devices/vulkan/tests/compare_reference.py` | comparison with Intel's PyTorch model |
| `devices/vulkan/tests/external_test.cpp` | import of memory and timeline semaphores by fd |

```
./oidnTest --device vulkan
python devices/vulkan/tests/compare_reference.py --lib-dir <build>    # in the source folder; torch, numpy, zstandard
```

Always run the comparison with the reference too: it found two bugs which `oidnTest` does not detect.

`OIDN_VULKAN_CONV=coopmat|coopmat-generic|dot|int` selects the implementation of the convolutions; `coopmat-generic` skips the
kernels with direct access. `OIDN_VULKAN_FLOAT16_INPUT=0|1` overrides `vulkanFloat16Input`. All of these must pass.

`compile_shaders.py` decorates all float arithmetic with `NoContraction`, as otherwise the driver fuses multiplications and
additions differently in the variants of a shader, and buffers and textures give different output.

GPU-assisted validation: turn off `gpuav_shared_memory_data_race`. With it, the FP16 input gave wrong and changing output on SDK
1.4.370, without a message. All its other checks passed with unchanged output. The kernel has no race that we could find, so the
instrumentation of the layer is the likely cause, but this is not proven.

## Known limits

- Not tested on AMD, Intel, macOS or a real Windows, nor the import of Win32 handles. See the [README](../README.md#what-is-tested).
- Some texture formats need `shaderStorageImageExtendedFormats`.
- No progress monitor; only device storage; textures cannot be imported from an fd, only from a Win32 handle.
- Do not build SYCL and Vulkan texture support together.
