# Performance of the Vulkan kernels

## Full-resolution temporal models

Median GPU milliseconds per denoised frame on Linux with an RTX 5090 and 2× upscaling.
The Pruned columns show OIDN3 Pruned with fast arithmetic enabled.
All runs used the requested output grid for inference and history, with autoexposure and jitter.
These timings exclude rendering, CPU submission, pipeline creation and presentation.

| Output | Original Full, FP16 | Full fast | Y05 fast | Pruned fast, before tuning | Pruned fast, tuned | Pruned p95 |
|---|---:|---:|---:|---:|---:|---:|
| 1920×1080 | 1.250 | 1.112 | 0.905 | 0.725 | 0.661 | 0.666 |
| 2560×1440 | 2.144 | 1.901 | 1.499 | 1.181 | 1.082 | 1.087 |
| 3840×2160 | 4.923 | 4.341 | 3.376 | 2.466 | 2.296 | 2.316 |

The RTX 5090 panels in the [README](../README.md#performance) show fast Full, Y05 and tuned OIDN3 Pruned.
Each 2× measurement includes six interleaved runs of 200 timed frames after 25 warmup frames.
The 1× and 3× measurements at 1080p use four runs each. The median is the median of the run
medians. The p95 uses all timed frames for that configuration.

The first column uses [2b6e846](https://github.com/ZDisket/oidn3-vulkan/commit/2b6e846) with FP16 input embedding.
Full fast, Y05 and untuned OIDN3 Pruned used the same later runtime. The tuned build embedded the same
OIDN3 Pruned weights and specialized the encoder and fused decoder. At 1080p, OIDN3 Pruned also took 0.735 ms at 1×
and 0.653 ms at 3×.
See [model selection](vulkan.md#full-resolution-game-models) and [weight identifiers](../weights/README.md).

### RTX 3060 estimates

The RTX 3060 panels show estimated OIDN3 Pruned times at 2× upscaling. We used a 15% increase in
throughput within the reported 14–17% speedup range for compact tiles. Dividing the reported frame
times by 1.15 gives **3.69 ms at 1080p** and **14.69 ms at 4K**, rounded to two decimals.
The available results do not include measured post-tuning times or percentiles.

To regenerate the charts from the [RTX 5090 measurements](benchmarks/rtx-5090.csv) and
[RTX 3060 estimates](benchmarks/rtx-3060.csv), install Matplotlib and run
`python3 doc/benchmarks/plot.py` from the repository root.

### Image quality

We replayed 244 frames from seven Tambora sequences with FP16 inputs, FP32 depth and the
recorded motion and jitter. The baseline was Full with standard arithmetic. We measured
absolute RGB differences relative to the RGB magnitude of Full, and compared each model's
RMSE against the same clean target after tone mapping with `(x / (1 + x))^(1 / 2.2)` for
nonnegative x. All percentages below are computed per frame before aggregation.

In fast mode, OIDN3 Pruned averaged 4.63% RGB difference. Its mean change in clean-target RMSE was −1.03%,
with a 95th percentile of +5.20%. In the courtyard sequence, the first frame differed by
11.30% in RGB and frame 2 had a 23.36% increase in RMSE. Twelve frames exceeded 8% RGB
difference and seven exceeded an 8% increase in RMSE, with five in both groups.
Y05 passed both limits on all 244 frames. The clips may overlap the training data.
Check disocclusions, camera stops and history resets on independent sequences before deployment.

### Compact tiles

The RTX 3060 tuning run reported a 14–17% speedup with OIDN3 Pruned. The automatic selector uses
a device and SM count heuristic. Other devices in this range still need testing.

On the RTX 5090 we compared the previous tuned OIDN3 Pruned runtime with automatic tile selection and
forced four-row tiles. Each case ran for four interleaved rounds of 200 frames after 25 warmup
frames, using fast mode at 2×. The compact path reproduced the previous OIDN3 Pruned outputs exactly on
all 244 captured frames and 48 synthetic frames. Forcing compact tiles increased GPU time on
this card, so automatic selection keeps the larger tiles.

| Output | Previous OIDN3 Pruned (ms) | Automatic (ms) | Forced compact (ms) |
|---|---:|---:|---:|
| 1920×1080 | 0.6552 | 0.6559 | 0.7125 |
| 2560×1440 | 1.0763 | 1.0778 | 1.1538 |
| 3840×2160 | 2.2412 | 2.2427 | 2.4308 |

## Earlier kernel measurements

These historical measurements compare the first complete backend with subsequent kernel revisions
using the original model. Times are GPU milliseconds per image on an RTX 5090, driver 580.178.04.

| | 1080p 2x | 4K 2x |
|---|---|---|
| Cooperative matrices | 5.1 -> 1.37 | 18.9 -> 4.95 |
| Cooperative matrices, generic kernels | 5.1 -> 2.0 | 18.9 -> 6.8 |
| Integer dot products | 11.0 -> 5.2 | 41.8 -> 18.9 |
| FP32, before: 32-bit integers | 19.9 -> 10.0 | 68.5 -> 38.2 |

## Opt-in temporal scaling for games

GPU ms per output frame on the Linux RTX 5090. Six alternating rounds of `oidnBenchmark`, after
warmup, with 120, 90 and 55 images per run at the three sizes. The baseline is the previous fast
build with the shaders of dbbf24b. All runs use fast mode, 2× upscaling per axis, full exposure
measurement and the same weights. The results include the extra output dispatch.

| Output | Previous fast | 75% | 60% | 55% | 50% | Time saved at 60% |
|---|---:|---:|---:|---:|---:|---:|
| 1920x1080 | 1.138 | 0.758 | 0.567 | 0.512 | 0.415 | 50.1% |
| 2560x1440 | 1.876 | 1.187 | 0.856 | 0.759 | 0.663 | 54.4% |
| 3840x2160 | 4.204 | 2.436 | 1.687 | 1.500 | 1.270 | 59.9% |

At 4K the filter reported 781 MB at full scale, 448 MB at 75%, 294 MB at 60%, 253 MB at 55%
and 209 MB at 50%. The renderer's own input and output resources are separate.

We measured tone-mapped PSNR for each frame against the clean synthetic scene in
`devices/vulkan/tests/compare_reference.py`. The table gives the mean drop in dB relative to
fast mode at 100%, with one sample per pixel and jittered camera motion.
All columns use the same inputs and requested output per row.

| Input and output | Frames | 75% | 60% | 55% | 50% |
|---|---:|---:|---:|---:|---:|
| 960×540 → 1920×1080 | 10 | 0.09 | 0.55 | 0.71 | 0.77 |
| 320×180 → 640×360 | 32 | 0.16 | 0.75 | 0.94 | 1.06 |
| 161×91 → 322×182 | 32 | 0.31 | 0.75 | 0.97 | 1.16 |
| 213×121 → 639×363 | 12 | 0.06 | 0.46 | 0.64 | 0.71 |
| 427×240 → 640×360 | 8 | 0.18 | 0.50 | 0.50 | 0.50 |

At 60% the largest single-frame loss on these sequences was 1.16 dB. On a stationary 320×180
input with fresh noise and jitter, clean PSNR after 300 frames was 33.77 dB at full scale,
33.56 at 75%, 32.78 at 60% and 32.45 at 55%. The 1× output matched full scale exactly.
These synthetic results do not establish quality or frame times in a game.

The strict linear HDR comparison against the full-resolution PyTorch model fails at 60%.
On the 161×91 moving input, mean absolute errors were 0.00360 at 1×, 0.05417 at 2× and
0.05175 at 3×. All 56 frames exceeded the 0.003 limit. The 1× result matches the existing
fast mode. The 2× and 3× results include a change in spatial detail. This test measures
agreement with the original output, while the PSNR table measures error against the clean scene.

The reconstruction uses a 4×4 footprint with a bounded cubic correction. Increasing the
second-difference coefficient from 0.5 to 2.0 improved clean PSNR at 75% by 0.51 dB on the
320×180 moving sequence. A coefficient of 2.5 scored slightly higher on the same scene.
We chose 2.0 to limit sharpening on untested content. The filter reads existing FP16
color history and never stores enlarged pixels in the recurrent state.

## Temporal reconstruction and direct matrices

On the RTX 5090 with Linux driver 580.178.04, six alternating rounds of `oidnBenchmark` gave these
median GPU times in ms per image. Both builds used FP16 input, full autoexposure and the same weights.
The baseline is 2b6e846. The dimensions are those of the output.

| Filter | Before | After | Time saved |
|---|---:|---:|---:|
| Temporal 1280x720 2x | 0.651 | 0.628 | 3.5% |
| Temporal 1920x1080 2x | 1.252 | 1.195 | 4.6% |
| Temporal 2560x1440 2x | 2.077 | 1.973 | 5.0% |
| Temporal 3840x2160 2x | 4.565 | 4.241 | 7.1% |
| Temporal 1920x1080 1x | 1.315 | 1.244 | 5.4% |
| Spatial 1920x1080 | 1.203 | 1.189 | 1.2% |

A separate six-round comparison with FP32 input gave 1.376 to 1.302 ms at 1080p 2x and 5.130 to
4.735 ms at 4K 2x. Eleven cases per path were bit-identical to the corresponding baseline with
direct matrices (FP32 and FP16 input), generic matrices and integer dot products. The cases included
odd sizes, temporal factors of 1, 1.5, 2 and 3, and sequences of up to 12 frames.

- Combining the last decoder block with the fine levels of the temporal pyramid saves the round trip
  of the second group of features. The coarser levels run separately. The graph keeps decoder inputs
  live while the fused operation writes its results. Initially this raised 4K memory use from 915 to
  982 MB. Dropping the unused group B allocation reduced it to 848 MB with no measurable slowdown
  over five more alternating rounds. Cold runs of two iterations took about 1.0 s in both original builds.
- Padding pixels in shared memory by 16 bytes spreads accesses across banks. The ten-row kernel
  only pads the first array. It uses 48,640 bytes of a 49,152 byte budget. The host checks the
  padded size for each candidate, including the temporary storage of the fused kernel.
- Other savings came from specializing common image formats and transfer functions, checking the
  rounding of hardware half conversion once on the device, skipping padded input channels and unused
  loads, and caching the fine temporal output filter's source in shared memory.

### Experiments that did not help

These results are for the 5090. The tile sizes still need measurements on other GPUs.

- Eight-row decoder tiles took 12 to 13% longer. Starting ten-row tiles with the corrections cost
  10 to 13%, or 14 to 17% with a two-row pipeline. Six-row encoder tiles cost 4 to 5%.
  Splitting the expansion differently cost 10 to 26% and splitting rows between subgroups cost 1 to 18%.
  Reducing the threshold from 480 tiles to 340 cost 1.2% at 1080p and 0.4% at 4K.
- For input embedding, larger tiles, caching the source, fusing the two convolutions, warping by rows,
  padding either shared array and wider stores gave no consistent gain. Changing which arrays were
  padded in the six- and ten-row convolutions also failed to improve both resolutions.
- FP16 arithmetic in the output filter and rolling the cold loops of the fused pyramid broke even.
  Overlapping exposure with disocclusion and omitting some barriers together saved only 0.004 and
  0.009 ms at 1080p and 4K. The extra state was unnecessary.
- With approximate arithmetic, SNORM history was slower and incorrect. Five-tap warping lowered
  agreement to about 55 to 60 dB. RGB9E5 made the image 0.3% brighter without saving time.
  Saturated addition with `packUnorm4x8` lost half the gain of faster requantization. Sampling
  alternate rows for exposure failed the exposure tests and gave no measurable benefit.

## Optional fast mode

`vulkanFastMode` is off by default. See [vulkan.md](vulkan.md) for its precision changes and
device requirements. The following timings and 300-frame comparison describe the first fast
build, before the decoder packing and corner changes below. These are median GPU ms from
a separate interleaved run on the same RTX 5090.
The first two rows used six rounds and the others used four. Both baseline and exact columns used
FP16 input. Fast mode enabled FP16 input itself. All three used the same unmodified weights and
full autoexposure.

| Filter | 2b6e846 | Exact FP16 | Fast | Saved vs 2b6e846 |
|---|---:|---:|---:|---:|
| Temporal 1920x1080 2x | 1.253 | 1.198 | 1.147 | 8.5% |
| Temporal 3840x2160 2x | 4.718 | 4.435 | 4.186 | 11.3% |
| Temporal 1280x720 2x | 0.653 | 0.627 | 0.601 | 8.0% |
| Temporal 2560x1440 2x | 2.085 | 1.975 | 1.894 | 9.2% |
| Temporal 1920x1080 1x | 1.319 | 1.241 | 1.199 | 9.1% |
| Spatial 1920x1080 | 1.203 | 1.191 | 1.140 | 5.2% |

The 4K timings varied across sessions, so compare within a row. With fast mode off in this build,
the exact decoder and input paths still passed the bitwise comparisons. The two hidden tensors
use 4 bytes per pixel each in fast mode, down from 8. Memory reported by the benchmark fell from
213 to 197 MB at 1080p and from 848 to 781 MB at 4K.

For the 2x temporal test on rendered 320x180 inputs, six checkpoints through 300 frames with
a stationary camera agreed with the old FP16 output at 67.3 to 70.3 dB. Three checkpoints
through 40 frames in motion gave 64.3 to 65.1 dB. The score against the clean image stayed
within 0.02 dB of the old score at all nine checkpoints. On a 0 to 255 scale after tone mapping,
the mean absolute change from frame 299 to 300 was 0.1824 before and 0.1823 after.

### Quality with the corner correction

A separate moving HDR sequence used the ray tracer from `compare_reference.py` at 161x91,
one sample per pixel and Halton jitter. The PyTorch reference used the embedded weights. All
56 exact FP16 frames matched the original FP16 output pixel for pixel. The table gives
the mean absolute errors in linear RGB against PyTorch. The last column counts frames
over the 0.003 limit in `scripts/validate_temporal.sh`. Both original paths and exact
FP16 exceeded it on 29 frames. Fast mode exceeded it on 31.

| Scale | Frames | Original FP32 | Original and exact FP16 | Fast | Over limit, exact / fast |
|---|---:|---:|---:|---:|---:|
| 1x | 12 | 0.00341 | 0.00343 | 0.00360 | 12 / 12 |
| 2x | 32 | 0.00286 | 0.00287 | 0.00299 | 7 / 10 |
| 3x | 12 | 0.00334 | 0.00338 | 0.00344 | 10 / 9 |

At 2x the mean absolute difference between fast and exact after tone mapping was 0.086 on
a scale of 0 to 255. The largest individual difference was 4.64. On a separate stationary
320x180 sequence with fresh noise and jitter, the 2x linear errors averaged 0.00201 and
0.00206. Both versions exceeded the limit on two of the 32 frames. For these two sequences
at all three scales, the change in tone-mapped PSNR against the clean render was less than
0.04 dB on each of the 112 frames.

- Simply renormalizing the 12 remaining taps gave a mean error of 0.00361 at 2x on the
  moving sequence. Increasing accumulation precision alone gave 0.00372. Restoring the
  corners reduced it to 0.00299. Estimating each corner from three neighbors reached
  the same error to five decimal places, with 12 reads per history. In four alternating
  rounds this took 1.136 and 4.045 ms, against 1.144 and 4.072 ms with all 16 reads.
- Requantization with the conversion offset folded into the bias saved about 1.7% on its own.
  Converting each integer sum explicitly in the shader lost most of that saving.
- Removing the low parts of the second input convolution and unrolling the 12-tap border path
  together reduced the input shader from 37,888 to 34,688 bytes before the corner correction.
  The correction prototype added 384 bytes and kept the same 122 registers. A rolled border loop with
  dynamically indexed FP16 weights needed 128 bytes of extra local storage per invocation.
- Keeping the eight-row tiles only in the encoder still cost 0.4 to 1.2% at 1080p and 0.8 to 1.9%
  at 4K. The comparison covered both single- and two-row prefetch. Halving the precision of the
  fused color cache for aligned half inputs gave no consistent gain.
- Removing the 32 or 64 expansion channels ranked least important by weight norms gave only 39
  to 43 dB agreement with the original on the eighth frame of a moving scene. The standard
  network retained all its channels.

### Decoder feature packing

A further exact optimization reuses the padded pixel stride of the output tile when storing
the final raw features. Packing E3M4 values uses only the low seven magnitude bits, so the
shader can omit a subtraction. The driver reported 72,192 bytes for the fused FP16 shader
instead of 72,960, with the same 126 registers and 39,936 bytes of shared memory. The fast
shader shrank from 69,120 to 68,352 bytes. All eleven cases in each mode kept identical output.

In four alternating rounds the change reduced 1080p and 4K 2x times from 1.198 and 4.259 ms
to 1.190 and 4.243 ms with exact FP16 input, and from 1.146 and 4.085 ms to 1.140 and 4.058 ms
in fast mode. Allocated memory stayed the same.

- Separating the final iteration of the 3x3 convolutions saved up to 0.9% on its own in exact
  mode. Combining it with the packing change increased the register count from 126 to 130 and
  slowed the image by about 8%. In fast mode the separate iteration alone cost 10 to 14%.
- Reordering tiles to reuse adjacent pixels, changing the pooling reduction and skipping
  compilation of the unused standalone decoder pipeline gave no consistent gain.
- A four-pixel border around both histories saved bounds checks and cost 1.2 MB at 4K.
  Results matched in exact mode, changed slightly in fast mode and showed no consistent speedup.
- Storing the original motion alongside the dilated motion, or computing the speed once
  at input resolution, left total arena size unchanged. Neither variant consistently
  improved both modes. Processing eight pixels at a time in the exposure kernel reduced
  its binary size by 32% but did not improve frame time.

### Timings after feature packing

Six alternating rounds on the 5090 with FP16 input took 1.251 and 1.193 ms at 1080p
and 4.721 and 4.419 ms at 4K, both at 2x. Fast mode before the corner correction took 1.140
and 4.218 ms in those rounds. In the separate four-round comparison above, redistributing the
corner weights cost 0.002 ms at 1080p and 0.003 ms at 4K. The combined build with the correction
took 0.596 ms at 720p and 1.880 ms at 1440p, versus 0.652 and 2.083 ms for the original FP16 build.

## What helped

- **Loading the matrices costs more than multiplying them.** So every matrix of activations is now
  used for the output rows of all 3 vertical taps and for 32 output channels, and the tiles are taller (up to 16x8, if
  they fit into shared memory), which reuses the weights.
- **Requantizing** was the next largest cost (0.3 of 2.6 ms). The scales and biases are now loaded once per block of
  output channels instead of for every pixel, and two matrices of accumulators share a subgroup barrier: 2.60 -> 2.43
  ms of GPU time.
- **Each matrix is contiguous in memory** (`localIndex` in `conv_block_coopmat.comp`). The rows of a matrix of activations
  were 96 to 256 bytes apart in shared memory, now 32, probably so that they no longer wait for the same memory bank. The
  weights are stored as 32x16 matrices too. An invocation now requantizes 4 of 32 channels instead of 4 of each 16, thus
  a subgroup writes whole pixels. Together 2.43 -> 1.92 ms of GPU time. The results are bit-identical.
- **Direct access to the matrix elements** (`conv_block_coopmat_direct.comp`), 1.92 -> 1.51 ms of GPU time at 1080p and
  6.7 -> 5.3 at 4K, bit-identical. `coopmat_direct.glsl` describes the layout. In detail:
  - The accumulators are requantized in the registers, not through shared memory. For this the host permutes the
    output channels so that an invocation has whole words: 1.86 -> 1.77.
  - An invocation loads its 16 weights as one `uvec4`, which the host has put in this order: -> 1.73.
  - Shared memory holds pairs of words which one invocation writes at once: -> 1.67.
  - Fewer registers, because a core then runs more subgroups at a time. The thresholds are about 126, 168 and 255
    registers for 16, 12 and 8 subgroups. The 3x3 loop is not unrolled, the constants are loaded after the products,
    and `packFeat` needs a third fewer: -> 1.59.
  - The first steps have tiles of 10 rows, computed by twice as many subgroups: -> 1.51.
  - These subgroups first had half of the rows each. Now each has all rows and half of the output channels, i.e. one
    matrix of weights instead of two at a time. So the weights are loaded half as often with as many registers. This
    also made tiles of 6 rows the fastest for the decoder, instead of 5: 1.46 -> 1.42 at 1080p, 5.23 -> 5.12 at 4K, 2.46 ->
    2.35 at 1440p and 0.81 -> 0.73 at 720p.
  - **Code size.** A block with all 4 convolutions in tiles of 6 rows had about 67 KB of code and took 0.47 ms instead of
    0.38 (spatial filter at 4K). Rolling the loop of any one of its 1x1 convolutions avoids that, so it probably did not
    fit into the instruction cache. Other loops are faster unrolled in the high tiles, so only the projection is not.
  - The workgroups start at different input channels, so they do not all read the same weights at once: 1.92 -> 1.86.
  - The weights are loaded one step before their use, also across the blocks of output channels, and the first ones
    before the barrier: 1.51 -> 1.47 together with the next point. Two steps ahead is 15 % slower. Loading all rows of the activations one step earlier too saves another 0.3 % (10 alternating pairs).
  - The small steps in the middle of the network have fewer tiles than the GPU has cores, so the time of one tile
    counts. They have a subgroup or two for each block of output channels, and small code: unrolling makes them up to
    two thirds slower, probably because each step has to fetch its code first.
  - Cheaper requantization, 1.42 -> 1.40: the scales and biases are divided by 256, which is exact, so that a clamp to
    0 .. 1, which is free, replaces a comparison. And the accumulators begin with the corrections, except in the
    tiles of 10 rows, where this is 50 % slower.
  - The sums are converted to floating point by adding the bits of 1.5 * 2^23, which is 0.3 % faster (0.0 to 0.34,
    by mode). This is exact within +-2^22. Sums beyond keep their order, so it is exact too if the output is saturated
    there. `VulkanConvBlock::appendConv` checks this for every output channel when it gets the weights, and else the
    block uses the normal conversion. All shipped weights pass. Of the 8576 channels of the spatial and
    the full temporal filter, 385 do so only because of the saturation. Tested with altered weights which fail: the
    blocks then use the normal conversion, and the results are identical to those without matrices.
- **Larger workgroups for the input embedding**, 32x8 pixels instead of 8x8: 0.34 -> 0.32 ms at 1080p, 1.23 -> 1.14 at
  4K, spatial 0.26 -> 0.21. Its code has 118 KB, which probably does not fit into the instruction cache, and this way
  more invocations run it together. With FP16 matrices 16x8 is the best, which gains 2 %.
- Automatic exposure: workgroups of 8 bins instead of 64, so that all cores have work: 0.017 -> 0.008 ms.
- **FP16 matrices for the input embedding** (optional): 0.34 -> 0.19 ms. The attempt in the table below failed because
  of the copies between shared memory and matrices, which the direct access avoids.
- The loop must be **explicit code with literal sizes**. NVIDIA's driver makes the same loop 4 times slower if the
  matrix sizes are specialization constants, and slower too with arrays of matrices. Therefore `compile_shaders.py`
  generates it (`generate_conv`), for each size of the matrices and of the tile.
- Without cooperative matrices: an invocation computes a window of 2x4 pixels, whose source with the halo is in
  registers. FP32 `fma` is exact for these values and twice as fast as 32-bit integer multiplication.
- Input embedding (1.75 -> 0.34 ms): the weights in a **uniform buffer** instead of a storage buffer, and `vec4`
  chains of `fma`.
- Small passes: vector loads and stores instead of words, no atomics where a word belongs to one pixel, one
  division per pixel instead of one per tap.
- Starting to compile the small kernels at the commit too, not at the first image, which took 1.1 s without a driver
  cache: now 6 ms, and the commit takes as long as before.
- Compiling the pipelines in parallel: first start 6.1 -> 3.4 s, and 18.3 -> 2.6 s without cooperative matrices.

## What did not

| Attempt | Result |
|---|---|
| `VK_NV_cooperative_matrix2`: flexible sizes, tensor addressing, in-matrix requantization | 3.2 ms at best, against 2.9 |
| Weights of the convolutions in uniform buffers, dot products | 22.5 ms, against 5.4 |
| Loading the activations directly from the buffer instead of from shared memory | no gain |
| 64 output channels per matrix of activations (32 accumulators) | compiles for more than 20 s |
| Two products in one 32-bit integer multiplication | 12.6 ms, against 10.3 with FP32 |
| Generic kernels: tiles with 10 rows | no gain, longer compilation |
| 8 subgroups with half of the rows each, which need fewer registers | 33 % slower |
| Generic kernels: loading the weights one or two steps before they are used | 0 to 0.8 % faster |
| Weights in the order in which they are loaded | no gain |
| Input embedding with FP16 cooperative matrices, without direct access | 0.33 ms at best, against 0.34: copying to and from the matrices costs as much as they save |
| Requantizing in the matrix registers | not allowed: it needs 16x16 Int8 matrices, which the driver does not list |
| Expansion in two halves of the tile, for less shared memory and so taller tiles | 0.5 % faster with 48 KB, nothing with 32 KB |
| Loops over the channels instead of unrolled matrix code | first start 0.6 to 1 s shorter, but each image 2 to 5 % slower |
| Direct access: loading the activations by element too, and the transposed product | 28 % slower |
| Direct access: only registers between the last convolutions, no shared memory | 10 % slower, the weights are reused less |
| Direct access: the rows of a tile in parts for the decoder (2x2, 2x3, 2x4 rows) | 25 to 30 % slower, fewer tiles fit on a core |
| Direct access: other heights with halves of the output channels (4, 5, 7, 8, 12 and 14 rows), each with rolled and unrolled loops, and half or twice as many subgroups | up to 49 % slower. 7 rows for the blocks of the decoder with up to 96 channels: 1080p 0.4 % faster, 4K 0.1 to 0.2 %, 720p the same, 1440p 0.3 % slower. This depends on how the tiles fit on the 170 cores |
| Direct access: reading each pixel of the upsampled source once for 2x2 pixels, not 4 times | 1 % slower |
| Input embedding: skipping the 2 or 3 channels which are always zero, or a cheaper conversion to bytes | exact, but 5 to 60 % slower: the driver then keeps values in memory instead of registers |
| Input embedding: inputs through shared memory; a loop in the second convolution; tiles of 24, 40 or 48 pixels | up to 160 % slower |
| Input embedding: other order of the loops, a barrier before the convolutions | within 0.4 % of the image |
| Input embedding: warping the history by rows, 99 instead of 142 registers | the warp alone is up to 17 % faster, the whole kernel 15 to 28 % slower |
| Input embedding: the same with fewer zero channels, a cheaper conversion or one path for the edges | 8 % to many times slower, values are kept in memory |
| Input embedding: loops with 2 or 4 passes for smaller code | the driver unrolls them again |
| Input embedding: warping in a kernel of its own (estimated from the parts) | 0.27 + 0.07 ms, against 0.32 |
| Input embedding: a cache of the history in shared memory for each workgroup, with direct reads if the motion varies too much | bit-identical, 11 to 13 % slower. Even if filling the cache were free, it would save only 1 % of the image |
| Input embedding: both history images interleaved, 16 loads instead of 32 (only the speed was tried) | no gain at 1080p, 1 % slower at 4K |
| Output filter: other workgroups (16x8, 8x16, 16x16, 32x8, 64 or fewer) | 0.2 % faster at best |
| Skipping matrices of weights which are zero | there are none among the 3300 to 3500 of each network |
| Winograd convolution, F(2x2, 3x3) (only calculated) | the transformed weights reach 1152 and do not fit into Int8. FP16 matrices have half the rate, which leaves 11 % of the products of the 3x3 convolutions, less than the transforms cost. Sums can also exceed 2^24, so FP32 would not be exact |
| Direct access: other tile heights, loops for 1x1, 4x4 and 2x8 tiles for 1x1, barriers against early loads | 0 to 10 % slower |
| Input embedding in FP32: weights as literals | 2.6 times slower |
| Input embedding in FP32: 2 pixels per invocation, so that each weight is used twice | 1.9 times slower, 231 registers |
| Input embedding in FP32: loops, for smaller code | 0 to 23 % slower |
| Optional FP16 input embedding: loading weights earlier | no gain |
| Optional FP16 input embedding: also the rests of the rounded inputs in the temporal filter | 29 % slower, not more accurate than FP32 in another order; the spatial filter does it |
| Direct access: shared memory in vectors of 4 words instead of 2 | 2 to 16 % slower |
| Direct access: scales and biases loaded before the products | 13 % slower, more registers |
| Direct access: loading 2, 4 or 8 vectors of the source at a time | 0 to 2 % slower |
| No barriers at all between the kernels (wrong output, only to measure what overlapping kernels could gain) | no gain at 1080p and 4K |
| Automatic exposure: both reductions in one workgroup | 0.002 ms faster at 2x, 0.008 slower at 1x |
| Output filter: window in shared memory, other stores | no gain |
| Pyramid: workgroups of 64 or 256, color without a cache or in one of `vec4`, stores of 4 words | 0 to 19 % slower |
| Direct access: loading only 1, 2 or 4 rows of the activations one step before their use | no measurable gain |
| Input embedding: not storing the warped history, which the pyramid would warp again | saves 0.007 ms at most, 0.03 at 4K, before the cost of warping twice |
| Dot products: accumulating instruction (`OpSDotAccSat`) | 8.3 ms, against 5.1 |
| Dot products: other unrolling, order of loads, distribution of the windows | 0 to 10 % slower |

## What limits the speed now

GPU time at 1080p 2x, from removing or doubling parts of the kernels:

- Integer dot products, 5.1 ms: the dot products themselves take about 3.4 ms, so there is little left to gain
  without a smaller network.
- Cooperative matrices, 1.37 ms, of which the convolutions take 0.89.
  - NVIDIA states 838 TOPS for Int8 at 2407 MHz, i.e. 1024 products per core and clock. This is what the products
    reach: computing them once more costs 0.164 ms in the first step and 0.226 in the last, and at the 2775 MHz
    measured the stated rate gives 0.161 and 0.230. All products need 0.50 ms.
  - The kernels take 0.75 ms if a matrix is loaded only once per block, i.e. with almost free loads (measured with the
    tiles in rows, 0.95 ms). So all loads together cost about 0.15 ms, 11 % of the image, and this is the most that
    better loading could save.
  - Loading every matrix of activations twice costs nothing measurable, and every matrix of weights twice 0.10 ms
    (with the tiles in rows). Half of the latter was then saved by the tiles in halves of the output channels.
  - The loads are hardly waited for any more: loading the activations earlier too gained 0.3 %. What is left is their
    number. A matrix would have to be used more often, but taller tiles and more output channels at a time are slower,
    as they need more registers or shared memory.
  - The parts without matrices, each measured by removing it (before the cheaper requantization): the requantization
    takes 0.10 ms, reading the source 0.05, and writing the output nothing measurable.
- Input embedding, 0.32 ms, or 0.19 with FP16 matrices. Measured at 1080p with kernels which do only a part of it:

  | Kernel | ms |
  |---|---|
  | Its 3840 FP32 products per pixel at the nominal rate (calculated) | 0.133 |
  | As many products in the best loop found, all values in registers | 0.148 |
  | The same with the weights from the uniform buffer | 0.178 to 0.184 |
  | The same without a loop, i.e. with long code, in workgroups of 8x8 / 32x8 | 0.234 / 0.182 |
  | Only the two convolutions of the network, 32x8 | 0.209 |
  | Everything except the convolutions, 32x8 | 0.141, half of it for warping the history |
  | The whole kernel, 32x8 | 0.317 |

  So the whole takes less than its two parts alone (0.35 ms), and no time is lost beyond them. The code and the weights
  together have about 133 KB, and the kernel is slower with fewer registers, as more subgroups then run at a time. This
  fits to a full instruction cache, but the size of that is not measured.
- Pyramid, 0.05 ms, at 4K 0.25: it moves about 46 bytes per pixel, which takes about 0.21 ms at 4K at the bandwidth of
  the memory. Its arithmetic takes 0.09 ms.
- Output filter, 0.05 ms for the finest level, at 4K 0.23: it moves about 42 bytes per pixel, which takes about 0.19 ms
  at 4K at the bandwidth of the memory.
- At 4K the card runs at its power limit (550 W) in a benchmark without pauses.

Beware of measuring by removing parts: with constant inputs the compiler drops products of unrolled loops, which once
led to the wrong conclusion that the products take only 0.30 ms. And check that each variant was really built. And the difference of two times is not the time of the
part, because workgroups overlap. Repeating a part is safer. And compare the output of each variant
before its speed: a macro parameter named `w` also replaced the component in `v.w`, which compiled, was 1 to 2 %
faster, and wrong.

A step can be slow for a reason which has nothing to do with the change: compare tile heights with rolled and unrolled
loops, as the limit of the code size otherwise hides which height is best.

## One test hung the GPU

An experiment with 32x8 tiles and 8 subgroups ended in `VK_ERROR_DEVICE_LOST`. That tile needs
more than the 49152 bytes of shared memory the GPU has, which is probably the cause. Check
`getSharedByteSize` before trying larger tiles.

