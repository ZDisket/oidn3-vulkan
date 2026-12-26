#!/usr/bin/env python3
## Copyright 2026 ZDisket
## Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
## SPDX-License-Identifier: Apache-2.0

# Compiles the GLSL kernels in shaders/ to the SPIR-V embedded in the library (vulkan_shaders.cpp).
# The generated file is part of the source tree, so this is needed only after changing a kernel:
#
#   python3 compile_shaders.py [--glslang PATH] [--spirv-opt PATH] [--spirv-val PATH]
#
# It needs glslangValidator (or glslang) with support for GL_KHR_cooperative_matrix (14.0 or newer), and
# optionally spirv-opt and spirv-val, e.g. from the Vulkan SDK.

import argparse, os, shutil, struct, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))

# Name of the blob, source, defines
KERNELS = [
  ('autoexposureBins',        'autoexposure_bins',   []),
  ('autoexposureBinsTexture', 'autoexposure_bins',   ['TEXTURE']),
  ('autoexposureReduce',      'autoexposure_reduce', []),
  ('convBlock',               'conv_block',          []),
  ('convBlockDot',            'conv_block',          ['DOT']),
] + [
  # The cooperative matrix sizes and tile heights which VulkanConvBlock may select
  (f'convBlockCoopMat{M}x{K}x{N}h{H}', 'conv_block_coopmat',
   ['COOPMAT', f'COOPMAT_M={M}', f'COOPMAT_K={K}', f'COOPMAT_N={N}', f'TILE_H={H}'])
  for M, K, N in ((16, 32, 16), (16, 16, 16), (8, 32, 16)) for H in (8, 6, 4, 2)
] + [
  # Tile heights and numbers of subgroups per block of 32 output channels, see VulkanConvBlock
  (f'convBlockCoopMatDirectH{H}P{P}', 'conv_block_coopmat_direct', ['COOPMAT_DIRECT', f'TILE_H={H}', f'PARTS={P}'])
  for H, P in ((10, 2), (8, 2), (6, 2), (4, 1), (2, 2))
] + [
  ('convBlockCoopMatDirectH10P2Short', 'conv_block_coopmat_direct',
   ['COOPMAT_DIRECT', 'TILE_H=10', 'PARTS=2', 'SHORT_SPATIAL']),
] + [
  # Tiles of small Ampere devices, see VulkanDevice::hasCompactTiles()
  ('convBlockCoopMatDirectH4P2Compact', 'conv_block_coopmat_direct',
   ['COOPMAT_DIRECT', 'TILE_H=4', 'PARTS=2', 'SHORT_SPATIAL', 'COMPACT', 'FIXED_ORDER']),
  ('convBlockCoopMatDirectH4P2CompactStagger', 'conv_block_coopmat_direct',
   ['COOPMAT_DIRECT', 'TILE_H=4', 'PARTS=2', 'SHORT_SPATIAL', 'COMPACT']),
] + [
  ('convBlockCoopMatDirectH4P2Pyr' + ('Texture' if texture else ''), 'conv_block_coopmat_direct',
   ['COOPMAT_DIRECT', 'TILE_H=4', 'PARTS=2', 'SHORT_SPATIAL', 'COMPACT', 'FUSED_PYR'] +
   (['TEXTURE'] if texture else []))
  for texture in (False, True)
] + [
  ('convBlockCoopMatDirectH6P2Pyr' + ('Texture' if texture else ''), 'conv_block_coopmat_direct',
   ['COOPMAT_DIRECT', 'TILE_H=6', 'PARTS=2', 'FUSED_PYR'] + (['TEXTURE'] if texture else []))
  for texture in (False, True)
] + [
  ('coopmatProbe',            'coopmat_probe',       []),
  ('coopmatProbeFloat16',     'coopmat_probe',       ['FLOAT16']),
  ('disocclusion',            'disocclusion',        []),
  ('disocclusionTexture',     'disocclusion',        ['TEXTURE']),
  ('imageCopy',               'image_copy',          []),
  ('inputEmbed',              'input_embed',         []),
  ('inputEmbedTexture',       'input_embed',         ['TEXTURE']),
  ('inputEmbedFloat16',        'input_embed',        ['COOPMAT_DIRECT', 'FLOAT16']),
  ('inputEmbedFloat16Texture', 'input_embed',        ['COOPMAT_DIRECT', 'FLOAT16', 'TEXTURE']),
  ('inputPyramid',            'input_pyramid',       []),
  ('inputPyramidTexture',     'input_pyramid',       ['TEXTURE']),
  ('inputPyramidCoarse',      'input_pyramid_coarse',[]),
  ('outputFilter',            'output_filter',       []),
  ('outputFilterTexture',     'output_filter',       ['TEXTURE']),
]

def run(cmd):
  result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
  if result.returncode != 0:
    sys.exit(f'{" ".join(cmd)}\n{result.stdout}')

# Returns the macros DEFINE_CONV1 and DEFINE_CONV3, which define a convolution with cooperative matrices
# (see conv_block_coopmat.comp). They are generated because drivers create several times slower code for the same
# loops with computed indices of the matrices, even if the loops are unrolled, and optimizing the SPIR-V does
# not help as long as the other loops depend on specialization constants.
#
# Loading the matrices is what limits the speed, not multiplying them, so each one is used as often as
# possible: a matrix of activations, which has M pixels of a row of the source, for the output rows of all
# vertical taps and for 32 output channels, and a matrix of weights for all pixels of the tile. The weights
# are in blocks of 32 x 32 channels with the input channels as rows. Each subgroup computes every
# NUM_SUBGROUPS-th block of 32 output channels.
def generate_conv(M, K, N, tile_h):
  assert N == 16 # STORE_ACCUM stores 32 output channels as two matrices, as which the weights are stored too
  CW, CN = 16 // M, 32 // N # matrices per row of the tile, and per 32 output channels
  layout = 'gl_CooperativeMatrixLayoutRowMajor'
  accum = lambda y, cw, n: f'accum{(y * CW + cw) * CN + n}'
  macros = ''
  for kernel in (1, 3):
    lines = [f'#define DEFINE_CONV{kernel}(NAME, CONV, KERNEL, INC, OUTC, WEIGHT, SRC, X, Y, W)',
             'void NAME()', '{',
             'const int BLOCKS = ((OUTC) + 31) / 32;',
             '[[dont_unroll]] for (int ob = int(gl_SubgroupID); ob < BLOCKS; ob += NUM_SUBGROUPS)', '{',
             'const int oc4 = int(gl_SubgroupInvocationID) % 8;',
             'const Consts consts = loadConsts(CONV, ob * 8 + oc4);']
    lines += [f'AccumMat accum{i} = AccumMat(0);' for i in range(tile_h * CW * CN)]
    lines += [f'[[unroll]] for (int kx = 0; kx < {kernel}; ++kx)',
              f'[[unroll]] for (int ik = 0; ik < (INC) / {K}; ++ik)', '{',
              f'const int block = (ob * ((INC) / 32) + ik * {K} / 32) * {kernel * kernel} + kx;']
    for ky in range(kernel):
      for n in range(CN):
        lines += [f'WeightMat b{ky}_{n};',
                  f'coopMatLoad(b{ky}_{n}, WEIGHT.d, uint((block + {ky * kernel}) * 256 + '
                  f'{n * 32 * N // 4} + (ik * {K} % 32) * {N // 4}), {N // 4}u, {layout});']
    for y in range(tile_h + kernel - 1):
      for cw in range(CW):
        lines += ['{', f'const int k = kx, x = {cw * M}, y = {y};', 'ActMat a;',
                  f'coopMatLoad(a, SRC, localIndex(X, Y, ik * {K // 4}, W, INC), 8u, {layout});']
        for ky in range(kernel):
          if 0 <= y - ky < tile_h:
            for n in range(CN):
              c = accum(y - ky, cw, n)
              lines += [f'{c} = coopMatMulAdd(a, b{ky}_{n}, {c});']
        lines += ['}']
    lines += ['}']
    for y in range(tile_h):
      for cw in range(CW):
        lines += [f'STORE_ACCUM(CONV, {accum(y, cw, 0)}, {accum(y, cw, 1)}, {y * CW + cw}, ob, OUTC)']
    lines += ['}', '}']
    macros += ' \\\n'.join(lines) + '\n\n'
  return macros

# Same as above for conv_block_coopmat_direct.comp. The matrices have 16 pixels, i.e. a row of the tile, 32 input and
# 16 output channels. A subgroup computes all rows of the tile, for a block of 32 output channels or for a half of it
# (2 parts). A higher tile reuses the weights more often, but its accumulators need more registers, with which a core
# runs fewer subgroups at a time. So the higher tiles are faster in parts.
#
# The workgroups start at different input channels, so that not all of them read the same weights at the same time.
# The loop is not unrolled for 3x3, as the code would be large, nor in the lowest tiles. These are for small images,
# where a kernel is so short that fetching its code matters. The projection of the tiles with 6 rows is not unrolled
# either: a block with all 4 convolutions would have about 67 KB of code on the RTX 5090, which is 24 % slower. Rolling
# any one of its loops avoids that.
#
# The weights are loaded one step before their use, also across the blocks of output channels, and the first ones
# before the barrier. The activations are loaded one step before their use too, but after the barrier.
#
# The accumulators begin with the corrections, which saves an addition for each of them. Only the highest tiles add them
# after the products, as they are 50 % slower otherwise.
#
# The compact tiles unroll all loops over the input channels. With a fixed order the compiler also knows all
# positions of the weights and activations, which is faster unless many tiles compete for the same weights.
def generate_direct_conv(tile_h, parts, short_spatial, compact=False, fixed_order=False):
  rows, halves = tile_h, 2 // parts
  init_corr = tile_h <= 6
  corr = 'false' if init_corr else 'true' # whether to add them after the products
  macros = ''
  for name, kernel, unroll in (('CONV1', 1, tile_h >= 6 or compact),
                               ('PROJ', 1, tile_h > 6 or compact),
                               ('CONV3', 3, short_spatial)):
    steps = 'SPAT_STEPS' if kernel == 3 else '((INC) / 32)'
    lines = [f'#define DEFINE_{name}(NAME, CONV, KERNEL, INC, OUTC, WEIGHT, SRC, PAD_SRC, X, Y, W)',
             'void NAME()', '{',
             f'const int BLOCKS = ((OUTC) + 31) / 32, NUM_PARTS = {parts} * BLOCKS, STEPS = {steps};',
             'const int first = 0;' if fixed_order else
             'const int first = int(gl_WorkGroupID.x * 5 + gl_WorkGroupID.y * 7) % STEPS;']
    matrices = [(ky, n) for ky in range(kernel) for n in range(halves)]
    # In a block with zero corners, handle the middle column here and any side taps below.
    def select_step(step):
      if kernel == 3:
        return [f'const bool {step}Full = COLUMN_BLOCKS == 0 || {step} < 3 * FULL_BLOCKS;']
      return []
    block = lambda step: f'mix({step} - 2 * FULL_BLOCKS, {step} / 3, {step}Full)' if kernel == 3 else step
    column = lambda step: f'mix(1, {step} % 3, {step}Full)' if kernel == 3 else '0'
    lines += select_step('first')
    # Loads the weights of a step. With 2 parts, the part is also the half of the block of output channels.
    load = lambda ob, part, step: [f'next{ky}_{n} = Words4(WEIGHT).d[uint((({ob}) * ((INC) / 32) + ' +
                                   f'{block(step)}) * {kernel * kernel * 64} + ' +
                                   f'({column(step)} + {ky * kernel}) * 64 + ' +
                                   (f'{n}' if parts == 1 else f'({part}) % 2') + ' * 32) + gl_SubgroupInvocationID];'
                                   for ky, n in matrices]
    lines += [f'uvec4 next{ky}_{n};' for ky, n in matrices]
    lines += load(f'int(gl_SubgroupID) / {parts} % BLOCKS', 'int(gl_SubgroupID)', 'first')
    lines += ['barrier();',
             '[[dont_unroll]] for (int part = int(gl_SubgroupID); part < NUM_PARTS; part += NUM_SUBGROUPS)', '{',
             f'const int ob = part / {parts};']
    lines += [f'AccumMat accum{y}_{n} = AccumMat(0);' for y in range(rows) for n in range(halves)]
    lines += ['const int c4 = ob * 8 + int(gl_SubgroupInvocationID & 3u)' + ('' if parts == 1 else ' + part % 2 * 4') + ';']
    if init_corr:
      for n in range(halves):
        lines += ['{', f'const ivec4 corr = loadCorr(CONV, c4 + {n * 4});']
        lines += [' '.join(f'accum{y}_{n}[{e}] = corr[{e % 4}];' for e in range(8)) for y in range(rows)] + ['}']
    # Loads the activations of a step, a matrix for each row
    load_rows = lambda step: [f'{{ const int k = {column(step)}, ib = {block(step)}, x = 0, y = {y}; ' +
                              f'coopMatLoad(nextRow{y}, SRC, pairIndex(X, Y, ib, W, INC, PAD_SRC), ' +
                              'pixelStride(INC, PAD_SRC), ' +
                              'gl_CooperativeMatrixLayoutRowMajor); }' for y in range(rows + kernel - 1)]
    lines += [f'ActMat nextRow{y};' for y in range(rows + kernel - 1)] + load_rows('first')
    lines += [f'[[{"unroll" if unroll else "dont_unroll"}]] for (int i = 0; i < STEPS; ++i)', '{',
              'const int step = (i + first) % STEPS;',
              'const int nextStep = (step + 1) % STEPS;']
    lines += select_step('nextStep')
    for ky, n in matrices:
      lines += [f'WeightMat b{ky}_{n};', f'SET_WEIGHTS(b{ky}_{n}, next{ky}_{n})']
    lines += ['const int nextPart = i + 1 < STEPS ? part : part + NUM_SUBGROUPS;',
              f'const int nextOb = nextPart / {parts} % BLOCKS;']
    # Only unrolled convolutions can skip the last prefetch without a branch.
    prefetch = load('nextOb', 'nextPart', 'nextStep')
    if unroll:
      prefetch = ['if (i + 1 < STEPS || NUM_PARTS > NUM_SUBGROUPS) {'] + prefetch + ['}']
    lines += prefetch
    for y in range(rows + kernel - 1):
      lines += ['{', f'ActMat a = nextRow{y};']
      for ky in range(kernel):
        if 0 <= y - ky < rows:
          lines += [f'accum{y - ky}_{n} = coopMatMulAdd(a, b{ky}_{n}, accum{y - ky}_{n});' for n in range(halves)]
      lines += ['}']
    prefetch = load_rows('nextStep')
    if unroll:
      prefetch = ['if (i + 1 < STEPS) {'] + prefetch + ['}']
    lines += prefetch + ['}']
    if kernel == 3:
      # A cross-shaped block has just one row left in each side column. The center is already counted.
      lines += ['[[dont_unroll]] for (int j = 0; j < 2 * CROSS_BLOCKS; ++j)', '{',
                'const int ib = FULL_BLOCKS + j / 2, k = 2 * (j % 2), x = 0;']
      for n in range(halves):
        half = str(n) if parts == 1 else '(part % 2)'
        lines += [f'const uvec4 side{n} = Words4(WEIGHT).d[uint((ob * ((INC) / 32) + ib) * 576 + ' +
                  f'(3 + k) * 64 + {half} * 32) + gl_SubgroupInvocationID];',
                  f'WeightMat b{n};', f'SET_WEIGHTS(b{n}, side{n})']
      for y in range(rows):
        lines += ['{', f'const int y = {y + 1};', 'ActMat a;',
                  'coopMatLoad(a, SRC, pairIndex(X, Y, ib, W, INC, PAD_SRC), pixelStride(INC, PAD_SRC), ' +
                  'gl_CooperativeMatrixLayoutRowMajor);']
        lines += [f'accum{y}_{n} = coopMatMulAdd(a, b{n}, accum{y}_{n});' for n in range(halves)]
        lines += ['}']
      lines += ['}']
    if parts == 1:
      lines += [f'const Consts consts0 = loadConsts(CONV, c4, {corr}), consts1 = loadConsts(CONV, c4 + 4, {corr});']
      lines += [f'STORE_ACCUM(CONV, accum{y}_0, accum{y}_1, {y}, ob)' for y in range(rows)]
    else:
      lines += ['const int n = part % 2;', f'const Consts consts = loadConsts(CONV, c4, {corr});']
      lines += [f'STORE_HALF_ACCUM(CONV, accum{y}_0, {y}, ob, n)' for y in range(rows)]
    lines += ['}', '}']
    macros += ' \\\n'.join(lines) + '\n\n'
  return macros

# Decorates all floating-point arithmetic with NoContraction. Drivers may otherwise fuse multiplications and
# additions, and do it differently in the variants of a kernel for buffers and for textures, whose results
# must be identical.
def add_no_contraction(words):
  OP_DECORATE, NO_CONTRACTION = 71, 42
  ARITHMETIC = {127, 129, 131, 133, 136, 141, 142, 143, 144, 145, 146, 148} # OpFNegate ... OpDot
  ANNOTATIONS = {71, 72, 73, 74, 75, 332, 5632, 5633}
  header, body = list(words[:5]), words[5:]
  decorated, results, insert_at = set(), [], None
  i = 0
  while i < len(body):
    op, count = body[i] & 0xffff, body[i] >> 16
    if op in ANNOTATIONS:
      insert_at = i + count
      if op == OP_DECORATE and body[i + 2] == NO_CONTRACTION:
        decorated.add(body[i + 1])
    elif op in ARITHMETIC:
      results.append(body[i + 2])
    i += count
  new = []
  for r in results:
    if r not in decorated:
      new += [(3 << 16) | OP_DECORATE, r, NO_CONTRACTION]
  return header + list(body[:insert_at]) + new + list(body[insert_at:])

def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--glslang',   default=shutil.which('glslangValidator') or shutil.which('glslang'))
  parser.add_argument('--spirv-opt', default=shutil.which('spirv-opt'))
  parser.add_argument('--spirv-val', default=shutil.which('spirv-val'))
  parser.add_argument('--output',    default=os.path.join(ROOT, 'vulkan_shaders.cpp'))
  args = parser.parse_args()
  if not args.glslang:
    sys.exit('glslangValidator not found')

  out = ['// Generated by compile_shaders.py from the kernels in shaders/, do not edit', '',
         '#include "vulkan_shaders.h"', '', 'OIDN_NAMESPACE_BEGIN', '', 'namespace vkshaders {', '']
  coopmat, direct = [], []
  with tempfile.TemporaryDirectory() as tmp:
    for name, source, defines in KERNELS:
      spv = os.path.join(tmp, name + '.spv')
      values = dict(d.split('=') for d in defines if '=' in d)
      if 'COOPMAT' in defines:
        with open(os.path.join(tmp, 'conv_coopmat.glsl'), 'w') as f:
          f.write(generate_conv(*(int(values[v]) for v in ('COOPMAT_M', 'COOPMAT_K', 'COOPMAT_N', 'TILE_H'))))
      if 'PARTS' in values:
        with open(os.path.join(tmp, 'conv_coopmat_direct.glsl'), 'w') as f:
          f.write(generate_direct_conv(int(values['TILE_H']), int(values['PARTS']), 'SHORT_SPATIAL' in defines,
                                       'COMPACT' in defines, 'FIXED_ORDER' in defines))
      run([args.glslang, '-V', '--target-env', 'vulkan1.2', '-I' + os.path.join(ROOT, 'shaders'), '-I' + tmp] +
          ['-D' + d for d in defines] + [os.path.join(ROOT, 'shaders', source + '.comp'), '-o', spv])
      if args.spirv_opt:
        # Only strip the names: optimizing before the specialization constants are known has no benefit
        run([args.spirv_opt, '--strip-debug', spv, '-o', spv])
      data = open(spv, 'rb').read()
      words = add_no_contraction(struct.unpack(f'<{len(data) // 4}I', data))
      data = struct.pack(f'<{len(words)}I', *words)
      open(spv, 'wb').write(data)
      if args.spirv_val:
        run([args.spirv_val, '--target-env', 'vulkan1.2', spv])
      out.append(f'static const uint32_t {name}Code[] = {{')
      for i in range(0, len(words), 10):
        out.append('  ' + ' '.join(f'0x{w:08x},' for w in words[i : i + 10]))
      out.append('};')
      is_table = 'TILE_H' in values and 'FUSED_PYR' not in defines and 'SHORT_SPATIAL' not in defines
      prefix = 'static ' if is_table else ''
      out.append(f'{prefix}const VulkanShader {name} = {{"{name}", {name}Code, sizeof({name}Code)}};')
      out.append('')
      print(f'{name}: {len(data)} bytes')
      if 'COOPMAT' in defines:
        coopmat.append(f"  {{{values['COOPMAT_M']}, {values['COOPMAT_K']}, {values['COOPMAT_N']}, "
                       f"{values['TILE_H']}, &{name}}},")
      if 'PARTS' in values and is_table:
        direct.append(f"  {{{values['TILE_H']}, {values['PARTS']}, &{name}}},")
  out += ['const VulkanCoopMatShader convBlockCoopMat[] = {'] + coopmat + ['};',
          f'const int numConvBlockCoopMat = {len(coopmat)};', '',
          'const VulkanCoopMatDirectShader convBlockCoopMatDirect[] = {'] + direct + ['};',
          f'const int numConvBlockCoopMatDirect = {len(direct)};', '']
  out += ['} // namespace vkshaders', '', 'OIDN_NAMESPACE_END', '']
  with open(args.output, 'w', newline='\n') as f:
    f.write('\n'.join(out))

if __name__ == '__main__':
  main()
