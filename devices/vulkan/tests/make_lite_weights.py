#!/usr/bin/env python3
## Copyright 2026 ZDisket
## Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
## SPDX-License-Identifier: Apache-2.0 AND MIT

# Makes a smaller and faster version of the weights of the temporal filter, without training: removes the least
# important channels of the expansions (the 1x1 convolutions in the blocks of the U-Net), and refits the weights of
# the next layer by least squares so that they replace the removed channels as well as possible.
#
#   python3 make_lite_weights.py --output lite.tza [--frames DIR ...] [--cut enc0=96,dec0=64,...]
#
# The application passes the file to the filter: oidnSetSharedFilterData(filter, "weights", ptr, byteSize). It works
# with all devices, as the sizes of the layers are read from the weights.
#
# The importance of the channels and the fit depend on the images. By default these are small ray traced animations
# generated here. Frames of the actual application are better: --frames takes directories with one sequence each, of
# files which sort in order, in the format of numpy.savez with float32 arrays of shape [H, W, channels]: col (linear
# HDR color), alb, salb, nrm (-1..1), rgh, z (linear depth), mvzb (motion in pixels to the previous frame, change of
# the depth), jitter (2 values, the jitterOffset of the filter), and optionally upscale (one value, default: 2).
#
# Needs PyTorch, NumPy, and zstandard.

import argparse, glob, os, sys
import numpy as np
import torch
import torch.nn.functional as F

import compare_reference as reference
from compare_reference import ReferenceFilter, ConvBlock, SPHERES, ROOT, halton, psnr
from color import autoexposure, smooth_autoexposure
import tza

WEIGHTS = os.path.join(ROOT, 'weights', 'rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza')

## -------------------------------------------------------------------------------------------------
## Sequences: lists of (frame, jitterOffset, output size)
## -------------------------------------------------------------------------------------------------

# Renders an animation with random objects, light level, camera motion, and upscaling factor
def generate(seed, num_frames, clean=False):
  rng = np.random.default_rng(seed)
  spheres = list(SPHERES)
  camera = reference.camera
  velocity, turn, level = rng.uniform(-.12, .12, 2), rng.uniform(-.02, .02), 10 ** rng.uniform(-1, 1)
  upscale = (2, 1, 1.5, 3)[seed % 4]
  OW, OH = 480, 288
  W, H = int(OW / upscale), int(OH / upscale)
  try:
    SPHERES[:] = [((rng.uniform(-3, 3), r, rng.uniform(3, 9)), r, tuple(rng.uniform(.05, .95, 3)), rng.uniform(.03, 1))
                  for r in rng.uniform(.25, 1.2, rng.integers(3, 12))]
    reference.camera = lambda t: (np.array([velocity[0] * t, 1.2 + .01 * t, velocity[1] * t]), turn * t)
    sequence = []
    for t in range(num_frames):
      jitter = (halton(t + 1, 2) - 0.5, halton(t + 1, 3) - 0.5)
      frame = reference.render(t, W, H, jitter, spp=int(rng.integers(1, 4)), seed=seed * 1000)
      frame['col'] *= np.float32(level)
      sequence.append((frame, (-jitter[0], -jitter[1]), (OH, OW)))
    image = reference.render(num_frames - 1, OW, OH)['col'] * level if clean else None
  finally:
    SPHERES[:] = spheres
    reference.camera = camera
  return (sequence, image, level) if clean else sequence

def load(directory):
  sequence = []
  for path in sorted(glob.glob(os.path.join(directory, '*.npz'))):
    with np.load(path) as f:
      frame = dict(f)
    jitter  = tuple(float(v) for v in frame.pop('jitter').reshape(-1))
    upscale = float(frame.pop('upscale', np.array(2.)).reshape(-1)[0])
    H, W = frame['col'].shape[:2]
    sequence.append((frame, jitter, (round(H * upscale), round(W * upscale))))
  if not sequence:
    sys.exit('no frames in ' + directory)
  return sequence

## -------------------------------------------------------------------------------------------------
## Model
## -------------------------------------------------------------------------------------------------

moments = None # of the outputs of the expansions: name of the block -> sum of [x 1][x 1]^T, if collected

# As block_forward of compare_reference.py
def block_forward(self, x):
  x = out = self.spat_quant(F.relu(self.spat_conv(x)))
  if self.expd_conv is not None:
    out = self.expd_quant(F.relu(self.expd_conv(out)))
    if moments is not None:
      v = out.transpose(0, 1).flatten(1)
      v = torch.cat([v, torch.ones_like(v[:1])])
      m = v @ v.T / v.shape[1]
      moments[self.name] = moments.get(self.name, 0) + m
    if self.proj_conv is not None:
      out = self.proj_quant(F.relu(self.proj_conv(out) + x * self.residual_scale))
  if self.fe_conv is None:
    return out
  fe = F.pixel_shuffle(self.fe_quant(self.fe_conv(out) * self.fe_quant.step_size), 2)
  return fe if self.expd_conv is not None and self.proj_conv is None else (out, fe)

def run(model, sequence):
  model.history = prev = None
  outputs = []
  for frame, jitter, size in sequence:
    prev = exposure = smooth_autoexposure(autoexposure(torch.as_tensor(frame['col']).permute(2, 0, 1), prev), prev)
    outputs.append(model(frame, size, jitter, exposure))
  return outputs

# Removes channels of the expansion of a block one by one, each time the one whose removal changes the input of the
# next layer the least after refitting its weights. Returns the remaining channels.
def cut(block, moment, count):
  next_conv = block.proj_conv if block.proj_conv is not None else block.fe_conv
  weight = next_conv.weight.data.flatten(1)
  C = weight.shape[1]
  weight = torch.cat([weight, torch.zeros_like(weight[:, :1])], 1) # the last column is the bias
  moment = moment / moment[-1, -1]
  keep = list(range(C))
  for _ in range(count):
    index = torch.tensor(keep + [C], device=weight.device)
    M = moment[index][:, index]
    inverse = torch.linalg.inv(M + torch.diag(M.diag() * 1e-6 + 1e-9))
    error = (weight[:, index] ** 2).sum(0) / inverse.diag()
    i = int(error[:-1].argmin())
    channel = keep.pop(i)
    weight[:, index] -= weight[:, channel : channel + 1] * (inverse[i] / inverse[i, i])
    weight[:, channel] = 0

  # Quantize again
  next_conv.bias.data += weight[:, C]
  weight = weight[:, :C]
  scale = (weight.abs().max(1).values / 127).clamp(min=1e-12).view(-1, 1, 1, 1)
  next_conv.weight.data = torch.round(weight[:, :, None, None] / scale).clamp(-127, 127) * scale
  next_conv.weight_quantizer.step_size.data = scale
  return keep

## -------------------------------------------------------------------------------------------------

# Writes the weights with the channels removed. In the model the steps of the activations are 1.
def save(path, model, kept):
  reader = tza.Reader(WEIGHTS)
  tensors = {name: reader[index] for name, index in reader.get_indices().items()}
  for name, keep in kept.items():
    block = getattr(model.model.feature_extract, name)
    for suffix in ('weight', 'scale', 'bias'):
      key = f'{name}.expd_conv.{suffix}'
      tensors[key] = (tensors[key][0][keep], tensors[key][1])
    next_name, conv = ('proj_conv', block.proj_conv) if block.proj_conv is not None else ('fe_conv', block.fe_conv)
    scale = conv.weight_quantizer.step_size.data
    for suffix, value in (('weight', torch.round(conv.weight.data / scale)[:, keep].to(torch.int8)),
                          ('scale', scale.flatten().float()), ('bias', conv.bias.data.float())):
      key = f'{name}.{next_name}.{suffix}'
      tensors[key] = (value.contiguous(), tensors[key][1])
  with tza.Writer(path) as writer:
    for key, (value, layout) in tensors.items():
      writer.write(key, value, layout)

def main():
  global moments
  parser = argparse.ArgumentParser(description='Makes smaller weights for the temporal filter')
  parser.add_argument('--output', required=True)
  parser.add_argument('--frames', nargs='*', help='directories with sequences of frames to fit the weights to')
  parser.add_argument('--cut', default='enc0=96,enc1=96,dec1=128,dec0=64',
                      help='number of channels to remove per block; the rest should be a multiple of 32')
  parser.add_argument('--sequences', type=int, default=12, help='number of generated sequences without --frames')
  parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', help='of PyTorch')
  args = parser.parse_args()
  counts = {k: int(v) for k, v in (item.split('=') for item in args.cut.split(','))}

  reference.block_forward = block_forward
  model = ReferenceFilter(True, args.device)
  blocks = {n: b for n, b in model.model.feature_extract.named_children() if isinstance(b, ConvBlock)}
  for name, block in blocks.items():
    block.name = name

  if args.frames:
    sequences = [load(d) for d in args.frames]
  else:
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    with ProcessPoolExecutor(min(args.sequences + 4, os.cpu_count(), 16),
                             mp_context=multiprocessing.get_context('spawn')) as pool:
      futures = [pool.submit(generate, 100 + i, 6) for i in range(args.sequences)]
      tests = [pool.submit(generate, 900 + i, 8, True) for i in range(4)]
      sequences, tests = [f.result() for f in futures], [f.result() for f in tests]

  moments = {}
  for sequence in sequences:
    run(model, sequence)
  collected, moments = moments, None

  full = [] if args.frames else [run(model, sequence) for sequence, _, _ in tests]
  kept = {name: cut(blocks[name], collected[name], count) for name, count in counts.items()}
  save(args.output, model, kept)
  print(f'{args.output}: ' + ', '.join(f'{n} {len(k) + counts[n]} -> {len(k)} channels' for n, k in kept.items()))

  # Sequences which the weights were not fitted to
  for (sequence, clean, level), a in zip(tests if full else [], full):
    b = run(model, sequence)
    frame, _, size = sequence[0]
    lv = np.float32(level)
    print(f'{frame["col"].shape[1]}x{frame["col"].shape[0]} -> {size[1]}x{size[0]}: lite vs full '
          f'{min(psnr(x / lv, y / lv) for x, y in zip(a, b)):.1f} dB; vs clean: full {psnr(a[-1] / lv, clean / lv):.2f}, '
          f'lite {psnr(b[-1] / lv, clean / lv):.2f} dB')

if __name__ == '__main__':
  main()
