#!/usr/bin/env python3
## SPDX-License-Identifier: Apache-2.0

# Convert the temporal filter to the game model using frozen channel selections and input statistics.
# Run from the repository with Python, PyTorch, NumPy and zstandard. See doc/vulkan.md for the data.
#
# python devices/vulkan/tests/make_game_weights.py --moments game-moments.npz --output game.tza

import argparse
import hashlib
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / 'training'))
import tza

# Channel indices and orders are fixed for this version of the source weights.
# Each spatial mask specifies an input order and the number of full 3x3 groups for the encoder and decoder.
widths = {
  'enc0.proj_conv': [
    0, 1, 2, 4, 5, 6, 11, 14, 16, 17, 18, 20, 22, 24, 25, 27, 28, 29, 30, 33, 34, 35, 36, 37, 39, 42, 43,
    44, 45, 46, 47, 50, 51, 53, 54, 56, 57, 59, 60, 61, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 75, 76, 77,
    78, 79, 80, 82, 84, 85, 86, 87, 88, 89, 90, 92, 96, 98, 99, 101, 102, 103, 104, 107, 108, 109, 111, 112,
    114, 115, 116, 117, 118, 123, 124, 125, 126, 127, 128, 129, 131, 134, 135, 136, 140, 141, 142, 143, 144,
    145, 146, 147, 148, 149, 151, 153, 155, 156, 157, 161, 162, 165, 167, 168, 169, 170, 173, 175, 176, 178,
    179, 180, 181, 183, 184, 186, 189, 190, 191
  ],
  'dec0.fe_conv': [
    1, 4, 6, 8, 9, 10, 11, 13, 15, 16, 19, 20, 21, 22, 23, 24, 25, 26, 27, 29, 30, 32, 33, 36, 41, 42, 43,
    44, 46, 49, 50, 52, 53, 54, 57, 59, 60, 61, 62, 64, 68, 69, 70, 72, 73, 75, 76, 77, 78, 81, 84, 87, 88,
    89, 93, 94, 96, 98, 99, 100, 101, 103, 105, 108, 109, 110, 111, 112, 113, 117, 120, 121, 122, 123, 125,
    127, 129, 130, 133, 135, 136, 137, 140, 143, 144, 145, 147, 148, 149, 150, 152, 153, 154, 156, 157, 158,
    159, 160, 161, 163, 164, 165, 166, 167, 168, 171, 173, 175, 177, 178, 179, 180, 182, 184, 186, 188, 191,
    192, 193, 195, 196, 197, 200, 201, 203, 205, 206, 209, 213, 214, 215, 216, 217, 218, 220, 221, 222, 223,
    224, 225, 227, 229, 230, 232, 235, 236, 238, 239, 241, 244, 245, 246, 247, 248, 249, 250, 251, 252, 254,
    255
  ],
}
stencils = [
  ([
    0, 1, 4, 9, 11, 12, 20, 23, 7, 5, 16, 19, 21, 28, 27, 14, 22, 2, 3, 6, 8, 10, 13, 15, 17, 18, 24, 25,
    26, 29, 30, 31
  ], 8, 8),
  ([
    6, 8, 10, 11, 12, 13, 16, 20, 22, 23, 28, 29, 31, 37, 40, 43, 44, 47, 49, 55, 62, 66, 70, 71, 74, 77,
    83, 84, 86, 87, 94, 95, 72, 42, 85, 5, 26, 54, 93, 33, 63, 32, 56, 73, 18, 89, 50, 61, 3, 51, 82, 36,
    24, 69, 1, 15, 46, 39, 57, 45, 91, 79, 92, 64, 75, 7, 17, 48, 58, 78, 60, 38, 2, 65, 9, 67, 53, 59, 35,
    14, 4, 25, 27, 88, 68, 30, 90, 21, 81, 34, 41, 0, 80, 76, 19, 52
  ], 96, 32),
]


def fold(tensors, key, packed, keep):
  """Replace removed coefficients by their linear predictions from the retained inputs."""
  original = tensors[key + '.weight']
  weight = original.reshape(original.shape[0], -1).astype(np.float64)
  quantized = key + '.scale' in tensors
  if quantized:
    weight *= tensors[key + '.scale'][:, None]
  size = weight.shape[1] + 1
  if packed.shape != (size * (size + 1) // 2,) or not np.isfinite(packed).all():
    raise ValueError(f'Invalid input statistics for {key}')
  i, j = np.tril_indices(size)
  moment = np.empty((size, size), dtype=np.float64)
  moment[i, j] = moment[j, i] = packed
  mean = moment[:-1, -1]
  cov = moment[:-1, :-1] - np.outer(mean, mean)
  # Ridge scaled by input variance, including a floor for nearly constant channels.
  diag = cov.diagonal()
  cov += np.diag(0.001 * (diag + 0.002 * diag.mean() + 1e-8))
  drop = np.setdiff1d(np.arange(weight.shape[1]), keep)
  predict = np.linalg.solve(cov[np.ix_(keep, keep)], cov[np.ix_(keep, drop)])
  target = weight[:, keep] + weight[:, drop] @ predict.T
  if quantized:
    scales = (np.abs(target).max(1) / 127).clip(1e-10)
    codes = np.rint(target / scales[:, None]).clip(-127, 127).astype(np.int8)
    tensors[key + '.scale'] = scales.astype(np.float32)
    actual = codes * tensors[key + '.scale'].astype(np.float64)[:, None]
  else:
    codes = target.astype(original.dtype)
    actual = codes.astype(np.float64)

  bias = tensors[key + '.bias']
  corrected = bias.astype(np.float64) + weight @ mean - actual @ mean[keep]
  tensors[key + '.bias'] = corrected.astype(bias.dtype)
  if not np.isfinite(actual).all() or not np.isfinite(tensors[key + '.bias']).all():
    raise ValueError(f'Non-finite result for {key}')
  return codes


def reorder(tensors, key, order):
  for suffix in ('.weight', '.bias', '.scale'):
    if key + suffix in tensors:
      tensors[key + suffix] = tensors[key + suffix][order]


def compress_embedding(tensors, moments):
  """Retain selected ReLU channels and fold the rest into a low-rank linear subspace."""
  keep = np.array([
    0, 5, 8, 11, 12, 24, 25, 26, 27, 33, 37, 40, 47, 53, 56, 59
  ])
  basis = moments['basis']
  # The trailing features are affine functions of the normalized inputs. Shift them
  # so their ReLU is linear in the unit cube and compensate in the following layer.
  a = tensors['embed.conv_a.weight']
  b = tensors['embed.conv_a.bias']
  a = np.concatenate((a[keep, :, 0, 0], basis)).astype(a.dtype)
  b = np.concatenate((b[keep], np.maximum(-basis, 0.).sum(1) + 0.001)).astype(a.dtype)
  tensors['embed.conv_a.weight'] = a[:, :, None, None]
  tensors['embed.conv_a.bias'] = b.astype(tensors['embed.conv_a.bias'].dtype)

  # Joint moments of the original hidden units and the inputs include the mean in the last column.
  key = 'embed.conv_b'
  second = tensors[key + '.weight']
  weights = second[:, :, 0, 0].astype(np.float64)
  channels = weights.shape[1]
  joint = moments['joint']
  mean = joint[:-1, -1]
  transform = np.zeros((len(a), len(mean)))
  transform[:len(keep), keep] = np.eye(len(keep))
  transform[len(keep):, channels:] = a[len(keep):]
  new_mean = transform @ mean
  new_mean[len(keep):] += b[len(keep):]

  cov = joint[:-1, :-1] - np.outer(mean, mean)
  cov = (cov + cov.T) * 0.5
  diag = cov.diagonal()
  cov += np.diag(0.000075 * (diag + 0.0001 * diag.mean() + 1e-8))
  projected = transform @ cov @ transform.T
  rhs = transform @ cov[:, :channels] @ weights.T
  result = np.linalg.solve(projected, rhs).T.astype(second.dtype)
  bias = tensors[key + '.bias']
  shifted = bias.astype(np.float64) + weights @ mean[:channels] - result.astype(np.float64) @ new_mean
  tensors[key + '.weight'] = result[:, :, None, None]
  tensors[key + '.bias'] = shifted.astype(bias.dtype)


def convert(tensors, moments):
  compress_embedding(tensors, moments)
  for key, indices in widths.items():
    keep = np.array(indices)
    prev = key.split('.')[0] + '.expd_conv'
    reorder(tensors, prev, keep)
    codes = fold(tensors, key, moments[key], keep)
    tensors[key + '.weight'] = codes[:, :, None, None]

  # In each layer, a channel uses nine taps, a five-tap cross, or the middle column.
  # Preserve all four pixel phases of each channel in the first skip connection.
  cross = ({'enc': 8, 'dec': 8}, {'enc': 0, 'dec': 32})
  # Rearrange matching inputs and outputs together, including both sides of the skip connection.
  for level, (indices, enc, dec) in enumerate(stencils):
    repeat = 4 if level == 0 else 1
    order = (np.array(indices)[:, None] * repeat + np.arange(repeat)).reshape(-1)
    for stage, full in [('enc', enc), ('dec', dec)]:
      key = f'{stage}{level}.spat_conv'
      original = tensors[key + '.weight']
      if full < len(indices):
        positions = np.arange(len(order) * 9).reshape(len(order), 3, 3)
        stop = full + cross[level][stage]
        corners = positions[order[full * repeat:stop * repeat], ::2, ::2]
        sides = positions[order[stop * repeat:], :, ::2]
        keep = np.delete(positions.ravel(), np.concatenate([corners.ravel(), sides.ravel()]))
        sparse = np.zeros_like(original)
        sparse.reshape(len(sparse), -1)[:, keep] = fold(tensors, key, moments[key], keep)
        tensors[key + '.weight'] = sparse

  for level, (indices, _, _) in enumerate(stencils):
    repeat = 4 if level == 0 else 1
    order = (np.array(indices)[:, None] * repeat + np.arange(repeat)).reshape(-1)
    producers = ['embed.conv_b'] if level == 0 else [f'enc{level-1}.spat_conv', f'enc{level-1}.proj_conv']
    consumers = [f'enc{level}.spat_conv', f'dec{level}.spat_conv']
    if level > 0:
      consumers.append(f'enc{level-1}.expd_conv')
    decoder = f'dec{level+1}'
    for key in producers + [decoder + '.spat_conv', decoder + '.proj_conv']:
      reorder(tensors, key, indices if key == 'embed.conv_b' else order)
    for key in consumers + [decoder + '.fe_conv', decoder + '.expd_conv']:
      tensors[key + '.weight'] = tensors[key + '.weight'][:, order]


def write(output, moments):
  path = root / 'weights' / 'rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza'
  if path.resolve() == output.resolve() or (output.exists() and output.samefile(path)):
    raise ValueError('The output would replace the original weights')
  expected = '24d1eb050a86b5b0c35ccdeb5b7c317297415ff6c1d3cab93650a979c5211b1f'
  if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
    raise ValueError('This selection requires the original temporal model')
  reader = tza.Reader(str(path))
  source = {name: reader[i] for name, i in reader.get_indices().items()}
  tensors = {name: value.numpy() for name, (value, layout) in source.items()}
  convert(tensors, moments)
  # Keep the supplied output intact if a math library rounds differently or the write fails.
  with tempfile.TemporaryDirectory(dir=output.parent) as temp:
    converted = Path(temp) / 'game.tza'
    with tza.Writer(str(converted)) as writer:
      for key, value in tensors.items():
        writer.write(key, torch.from_numpy(np.ascontiguousarray(value)), source[key][1])
    expected = '1566ad1d56e8518d9b8d163b351b01d2bac2459479afe9b07491e7abf079a555'
    if hashlib.sha256(converted.read_bytes()).hexdigest() != expected:
      raise ValueError('Conversion did not reproduce the game model. Check the dependencies in doc/vulkan.md')
    converted.replace(output)


def main():
  parser = argparse.ArgumentParser(description='Convert the full temporal model using fixed calibration data')
  parser.add_argument('--moments', type=Path, required=True, help='frozen calibration statistics (NPZ)')
  parser.add_argument('--output', type=Path, required=True, help='destination TZA')
  args = parser.parse_args()
  expected = 'a8966ddea7a2f9b8f471330406ab836d9c9cec0940c8a900843d3e14a35ab6cf'
  if hashlib.sha256(args.moments.read_bytes()).hexdigest() != expected:
    sys.exit('Unexpected calibration data')
  if args.output.exists() and args.moments.samefile(args.output):
    sys.exit('The output would replace the input statistics')
  with np.load(args.moments, allow_pickle=False) as moments:
    write(args.output, moments)


if __name__ == '__main__':
  main()
