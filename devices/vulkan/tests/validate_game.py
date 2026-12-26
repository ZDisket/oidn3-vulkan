#!/usr/bin/env python3
## SPDX-License-Identifier: Apache-2.0

"""Compare a compressed model with the full model on frame captures at identical resolution.

Supply --weights for an external candidate. The baseline always uses the original weights
from the source tree in this mode, independent of the model embedded in the library.
To test an embedded candidate, supply --reference-weights pointing to the full model.
The candidate uses fast arithmetic by default. Use --candidate-mode to test the same
weights with standard arithmetic or just the FP16 input embedding.
This comparison needs Python and NumPy. It does not import the training code.
Use a separate directory per sequence. Inputs follow the make_lite_weights.py NPZ convention.
Include a linear HDR RGB array named clean at output resolution in each frame.
Missing references leave the linear comparison in the CSV but fail the two-limit check.
The optional display_level scalar defaults to 1 and affects tone mapping only.
Specify output_size as (height, width) for exact output dimensions, or use upscale (default 2).
Set reset_history to true on the first frame after a cut.
"""

import argparse
from contextlib import ExitStack
import csv
import os
from pathlib import Path
import sys

import numpy as np


def ratio(value, reference):
  if reference == 0:
    return 0. if value == 0 else float('inf')
  return 100. * value / reference


def output_size(record, height, width):
  if 'output_size' in record:
    size = record['output_size']
    if 'upscale' in record or size.shape != (2,) or not np.issubdtype(size.dtype, np.integer):
      raise ValueError('Expected integer output_size (height, width) without upscale')
    # The API allows the input at 3x to be rounded down on either axis.
    if any(target < source or target // 3 > source for source, target in zip((height, width), size.tolist())):
      raise ValueError('Output dimensions outside the supported range')
    return tuple(map(int, size))
  scale = float(np.asarray(record.get('upscale', 2.)).item())
  if not (1 <= scale <= 3):
    raise ValueError('Invalid upscale factor')
  return round(height * scale), round(width * scale)


def measure(reference, result, clean, level):
  if result.shape != reference.shape:
    raise ValueError('The output resolution changed')
  if not (np.isfinite(reference).all() and np.isfinite(result).all()):
    raise ValueError('Non-finite filter output')
  reference = reference.astype(np.float64, copy=False)
  result = result.astype(np.float64, copy=False)
  distance = np.sum(np.abs(result - reference), dtype=np.float64)
  difference = ratio(distance, np.sum(np.abs(reference), dtype=np.float64))
  if clean is None:
    return difference, None, None, None
  if clean.shape != result.shape or not np.isfinite(clean).all() or not np.isfinite(level) or level <= 0:
    raise ValueError('Invalid clean reference or display level')

  def tone(x):
    v = x.astype(np.float64, copy=False).clip(min=0)
    return (v / (level + v)) ** (1 / 2.2)

  target = tone(clean)
  before = np.sqrt(np.mean(np.square(tone(reference) - target)))
  after = np.sqrt(np.mean(np.square(tone(result) - target)))
  return difference, before, after, ratio(after - before, before)


# Five aligned half3 planes, roughness in the padding of the normal, then linear FP32 depth.
# The filter sees one input buffer. The aligned half3 output uses a separate buffer.
FLOAT, HALF, HALF3_ALIGNED = 1, 257, 261


def pack_half(frame):
  height, width, _ = frame['col'].shape
  count = width * height
  packet = np.empty(44 * count, dtype=np.uint8)
  planes = packet[:40 * count].view(np.float16).reshape(5, height, width, 4)
  planes[..., 3] = 0
  for i, key in enumerate(('col', 'alb', 'salb', 'nrm', 'mvzb')):
    planes[i, ..., :3] = frame[key]
  planes[3, ..., 3] = frame['rgh'][..., 0]
  packet[40 * count:].view(np.float32)[:] = frame['z'].reshape(-1)
  layout = [(name, fmt, width, height, offset, stride, width * stride) for name, fmt, offset, stride in (
    (b'color', HALF3_ALIGNED, 0, 8), (b'diffuseAlbedo', HALF3_ALIGNED, 8 * count, 8),
    (b'specularAlbedo', HALF3_ALIGNED, 16 * count, 8),
    (b'normal', HALF3_ALIGNED, 24 * count, 8), (b'roughness', HALF, 24 * count + 6, 8),
    (b'motion', HALF3_ALIGNED, 32 * count, 8), (b'depth', FLOAT, 40 * count, 4))]
  return packet, tuple(layout)


def run_aligned(filt, packet, layout, size, jitter):
  oidn = filt.oidn
  height, width = size
  output = np.empty((height, width, 4), dtype=np.float16)
  if not filt.buffers:
    filt.buffers['input'] = oidn.NewBuffer(oidn.device, packet.nbytes)
    filt.buffers['output'] = oidn.NewBuffer(oidn.device, output.nbytes)
    oidn.check()
    for name, *params in layout:
      oidn.SetFilterImage(filt.filter, name, filt.buffers['input'], *params)
    oidn.SetFilterImage(filt.filter, b'output', filt.buffers['output'], HALF3_ALIGNED, width, height, 0, 8, 8 * width)
    oidn.check()
  oidn.WriteBuffer(filt.buffers['input'], 0, packet.nbytes, packet.ctypes.data)
  oidn.SetFilterFloat2(filt.filter, b'jitterOffset', *jitter)
  oidn.CommitFilter(filt.filter)
  oidn.check()
  oidn.ExecuteFilter(filt.filter)
  oidn.check()
  oidn.ReadBuffer(filt.buffers['output'], 0, output.nbytes, output.ctypes.data)
  oidn.check()
  return output[..., :3].astype(np.float32)


def parse_args():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--lib-dir', required=True)
  models = parser.add_mutually_exclusive_group(required=True)
  models.add_argument('--weights', type=Path,
                      help='candidate weights to compare against the original model in weights/')
  models.add_argument('--reference-weights', type=Path,
                      help='original full weights to compare against the embedded candidate')
  parser.add_argument('--candidate-mode', choices=('fast', 'half', 'standard'), default='fast',
                      help='arithmetic for the candidate, independent of the reference (default fast)')
  parser.add_argument('--frames', type=Path, required=True, nargs='+')
  parser.add_argument('--csv', type=Path, required=True)
  formats = parser.add_mutually_exclusive_group()
  formats.add_argument('--aligned-half', action='store_true', help='pack inputs into one aligned FP16 buffer')
  formats.add_argument('--float-input', action='store_true', help='use FP32 images instead of FP16')
  reference = parser.add_mutually_exclusive_group()
  reference.add_argument('--reference-fast', action='store_true', help='also enable fast mode on the full model')
  reference.add_argument('--reference-half', action='store_true',
                         help='use the FP16 input embedding on the full model with fast mode off')
  return parser.parse_args()


def compare_frames(args, on_frame=None):
  """Replay the captures in order and optionally inspect each output before releasing the buffers."""
  from oidn_runtime import ROOT, LibraryFilter, Oidn

  original = args.reference_weights or Path(ROOT) / 'weights' / 'rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza'
  if args.csv.exists():
    for path in (original, args.weights):
      if path and path.samefile(args.csv):
        raise ValueError('The CSV would overwrite a weights file')

  dtype = np.float32 if args.float_input else np.float16
  os.environ['OIDN_VULKAN_TEMPORAL_SCALE'] = '100'
  # The two devices have different settings. DLLs may cache their own copy of the process environment.
  os.environ.pop('OIDN_VULKAN_FAST_MODE', None)
  os.environ.pop('OIDN_VULKAN_FLOAT16_INPUT', None)
  channels = dict(col=3, alb=3, salb=3, rgh=1, z=1, nrm=3, mvzb=3)
  rows = []
  with ExitStack() as devices:
    baseline = Oidn(args.lib_dir, fast_mode=args.reference_fast, float16_input=args.reference_half)
    devices.callback(baseline.ReleaseDevice, baseline.device)
    current = Oidn(args.lib_dir, fast_mode=args.candidate_mode == 'fast',
                   float16_input=args.candidate_mode != 'standard')
    devices.callback(current.ReleaseDevice, current.device)
    for directory in args.frames:
      files = sorted(directory.glob('*.npz'))
      if not files:
        raise ValueError(f'No NPZ frames in {directory}')
      with ExitStack() as filters:
        before = LibraryFilter(baseline, True, original)
        filters.callback(before.release)
        after = LibraryFilter(current, True, args.weights)
        filters.callback(after.release)
        locked_shape = None
        for path in files:
          if args.csv.exists() and path.samefile(args.csv):
            raise ValueError('The CSV would overwrite an input frame')
          with np.load(path, allow_pickle=False) as record:
            frame = {key: np.ascontiguousarray(record[key], dtype=np.float32) for key in channels}
            height, width, _ = frame['col'].shape
            if width == 0 or height == 0:
              raise ValueError(f'Empty image in {path}')
            for key, count in channels.items():
              data = frame[key]
              if data.shape != (height, width, count):
                raise ValueError(f'Invalid {key} shape in {path}')
              if key == 'z':
                if np.isnan(data).any():
                  raise ValueError(f'NaN depth in {path}')
              elif not np.isfinite(data).all():
                raise ValueError(f'Non-finite {key} in {path}')
              elif dtype == np.float16 and (key != 'mvzb' or args.aligned_half) and np.abs(data).max() > 65504:
                raise ValueError(f'{key} does not fit in FP16 in {path}')
            jitter = tuple(record['jitter'].reshape(2))
            size = output_size(record, height, width)
            reset = np.asarray(record.get('reset_history', False)).item()
            if reset not in (False, True):
              raise ValueError(f'Invalid reset_history in {path}')
            level = float(np.asarray(record.get('display_level', 1.)).item())
            clean = record.get('clean')
          if not np.isfinite(jitter).all() or not np.isfinite(level) or level <= 0:
            raise ValueError(f'Invalid jitter or display level in {path}')
          shape = (height, width, size)
          if locked_shape and locked_shape != shape:
            raise ValueError(f'Resolution changed in {directory}. Start a separate sequence.')
          locked_shape = shape
          if reset:
            for filt in (before, after):
              filt.oidn.SetFilterBool(filt.filter, b'resetHistory', True)
              filt.oidn.check()
          if args.aligned_half:
            packet, layout = pack_half(frame)
            a = run_aligned(before, packet, layout, size, jitter)
            b = run_aligned(after, packet, layout, size, jitter)
          else:
            a = before(frame, size, jitter, None, dtype)
            b = after(frame, size, jitter, None, dtype)
          rows.append((str(path), *measure(a, b, clean, level)))
          if on_frame is not None:
            on_frame(a, b, clean, level, rows[-1][1:])
  return rows


def main():
  args = parse_args()
  rows = compare_frames(args)
  with args.csv.open('w', newline='') as output:
    writer = csv.writer(output)
    writer.writerow(('frame', 'rgb_difference_pct', 'original_rmse', 'new_rmse', 'rmse_increase_pct'))
    writer.writerows(rows)
  peak = max(rows, key=lambda row: row[1])
  print(f'Mean RGB difference was {np.mean([row[1] for row in rows]):.4f}%')
  print(f'Worst RGB difference over {len(rows)} frames was {peak[1]:.4f}% at {peak[0]}')
  scored = [row for row in rows if row[-1] is not None]
  if not scored:
    sys.exit('No clean frames. The RMSE limit could not be checked.')
  loss = max(scored, key=lambda row: row[-1])
  print(f'Mean RMSE increase was {np.mean([row[-1] for row in scored]):.4f}%')
  print(f'Worst RMSE increase over {len(scored)} clean frames was {loss[-1]:.4f}% at {loss[0]}')
  if peak[1] > 8. or loss[-1] > 8.:
    sys.exit('The model exceeded at least one 8% limit.')
  if len(scored) != len(rows):
    missing = next(row[0] for row in rows if row[-1] is None)
    sys.exit(f'Missing clean references on {len(rows) - len(scored)} of {len(rows)} frames, starting at {missing}. '
             'The RMSE limit could not be checked on every frame.')


if __name__ == '__main__':
  try:
    main()
  except (ValueError, OSError, KeyError) as error:
    sys.exit(str(error))
