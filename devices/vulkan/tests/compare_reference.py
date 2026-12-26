#!/usr/bin/env python3
## Copyright 2026 ZDisket
## Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
## SPDX-License-Identifier: Apache-2.0

# Compares the output of the library with that of the PyTorch reference model (training/model.py) using
# the same weights, on a noisy ray traced animation generated here. The other tests only check that the
# results are consistent with each other, so run this one too after changing a kernel:
#
#   python3 compare_reference.py --lib-dir <directory of the built library> [--temporal-weights FILE] [--save DIR]
#
# Needs PyTorch, NumPy, and zstandard. The reference computes the network in FP64 and stores nothing in
# FP16, so the outputs are not identical: rounding the inputs of the network to FP16 as the library does
# changes the output of the reference itself by about 60 dB.

import argparse, ctypes as C, math, os, sys
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'training'))
# The training code loads and saves images with modules which are not needed here
import importlib.util, unittest.mock
for module in ('OpenImageIO', 'tensorboard', 'torch.utils.tensorboard'):
  if importlib.util.find_spec(module.split('.')[0]) is None:
    sys.modules[module] = unittest.mock.MagicMock()
import tza
from color import pu_norm_forward, autoexposure, smooth_autoexposure
from model import KPUNet, DecayedLayerNorm, ConvBlock
from quantization import LSQ, QConv2d

## -------------------------------------------------------------------------------------------------
## Scene
## -------------------------------------------------------------------------------------------------

SPHERES = [((-1.6, 0.9, 6.0), 0.9, (0.9, 0.25, 0.2), 0.05), ((0.4, 0.6, 4.6), 0.6, (0.2, 0.5, 0.9), 0.5),
           ((2.0, 1.1, 7.5), 1.1, (0.8, 0.75, 0.3), 0.2),   ((1.3, 0.35, 3.6), 0.35, (0.3, 0.8, 0.4), 0.9)]

def camera(t):
  return np.array([0.06 * t, 1.2 + 0.01 * t, 0.05 * t]), 0.006 * t # position, yaw

def to_view(p, t):
  pos, yaw = camera(t)
  q = p - pos
  c, s = math.cos(yaw), math.sin(yaw)
  return np.stack([c * q[..., 0] - s * q[..., 2], q[..., 1], s * q[..., 0] + c * q[..., 2]], -1)

def project(p, t, W, H): # to pixels, and linear depth
  v = to_view(p, t)
  f = 0.5 * W / math.tan(math.radians(35))
  return v[..., 0] / v[..., 2] * f + 0.5 * W, 0.5 * H - v[..., 1] / v[..., 2] * f, v[..., 2]

# Renders frame t, sampled at the pixel centers + jitter
def render(t, W, H, jitter=(0., 0.), spp=None, seed=0):
  pos, yaw = camera(t)
  f = 0.5 * W / math.tan(math.radians(35))
  x, y = np.meshgrid(np.arange(W) + 0.5 + jitter[0], np.arange(H) + 0.5 + jitter[1])
  v = np.stack([(x - 0.5 * W) / f, (0.5 * H - y) / f, np.ones_like(x)], -1)
  c, s = math.cos(yaw), math.sin(yaw)
  d = np.stack([c * v[..., 0] + s * v[..., 2], v[..., 1], -s * v[..., 0] + c * v[..., 2]], -1)

  dist = np.full((H, W), np.inf)
  nrm  = np.zeros((H, W, 3)); alb = np.zeros((H, W, 3)); rgh = np.ones((H, W))
  with np.errstate(divide='ignore', invalid='ignore'):
    k = -pos[1] / d[..., 1]
  hit = (k > 0) & (k < 200)
  p = pos + d * np.where(hit, k, 0)[..., None]
  checker = (np.floor(p[..., 0] * 2) + np.floor(p[..., 2] * 2)) % 2
  dist[hit] = k[hit]; nrm[hit] = (0, 1, 0); rgh[hit] = 0.6
  alb[hit] = (0.25 + 0.5 * checker[..., None] * np.array([1., 0.9, 0.8]))[hit]
  for center, r, color, rough in SPHERES:
    o = pos - np.array(center)
    a = (d * d).sum(-1); b = (d * o).sum(-1); disc = b * b - a * ((o * o).sum() - r * r)
    k = (-b - np.sqrt(np.maximum(disc, 0))) / a
    hit = (disc > 0) & (k > 0) & (k < dist)
    p = pos + d * np.where(hit, k, 0)[..., None]
    dist[hit] = k[hit]; nrm[hit] = ((p - np.array(center)) / r)[hit]; alb[hit] = color; rgh[hit] = rough

  isHit = np.isfinite(dist)
  p = pos + d * np.where(isHit, dist, 0)[..., None]
  light = np.array([0.5, 0.75, -0.43])
  shadow = np.ones((H, W))
  for center, r, _, _ in SPHERES:
    o = p + nrm * 1e-3 - np.array(center)
    b = (o * light).sum(-1)
    shadow[(b * b - (o * o).sum(-1) + r * r > 0) & (b < 0)] = 0
  diff = np.maximum((nrm * light).sum(-1), 0) * shadow * 3 + 0.35
  spec = np.maximum((nrm * light).sum(-1), 0) ** (2 / (rgh ** 2 + 0.02)) * shadow * (1 - rgh) * 8
  col = alb * diff[..., None] + spec[..., None]
  sky = np.stack([0.4 + 0 * x, 0.6 + 0 * x, 1.0 + 0 * x], -1) * (1 + v[..., 1:2])
  col = np.where(isHit[..., None], col, sky)
  if spp:
    rng = np.random.default_rng(seed + t)
    noise = rng.gamma(0.7 * spp, 1 / (0.7 * spp), (H, W, 1)) * rng.gamma(4 * spp, 1 / (4 * spp), (H, W, 3))
    col = np.where(isHit[..., None], col * noise, col)

  # Backward motion of the hit points in pixels, and the change of the linear depth
  far = np.where(isHit[..., None], p, pos + d * 1e4)
  x1, y1, z1 = project(far, t, W, H)
  x0, y0, z0 = project(far, t - 1, W, H)
  mv = np.stack([x0 - x1, y0 - y1, np.where(isHit, z0 - z1, 0)], -1)
  f0 = 0.04 * np.ones((H, W, 3)) + (1 - rgh[..., None]) * 0.2
  return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in dict(
    col=col, alb=alb, salb=f0, nrm=nrm, rgh=rgh[..., None],
    z=np.where(isHit, dist, np.inf)[..., None], mvzb=mv).items()}

def halton(i, base):
  f, r = 1., 0.
  while i > 0:
    f /= base; r += f * (i % base); i //= base
  return r

## -------------------------------------------------------------------------------------------------
## Library
## -------------------------------------------------------------------------------------------------

FORMATS = {('f', 1): 1, ('f', 2): 2, ('f', 3): 3, ('f', 4): 4, ('h', 1): 257, ('h', 2): 258, ('h', 3): 259, ('h', 4): 260}

class Oidn:
  def __init__(self, lib_dir):
    names = ('libOpenImageDenoise.so', 'OpenImageDenoise.dll', 'libOpenImageDenoise.dylib',
             'libOpenImageDenoise3.so', 'OpenImageDenoise3.dll')
    paths = [os.path.join(lib_dir, name) for name in names if os.path.isfile(os.path.join(lib_dir, name))]
    if len(paths) != 1:
      raise ValueError(f'Expected one OIDN library in {lib_dir}')
    self.lib = lib = C.CDLL(paths[0])
    p, s, z, f = C.c_void_p, C.c_char_p, C.c_size_t, C.c_float
    for name, res, args in [
        ('NewDevice', p, [C.c_int]), ('CommitDevice', None, [p]), ('ReleaseDevice', None, [p]),
        ('GetDeviceError', C.c_int, [p, C.POINTER(s)]), ('NewBuffer', p, [p, z]), ('ReleaseBuffer', None, [p]),
        ('WriteBuffer', None, [p, z, z, p]), ('ReadBuffer', None, [p, z, z, p]),
        ('SetSharedFilterData', None, [p, s, p, z]),
        ('NewFilter', p, [p, s]), ('ReleaseFilter', None, [p]), ('CommitFilter', None, [p]), ('ExecuteFilter', None, [p]),
        ('SetFilterImage', None, [p, s, p, C.c_int, z, z, z, z, z]), ('SetFilterFloat', None, [p, s, f]),
        ('SetFilterFloat2', None, [p, s, f, f]), ('SetFilterBool', None, [p, s, C.c_bool])]:
      fn = getattr(lib, 'oidn' + name); fn.restype = res; fn.argtypes = args
      setattr(self, name, fn)
    self.device = self.NewDevice(self.device_type())
    self.CommitDevice(self.device)
    self.check()

  def device_type(self):
    for line in open(os.path.join(ROOT, 'include', 'OpenImageDenoise', 'oidn.h')):
      if 'OIDN_DEVICE_TYPE_VULKAN' in line:
        return int(line.split('=')[1].split(',')[0].split('//')[0])

  def check(self):
    message = C.c_char_p()
    if self.GetDeviceError(self.device, C.byref(message)) != 0:
      sys.exit('Error: ' + message.value.decode())

class LibraryFilter:
  def __init__(self, oidn, temporal, weights=None):
    self.oidn = oidn
    self.temporal = temporal
    if weights is not None:
      with open(weights, 'rb') as f:
        self.weights = f.read() # shared until the filter is released
      if not self.weights:
        raise ValueError(f'Empty weights file {weights}')
    self.filter = oidn.NewFilter(oidn.device, b'RTViewportTemporalDenoiseUpscale' if temporal else b'RTViewportSpatialDenoise')
    oidn.check()
    self.buffers = {}
    if weights is not None:
      oidn.SetSharedFilterData(self.filter, b'weights', self.weights, len(self.weights))
      oidn.check()

  def set_image(self, name, image):
    o = self.oidn
    if name not in self.buffers:
      self.buffers[name] = o.NewBuffer(o.device, image.nbytes)
      H, W, ch = image.shape
      kind = 'h' if image.dtype == np.float16 else 'f'
      o.SetFilterImage(self.filter, name.encode(), self.buffers[name], FORMATS[(kind, ch)], W, H, 0, 0, 0)
    o.WriteBuffer(self.buffers[name], 0, image.nbytes, image.ctypes.data)

  # near: if set, the filter gets inverted hardware depth with this near and an infinite far plane
  def __call__(self, frame, output_size, jitter, exposure, dtype=np.float32, near=None):
    if near is not None:
      frame = dict(frame, z=near / np.maximum(frame['z'], near))
      for name, value in ((b'hwDepth', True), (b'invertedDepth', True)):
        self.oidn.SetFilterBool(self.filter, name, value)
      self.oidn.SetFilterFloat(self.filter, b'cameraNear', near)
      self.oidn.SetFilterFloat(self.filter, b'cameraFar', math.inf)
    names = {'col': 'color', 'alb': 'diffuseAlbedo', 'salb': 'specularAlbedo', 'nrm': 'normal', 'rgh': 'roughness',
             'z': 'depth', 'mvzb': 'motion'} if self.temporal else {'col': 'color', 'alb': 'albedo', 'nrm': 'normal'}
    for k, name in names.items():
      self.set_image(name, frame[k].astype(np.float32 if k in ('z', 'mvzb') else dtype))
    out = np.zeros((*output_size, 3), dtype=dtype)
    self.set_image('output', out)
    if self.temporal:
      self.oidn.SetFilterFloat2(self.filter, b'jitterOffset', *jitter)
    if exposure is not None:
      self.oidn.SetFilterFloat(self.filter, b'exposure', exposure)
    self.oidn.CommitFilter(self.filter); self.oidn.check()
    self.oidn.ExecuteFilter(self.filter); self.oidn.check()
    self.oidn.ReadBuffer(self.buffers['output'], 0, out.nbytes, out.ctypes.data)
    self.oidn.check()
    return out.astype(np.float32)

  def release(self):
    self.oidn.ReleaseFilter(self.filter)
    for b in self.buffers.values():
      self.oidn.ReleaseBuffer(b)

## -------------------------------------------------------------------------------------------------
## Reference
## -------------------------------------------------------------------------------------------------

# Quantizes in the units of the runtime, in which the steps are 1, keeping FP64
def lsq_forward(self, x):
  return (torch.round(x / self.step_size).clamp(self.quant_min, self.quant_max)) * self.step_size

def block_forward(self, x):
  x = out = self.spat_quant(F.relu(self.spat_conv(x)))
  if self.expd_conv is not None:
    out = self.expd_quant(F.relu(self.expd_conv(out)))
    if self.proj_conv is not None:
      out = self.proj_quant(F.relu(self.proj_conv(out) + x * self.residual_scale))
  if self.fe_conv is None:
    return out
  # The exported scale includes the step size of the feature quantizer
  fe = F.pixel_shuffle(self.fe_quant(self.fe_conv(out) * self.fe_quant.step_size), 2)
  return fe if self.expd_conv is not None and self.proj_conv is None else (out, fe)

class ReferenceFilter:
  def __init__(self, temporal, device, weights=None):
    LSQ.forward = lsq_forward
    ConvBlock.forward = block_forward
    self.temporal, self.device = temporal, device
    name = 'rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza' if temporal else 'rtvsd_col_alb_nrm_i8.tza'
    reader = tza.Reader(weights if weights is not None else os.path.join(ROOT, 'weights', name))
    index = reader.get_indices()
    load = lambda n: torch.as_tensor(np.array(reader[index[n]][0])).double()

    aovs = {'col', 'dalb', 'salb', 'nrm', 'rgh', 'z', 'mvzb'} if temporal else {'col', 'alb', 'nrm'}
    self.model = KPUNet(aovs, pu_norm_forward, num_timesteps=2 if temporal else 1, inference_only=True)
    if temporal:
      self.model.accum_scale = load('accum_scale').item()

    net = self.model.feature_extract
    net.double()
    with torch.no_grad():
      for m in net.modules():
        if isinstance(m, LSQ) and m.channel_dim is None:
          m.step_size.fill_(1.)
        if isinstance(m, DecayedLayerNorm):
          m.norm_weight.fill_(0.)
      for block_name, block in net.named_children():
        for conv_name, conv in block.named_children():
          key = block_name + '.' + conv_name
          if key + '.weight' not in index:
            continue
          weight, bias = load(key + '.weight'), load(key + '.bias')
          if weights is None:
            assert conv.weight.shape == weight.shape, key
          else:
            # External weights may change channel counts while keeping the kernel dimensions.
            if weight.ndim != 4 or weight.shape[2:] != conv.weight.shape[2:] or bias.shape != weight.shape[:1]:
              raise ValueError(f'Invalid weight or bias shape for {key}')
            conv.out_channels, conv.in_channels = weight.shape[:2]
          if isinstance(conv, QConv2d):
            scale = load(key + '.scale').reshape(-1, 1, 1, 1)
            if len(scale) != conv.out_channels:
              raise ValueError(f'Invalid scale shape for {key}')
            conv.weight_quantizer.step_size.data = scale
            weight = weight * scale
          conv.weight.data = weight
          conv.bias.data = bias
          if key + '.residual_scale' in index:
            block.residual_scale = load(key + '.residual_scale').item()
    net.embed.norm_a = net.embed.norm_b = torch.nn.Identity() # folded into the weights
    self.model.to(device).eval()
    net.register_forward_pre_hook(lambda m, x: (x[0].double(),))
    net.register_forward_hook(lambda m, x, y: [v.float() for v in y])
    self.history = None

  def __call__(self, frame, output_size, jitter, exposure):
    record = {}
    for k, v in frame.items():
      v = torch.as_tensor(np.array(v), device=self.device).permute(2, 0, 1)[None]
      if k == 'z':
        v = torch.where((v > 0) & torch.isfinite(v), v, torch.finfo(torch.float32).max)
      if k == 'nrm':
        v = v.clamp(-1, 1) * 0.5 + 0.5 # the data loader of the training does this, see dataset.py
      record[k] = v
    if self.temporal:
      record['dalb'] = record.pop('alb')
      record['jitter_offset'] = torch.tensor(jitter, dtype=torch.float32, device=self.device).reshape(1, 2, 1, 1)
    exposure = torch.tensor(exposure, dtype=torch.float32, device=self.device)
    with torch.no_grad():
      if self.temporal:
        if self.history is None:
          self.history = self.model.get_initial_history(record, output_size)
        out, self.history = self.model(record, self.history, output_size=output_size,
                                       padded_output_size=self.model.get_padded_size(output_size), exposure=exposure)
      else:
        out = self.model(record, padded_output_size=self.model.get_padded_size(output_size), exposure=exposure)
    return out['col'].clamp(min=0)[0].permute(1, 2, 0).float().cpu().numpy()

## -------------------------------------------------------------------------------------------------

def tonemap(x):
  return np.clip(x / (1 + x), 0, 1) ** (1 / 2.2)

def psnr(a, b):
  return -10 * math.log10(max(np.mean((tonemap(a) - tonemap(b)) ** 2), 1e-20))

def main():
  parser = argparse.ArgumentParser(description='Compares the library with the PyTorch reference')
  parser.add_argument('--lib-dir', required=True)
  parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', help='of PyTorch')
  parser.add_argument('--temporal-weights', help='TZA file for both implementations of the temporal filter')
  parser.add_argument('--frames', type=int, default=8)
  parser.add_argument('--save', help='directory for PNG images')
  parser.add_argument('--min-psnr', type=float, default=55., help='required agreement in dB')
  parser.add_argument('--cases', help='indices of the cases to run, e.g. 0,3,5 (default: all)')
  parser.add_argument('--cache', help='directory to keep the rendered frames in, which take most of the time')
  args = parser.parse_args()

  def render_cached(*key, **kwargs):
    if not args.cache:
      return render(*key, **kwargs)
    os.makedirs(args.cache, exist_ok=True)
    path = os.path.join(args.cache, '_'.join(str(k) for k in (*key, *kwargs.values())).replace(' ', '') + '.npz')
    if not os.path.exists(path):
      tmp = f'{path[:-4]}.{os.getpid()}.npz' # other instances may be running
      np.savez(tmp, **render(*key, **kwargs))
      os.replace(tmp, path)
    with np.load(path) as f:
      return dict(f)

  oidn = Oidn(args.lib_dir)
  failed = False
  f32, f16 = np.float32, np.float16
  cases = [(False, 640, 360, 1., f32, None), (False, 333, 187, 1., f32, None), (False, 640, 360, 1., f16, None),
           (True, 640, 360, 1., f32, None), (True, 427, 240, 1.5, f32, None), (True, 320, 180, 2., f32, None),
           (True, 213, 121, 3., f32, None), (True, 320, 180, 2., f16, None), (True, 320, 180, 2., f32, 0.1)]
  if args.cases:
    cases = [cases[int(i)] for i in args.cases.split(',')]
  for temporal, W, H, upscale, dtype, near in cases:
    OW, OH = int(W * upscale), int(H * upscale)
    weights = args.temporal_weights if temporal else None
    lib = LibraryFilter(oidn, temporal, weights)
    ref = ReferenceFilter(temporal, args.device, weights)
    prev_exposure = None
    for t in range(args.frames if temporal else 1):
      jitter = (halton(t + 1, 2) - 0.5, halton(t + 1, 3) - 0.5) if temporal else (0., 0.)
      frame = render_cached(t, W, H, jitter, spp=1)
      jitter = (-jitter[0], -jitter[1]) # the offset is that of the pixel centers from the samples
      a = lib(frame, (OH, OW), jitter, None, dtype, near) # autoexposure
      exposure = autoexposure(torch.as_tensor(frame['col']).permute(2, 0, 1), prev_exposure)
      prev_exposure = exposure = smooth_autoexposure(exposure, prev_exposure) if temporal else exposure
      b = ref(frame, (OH, OW), jitter, exposure)
    clean = render_cached(t, OW, OH)['col']
    agreement = psnr(a, b)
    max_diff = np.abs(tonemap(a) - tonemap(b)).max()
    ok = agreement >= args.min_psnr
    failed |= not ok
    variant = ('half' if dtype == f16 else 'float') + (', hwDepth' if near else '')
    print(f'{"temporal" if temporal else "spatial "} {W}x{H} -> {OW}x{OH} ({variant}): library vs reference {agreement:.1f} dB '
          f'(max {max_diff:.4f}); vs clean: library {psnr(a, clean):.2f}, reference {psnr(b, clean):.2f} dB'
          f' {"" if ok else "FAILED"}', flush=True)
    if args.save:
      from PIL import Image
      os.makedirs(args.save, exist_ok=True)
      name = f'{"temporal" if temporal else "spatial"}_{W}x{H}_{OW}x{OH}_{variant.replace(", ", "_")}'
      up = np.array(Image.fromarray((tonemap(frame['col']) * 255).astype(np.uint8)).resize((OW, OH), 0))
      row = np.concatenate([up] + [(tonemap(i) * 255 + 0.5).astype(np.uint8) for i in (a, b, clean)], 1)
      Image.fromarray(row).save(os.path.join(args.save, name + '.png'))
    lib.release()
  sys.exit(1 if failed else 0)

if __name__ == '__main__':
  main()
