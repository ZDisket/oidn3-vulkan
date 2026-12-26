## Copyright 2026 ZDisket
## Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
## SPDX-License-Identifier: Apache-2.0

"""NumPy and ctypes bindings for testing Vulkan filter output."""

import ctypes as C
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
FORMATS = {('f', 1): 1,   ('f', 2): 2,   ('f', 3): 3,   ('f', 4): 4,
           ('h', 1): 257, ('h', 2): 258, ('h', 3): 259, ('h', 4): 260}


class Oidn:
  def __init__(self, lib_dir, *, fast_mode=None, float16_input=None):
    names = ('libOpenImageDenoise.so', 'OpenImageDenoise.dll', 'libOpenImageDenoise.dylib',
             'libOpenImageDenoise3.so', 'OpenImageDenoise3.dll')
    paths = [os.path.join(lib_dir, name) for name in names if os.path.isfile(os.path.join(lib_dir, name))]
    if len(paths) != 1:
      raise ValueError(f'Expected one OIDN library in {lib_dir}')
    self.lib = lib = C.CDLL(os.path.abspath(paths[0]))
    p, s, z, f = C.c_void_p, C.c_char_p, C.c_size_t, C.c_float
    for name, res, args in [
        ('NewDevice', p, [C.c_int]), ('CommitDevice', None, [p]), ('ReleaseDevice', None, [p]),
        ('SetDeviceBool', None, [p, s, C.c_bool]), ('GetDeviceBool', C.c_bool, [p, s]),
        ('GetDeviceError', C.c_int, [p, C.POINTER(s)]), ('NewBuffer', p, [p, z]), ('ReleaseBuffer', None, [p]),
        ('WriteBuffer', None, [p, z, z, p]), ('ReadBuffer', None, [p, z, z, p]),
        ('SetSharedFilterData', None, [p, s, p, z]),
        ('NewFilter', p, [p, s]), ('ReleaseFilter', None, [p]),
        ('CommitFilter', None, [p]), ('ExecuteFilter', None, [p]),
        ('SetFilterImage', None, [p, s, p, C.c_int, z, z, z, z, z]), ('SetFilterFloat', None, [p, s, f]),
        ('SetFilterFloat2', None, [p, s, f, f]), ('SetFilterBool', None, [p, s, C.c_bool])]:
      fn = getattr(lib, 'oidn' + name)
      fn.restype = res
      fn.argtypes = args
      setattr(self, name, fn)
    self.device = self.NewDevice(self.device_type())
    if not self.device:
      self.check()
      raise ValueError('Failed to create a Vulkan device')
    try:
      options = [(b'vulkanFastMode', fast_mode), (b'vulkanFloat16Input', float16_input)]
      for name, value in options:
        if value is not None:
          self.SetDeviceBool(self.device, name, value)
          self.check()
      self.CommitDevice(self.device)
      self.check()
      for name, value in options:
        if value is not None:
          actual = self.GetDeviceBool(self.device, name)
          self.check()
          if actual != value:
            raise ValueError(f'{name.decode()} was overridden. Clear OIDN_VULKAN_* before running the comparison.')
    except BaseException:
      self.ReleaseDevice(self.device)
      raise

  def device_type(self):
    with open(os.path.join(ROOT, 'include', 'OpenImageDenoise', 'oidn.h')) as header:
      for line in header:
        if 'OIDN_DEVICE_TYPE_VULKAN' in line:
          return int(line.split('=')[1].split(',')[0].split('//')[0])
    raise ValueError('Missing Vulkan device type in oidn.h')

  def check(self):
    message = C.c_char_p()
    if self.GetDeviceError(self.device, C.byref(message)) != 0:
      sys.exit('Error: ' + (message.value or b'OIDN error').decode(errors='replace'))


class LibraryFilter:
  def __init__(self, oidn, temporal, weights=None):
    self.oidn = oidn
    self.temporal = temporal
    if weights is not None:
      with open(weights, 'rb') as f:
        self.weights = f.read() # shared until the filter is released
      if not self.weights:
        raise ValueError(f'Empty weights file {weights}')
    name = b'RTViewportTemporalDenoiseUpscale' if temporal else b'RTViewportSpatialDenoise'
    self.filter = oidn.NewFilter(oidn.device, name)
    self.buffers = {}
    try:
      oidn.check()
      if weights is not None:
        oidn.SetSharedFilterData(self.filter, b'weights', self.weights, len(self.weights))
        oidn.check()
    except BaseException:
      if self.filter:
        oidn.ReleaseFilter(self.filter)
      raise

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
