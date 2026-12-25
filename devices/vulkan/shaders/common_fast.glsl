// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0 AND MIT

// Additions to common.glsl: vector loads where the alignment allows them, and vectorized decoding of the
// logits

#include "common.glsl"

layout(buffer_reference, std430, buffer_reference_align = 8)  buffer Pairs { uvec2 d[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Quads { uvec4 d[]; };

// Returns the bits which are set in the misaligned addresses of the pixels
uint imageMisalign(Image im) { return (im.ptr.x | im.offset | im.hStride | im.wStride) & 15u; }

uint pixelOffset(Image im, int h, int w)
{
  return im.offset + uint(h) * im.hStride + uint(w) * im.wStride;
}

#if !defined(TEXTURE)

  // Same result as loadBuffer(), without branches if flags and misalign are constants
  vec4 loadPixel(uvec2 ptr, uint offset, uint flags, uint misalign)
  {
    const int C = int(flags & 7u);
    const uint i = offset >> 2;
    Words p = Words(ptr);
    if ((flags & IMAGE_HALF) != 0u)
    {
      uvec2 v = uvec2(0u);
      if (C > 2 && (misalign & 7u) == 0u)
        v = Pairs(ptr).d[offset >> 3];
      else
      {
        const bool odd = (misalign & 2u) != 0u && (offset & 2u) != 0u;
        v.x = p.d[i];
        if (C > 2 || (C == 2 && odd))
          v.y = p.d[i + 1u];
        if (odd)
        {
          uint next = 0u;
          if (C > 3)
            next = p.d[i + 2u];
          v = (v >> 16) | (uvec2(v.y, next) << 16);
        }
      }
      if (C < 2) v.x &= 0xffffu;
      if (C < 3) v.y = 0u;
      if (C == 3) v.y &= 0xffffu;
      return unpackHalf4(v);
    }
    else
    {
      uvec4 v = uvec4(0u);
      if (C == 4 && (misalign & 15u) == 0u)
        v = Quads(ptr).d[offset >> 4];
      else if (C > 1 && (misalign & 7u) == 0u)
      {
        v.xy = Pairs(ptr).d[offset >> 3];
        if (C == 3) v.z  = p.d[i + 2u];
        if (C > 3)  v.zw = Pairs(ptr).d[(offset >> 3) + 1u];
      }
      else
      {
        v.x = p.d[i];
        if (C > 1) v.y = p.d[i + 1u];
        if (C > 2) v.z = p.d[i + 2u];
        if (C > 3) v.w = p.d[i + 3u];
      }
      if (C < 4) v.w = 0u;
      return uintBitsToFloat(v);
    }
  }

  vec4 loadBufferFast(Image im, int h, int w)
  {
    return loadPixel(im.ptr, pixelOffset(im, h, w), im.flags, imageMisalign(im));
  }

  #define LOAD_FAST(im, tex, h, w) loadBufferFast(im, h, w)

#else

  #define LOAD_FAST(im, tex, h, w) LOAD_IMAGE(im, tex, h, w)

#endif

#define LOAD_FAST3(im, tex, h, w) toRGB(LOAD_FAST(im, tex, h, w), imageC(im))

// Same as clamp(nanToZero(v), 0.0, maxValue): the bits of the negative numbers and of the NaNs are larger than
// those of infinity
vec4 sanitizePositive(vec4 v, float maxValue)
{
  uvec4 u = floatBitsToUint(v);
  u = mix(u, uvec4(0u), greaterThan(u, uvec4(0x7f800000u)));
  return uintBitsToFloat(min(u, uvec4(floatBitsToUint(maxValue))));
}
vec3 sanitizePositive(vec3 v, float maxValue)
{
  uvec3 u = floatBitsToUint(v);
  u = mix(u, uvec3(0u), greaterThan(u, uvec3(0x7f800000u)));
  return uintBitsToFloat(min(u, uvec3(floatBitsToUint(maxValue))));
}

// Same as e3m4ToFloat4(): the code is moved to the exponent and mantissa of a float. The subnormal codes
// get the exponent below that of the code 16, so they are 0.25 + v / 2.
vec4 decodeE3M4(uint codes)
{
  const uvec4 s = uvec4(codes << 24, codes << 16, codes << 8, codes);
  const uvec4 m = (s >> 5) & 0x03f80000u;
  const vec4 a = uintBitsToFloat(m + 0x3e800000u);
  const vec4 v = mix(a, a * 2.0 - 0.5, lessThan(m, uvec4(0x00800000u)));
  return uintBitsToFloat(floatBitsToUint(v) | (s & 0x80000000u));
}
