// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0 AND MIT

// Helpers shared by all kernels. The baseline kernels need no device feature besides
// bufferDeviceAddress: memory is accessed as 32-bit words only, and FP16 values and bytes are packed
// into and unpacked from these.

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_control_flow_attributes : require
#if defined(TEXTURE)
  #extension GL_EXT_samplerless_texture_functions : require
#endif

layout(buffer_reference, std430, buffer_reference_align = 4)  buffer Words  { uint  d[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  buffer Floats { float d[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Words4 { uvec4 d[]; };

const float FLT_MAX = 3.402823466e+38;
const float FLT_MIN = 1.175494351e-38;
const float HLF_MAX = 65504.0;

int clampIndex(int i, int size) { return clamp(i, 0, size - 1); }
int ceilDiv(int a, int b) { return (a + b - 1) / b; }

// isnan() may be optimized away under the default floating-point rules, the test of the bits cannot
bool isNaN(float v) { return (floatBitsToUint(v) & 0x7fffffffu) > 0x7f800000u; }
float nanToZero(float v) { return isNaN(v) ? 0.0 : v; }
vec2  nanToZero(vec2 v)  { return vec2(nanToZero(v.x), nanToZero(v.y)); }
vec3  nanToZero(vec3 v)  { return vec3(nanToZero(v.x), nanToZero(v.y), nanToZero(v.z)); }
vec4  nanToZero(vec4 v)  { return vec4(nanToZero(v.xy), nanToZero(v.zw)); }

// --------------------------------------------------------------------------------------------------
// FP16
// --------------------------------------------------------------------------------------------------

// Converts two floats to FP16, rounding to nearest even. The rounding of packHalf2x16 is up to the
// implementation, so it is done here on the bits.
uint packHalf(vec2 v)
{
  const uvec2 b = floatBitsToUint(v);
  const uvec2 a = b & 0x7fffffffu;
  const uvec2 t = a - 0x38000000u;
  const uvec2 normal    = min((t + 0x0fffu + ((t >> 13) & 1u)) >> 13, uvec2(0x7c00u));
  const uvec2 subnormal = uvec2(roundEven(min(abs(v), vec2(1.0)) * 16777216.0));
  const uvec2 h = mix(normal, subnormal, lessThan(a, uvec2(0x38800000u))) | ((b >> 16) & 0x8000u);
  return h.x | (h.y << 16);
}

uvec2 packHalf4(vec4 v) { return uvec2(packHalf(v.xy), packHalf(v.zw)); }

vec2 unpackHalf(uint v) { return unpackHalf2x16(v); }
vec4 unpackHalf4(uvec2 v) { return vec4(unpackHalf2x16(v.x), unpackHalf2x16(v.y)); }

// --------------------------------------------------------------------------------------------------
// E3M4: 8-bit floating-point codes (sign, 3 exponent and 4 mantissa bits) of the logits of the features
// --------------------------------------------------------------------------------------------------

// Returns the code of a value, rounded to nearest even and saturated
// The values to encode are in units of the smallest step (1/32), which the weights have folded into the
// scale of the convolution. The decoded ones are not.
uint floatToE3M4(float v)
{
  // In units of the smallest step, which the values below 32 (exponents 0 and 1) are multiples of.
  // The codes are ordered like the values, so rounding up to the next exponent just carries into it.
  const float u = min(abs(v), 1984.0);
  const uint s = uint(max(int(floatBitsToUint(u) >> 23) - 127 - 4, 0));
  const uint code = (s << 4) + uint(roundEven(u * uintBitsToFloat((127u - s) << 23)));
  return code | ((floatBitsToUint(v) >> 24) & 0x80u);
}

float e3m4ToFloat(uint code)
{
  const uint e = (code >> 4) & 7u;
  const uint m = code & 15u;
  const float v = float(e > 0u ? ((16u + m) << (e - 1u)) : m) * (1.0 / 32.0);
  return (code & 0x80u) != 0u ? -v : v;
}

vec4 e3m4ToFloat4(uint codes)
{
  return vec4(e3m4ToFloat(codes & 0xffu), e3m4ToFloat((codes >> 8) & 0xffu),
              e3m4ToFloat((codes >> 16) & 0xffu), e3m4ToFloat(codes >> 24));
}

float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }
vec4  sigmoid(vec4 x)  { return 1.0 / (1.0 + exp(-x)); }

vec4 softmax4(vec4 x)
{
  const vec4 e = exp(x - max(max(x.x, x.y), max(x.z, x.w)));
  return e / (e.x + e.y + e.z + e.w);
}

// --------------------------------------------------------------------------------------------------
// Images
// --------------------------------------------------------------------------------------------------

// See VulkanImage in vulkan_engine.h
struct Image
{
  uvec2 ptr;     // address of the first pixel rounded down to words; first pixel of a texture
  uint hStride;  // strides in bytes
  uint wStride;
  uint flags;    // number of channels, IMAGE_HALF; 0 if there is no image
  uint offset;   // byte offset of the first pixel from ptr
};

const uint IMAGE_HALF = 8u;

int imageC(Image im) { return int(im.flags & 7u); }

#if !defined(TEXTURE)

  // Returns the channels of a pixel, 0 for the missing ones
  vec4 loadBuffer(Image im, int h, int w)
  {
    const int C = imageC(im);
    const uint offset = im.offset + uint(h) * im.hStride + uint(w) * im.wStride;
    const uint i = offset >> 2;
    Words p = Words(im.ptr);
    vec4 v = vec4(0.0);
    if ((im.flags & IMAGE_HALF) != 0u)
    {
      if ((offset & 2u) == 0u)
      {
        v.xy = unpackHalf(p.d[i]);
        if (C > 2) v.zw = unpackHalf(p.d[i + 1u]);
      }
      else
      {
        v.x = unpackHalf(p.d[i]).y;
        if (C > 1) v.yz = unpackHalf(p.d[i + 1u]);
        if (C > 3) v.w  = unpackHalf(p.d[i + 2u]).x;
      }
      if (C < 2) v.y = 0.0;
      if (C < 3) v.z = 0.0;
      if (C < 4) v.w = 0.0;
    }
    else
    {
      v.x = uintBitsToFloat(p.d[i]);
      if (C > 1) v.y = uintBitsToFloat(p.d[i + 1u]);
      if (C > 2) v.z = uintBitsToFloat(p.d[i + 2u]);
      if (C > 3) v.w = uintBitsToFloat(p.d[i + 3u]);
    }
    return v;
  }

#if !defined(COOPMAT) // the atomics would need more features with the Vulkan memory model
  // Stores one FP16 value without touching the other half of its word, which another invocation may
  // be storing
  void storeHalf(Words p, uint offset, uint h)
  {
    const uint shift = (offset & 2u) * 8u;
    atomicAnd(p.d[offset >> 2], ~(0xffffu << shift));
    atomicOr(p.d[offset >> 2], h << shift);
  }

  // Stores the channels of a pixel from FP16 values
  void storeBuffer(Image im, int h, int w, uvec2 v)
  {
    const int C = imageC(im);
    uint offset = im.offset + uint(h) * im.hStride + uint(w) * im.wStride;
    Words p = Words(im.ptr);
    if ((im.flags & IMAGE_HALF) != 0u)
    {
      if ((offset & 2u) == 0u && (C & 1) == 0)
      {
        p.d[offset >> 2] = v.x;
        if (C > 2) p.d[(offset >> 2) + 1u] = v.y;
      }
      else
      {
        for (int c = 0; c < C; ++c)
          storeHalf(p, offset + uint(c) * 2u, (v[c >> 1] >> ((c & 1) * 16)) & 0xffffu);
      }
    }
    else
    {
      const vec4 f = unpackHalf4(v);
      for (int c = 0; c < C; ++c)
        p.d[(offset >> 2) + uint(c)] = floatBitsToUint(f[c]);
    }
  }

#endif

  #define LOAD_IMAGE(im, tex, h, w) loadBuffer(im, h, w)

#else

  // Zeroes the channels which are not used
  vec4 maskChannels(vec4 v, int C)
  {
    return vec4(v.x, C > 1 ? v.y : 0.0, C > 2 ? v.z : 0.0, C > 3 ? v.w : 0.0);
  }

  #define LOAD_IMAGE(im, tex, h, w) \
    maskChannels(texelFetch(tex, ivec2(im.ptr) + ivec2(w, h), 0), imageC(im))

#endif

// Returns 3 channels: the last one is repeated if there are fewer, the 4th one is dropped
vec3 toRGB(vec4 v, int C) { return C >= 3 ? v.xyz : (C == 2 ? v.xyy : v.xxx); }

#define LOAD_IMAGE3(im, tex, h, w) toRGB(LOAD_IMAGE(im, tex, h, w), imageC(im))
