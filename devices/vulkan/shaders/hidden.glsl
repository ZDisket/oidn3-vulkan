// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0

// The hidden state is a blend of sigmoid outputs in [0, 1]. Fast mode stores four channels in one word.
uvec2 packHiddenHalf(vec4 v)
{
  return FAST_PACK_HALF ? uvec2(packHalf2x16(v.xy), packHalf2x16(v.zw)) : packHalf4(v);
}

void updateHidden(uvec2 warped, uvec2 history, int i, bool hasSecond, vec2 weight, vec4 h0, vec4 h1)
{
  if (PACKED_HIDDEN)
  {
    const uvec2 prev = Pairs(warped).d[i >> 1];
    const uint v0 = packUnorm4x8(fma(vec4(weight.x), unpackUnorm4x8(prev.x) - h0, h0));
    const uint v1 = packUnorm4x8(fma(vec4(weight.y), unpackUnorm4x8(prev.y) - h1, h1));
    if (hasSecond)
      Pairs(history).d[i >> 1] = uvec2(v0, v1);
    else
      Words(history).d[i] = v0;
  }
  else
  {
    const uvec4 prev = Quads(warped).d[i >> 1];
    const uvec2 v0 = packHiddenHalf(fma(vec4(weight.x), unpackHalf4(prev.xy) - h0, h0));
    const uvec2 v1 = packHiddenHalf(fma(vec4(weight.y), unpackHalf4(prev.zw) - h1, h1));
    if (hasSecond)
      Quads(history).d[i >> 1] = uvec4(v0, v1);
    else
      Pairs(history).d[i] = v0;
  }
}
