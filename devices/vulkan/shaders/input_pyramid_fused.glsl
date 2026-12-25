// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0

// Fine levels of the temporal input pyramid in a 6x16 decoder tile.
// See input_pyramid.comp for the standalone path and input_pyramid_coarse.comp for the remaining levels.

ivec2 pyrGetSize(uint v) { return ivec2(v & 0xffffu, v >> 16); }
ivec2 pyrGetColorPixel(ivec2 p, PyrParams PP)
{
  return ivec2(floor((vec2(p) + 0.5) * PP.invScale + PP.jitter));
}
float pyrPoolSum(vec2 a, vec2 b) { return ((a.x + a.y) + b.x) + b.y; }
uint pyrPackH(vec2 v) { return FAST_PACK_HALF ? packHalf2x16(v) : packHalf(v); }
uvec2 pyrPackH4(vec4 v) { return FAST_PACK_HALF ? uvec2(packHalf2x16(v.xy), packHalf2x16(v.zw)) : packHalf4(v); }

vec4 pyrLoadColor(Image im, int h, int w)
{
#if defined(TEXTURE)
  return sanitizePositive(LOAD_FAST(im, colorTex, h, w), HLF_MAX);
#else
  vec4 v;
  if (PYR_COLOR_FMT == 1u)
  {
    v = unpackHalf4(Pairs(im.ptr).d[pixelOffset(im, h, w) >> 3]);
    if (PYR_C < 4)
      v.w = 0.0;
  }
  else if (PYR_COLOR_FMT == 2u)
  {
    const uint i = pixelOffset(im, h, w) >> 2;
    Words p = Words(im.ptr);
    v = vec4(uintBitsToFloat(uvec3(p.d[i], p.d[i + 1u], p.d[i + 2u])), 0.0);
  }
  else if (PYR_COLOR_FMT == 3u)
  {
    v = uintBitsToFloat(Quads(im.ptr).d[pixelOffset(im, h, w) >> 4]);
    if (PYR_C < 4)
      v.w = 0.0;
  }
  else
    v = loadBufferFast(im, h, w);
  return sanitizePositive(v, HLF_MAX);
#endif
}

// The fused pyramid reads the raw features of group B from localB and reuses localA for pooling.
// localA layout (reused after convFeatA):
//   [0 .. 1049]:    color cache (up to 525 pixels x 2 uvec2 = vec4)
//   [1056 .. 1439]: local0 (192 pairs x PYR_C uints)
//   [1440 .. 1535]: local1 (48 pairs x PYR_C uints)
void runFusedPyramid(int id, ivec2 tileBegin)
{
  PyrParams PP = PyrParams(uvec2(P.featB));
  const ivec2 blockBegin = tileBegin * 2;
  const ivec2 imageMax = pyrGetSize(PP.imageSize);
  const ivec2 colorMax = pyrGetSize(PP.colorSize);
  const ivec2 tileSz = pyrGetSize(PP.tileSize) * 32;
  const int rows0 = min(TH * 2, tileSz.y - blockBegin.y);
  if (blockBegin.x > imageMax.x || blockBegin.y > imageMax.y)
    return;

  // 1. Fill color cache in localA[0..]
  const ivec2 first = min(blockBegin, imageMax);
  const ivec2 last  = min(blockBegin + ivec2(TW * 2, rows0) - 1, imageMax);
  const ivec2 cBegin = clamp(pyrGetColorPixel(first, PP) - 1, ivec2(0), colorMax);
  const ivec2 cEnd   = clamp(pyrGetColorPixel(last,  PP) + 1, ivec2(0), colorMax);
  const ivec2 cSize  = cEnd - cBegin + 1;
  const int cTotal = cSize.x * cSize.y;
  for (int i = id; i < cTotal; i += int(gl_WorkGroupSize.x))
  {
    const int cy = i / cSize.x;
    const vec4 v = pyrLoadColor(PP.color, cBegin.y + cy, cBegin.x + i - cy * cSize.x);
    localA[i * 2]     = floatBitsToUint(v.xy);
    localA[i * 2 + 1] = floatBitsToUint(v.zw);
  }
  barrier();

  // 2. Level 0: up to 16 * (TH*2) pairs (1 pair per thread)
  const int BW = TW;
  const int L0_OFF = 1056;
  const int L1_OFF = 1440;
  if (id < rows0 * BW)
  {
    const int r = id / BW, x = id % BW;
    const ivec2 q = blockBegin + ivec2(x * 2, r);
    if (q.x <= imageMax.x && q.y <= imageMax.y)
    {
      const int px = (r >> 1) * TW + x;
      const int s0 = (r & 1) * 16;
      const bool hasSecond = q.x < imageMax.x;
      uvec4 codes[2];
      [[unroll]] for (int w = 0; w < 4; ++w)
      {
        const int f = FEAT_SPLIT + w * 4;
        const uvec4 raw = uvec4(loadRawFeat(px, f), loadRawFeat(px, f + 1),
                                loadRawFeat(px, f + 2), loadRawFeat(px, f + 3));
        const uvec4 b0 = (raw >> s0) & 0xffu;
        const uvec4 b1 = (raw >> (s0 + 8)) & 0xffu;
        codes[0][w] = b0.x | (b0.y << 8) | (b0.z << 16) | (b0.w << 24);
        codes[1][w] = hasSecond ? (b1.x | (b1.y << 8) | (b1.z << 16) | (b1.w << 24)) : codes[0][w];
      }

      const int pitch = tileSz.x, H = tileSz.y;
      const ivec2 p[2] = ivec2[2](q, hasSecond ? q + ivec2(1, 0) : q);
      const int iPrev = q.y * pitch + q.x;
      uvec4 prevWords = uvec4(0u);
      [[unroll]] for (int c = 0; c < PYR_C; ++c)
        prevWords[c] = PP.warpedPrevOutput.d[(c * H * pitch + iPrev) >> 1];

      const vec4 logits1[2] = vec4[2](decodeE3M4(codes[0].y), decodeE3M4(codes[1].y));
      const vec2 histGate = 1.0 / (1.0 + exp(-vec2(logits1[0].y, logits1[1].y)));

      {
        const uvec4 prev = Quads(uvec2(PP.warpedPrevHidden)).d[iPrev >> 1];
        const vec2 weight = 1.0 / (1.0 + exp(-vec2(logits1[0].x, logits1[1].x))) * histGate * PP.accumScale;
        const vec4 h0 = sigmoid(decodeE3M4(codes[0].x));
        const vec4 h1 = sigmoid(decodeE3M4(codes[1].x));
        const uvec2 v0 = pyrPackH4(fma(vec4(weight.x), unpackHalf4(prev.xy) - h0, h0));
        const uvec2 v1 = pyrPackH4(fma(vec4(weight.y), unpackHalf4(prev.zw) - h1, h1));
        if (hasSecond)
          Quads(uvec2(PP.historyHidden)).d[iPrev >> 1] = uvec4(v0, v1);
        else
          Pairs(uvec2(PP.historyHidden)).d[iPrev] = v0;
      }

      vec4 res[2];
      [[dont_unroll]] for (int j = 0; j < 2; ++j)
      {
        const vec4 logits2 = decodeE3M4(codes[j].z);
        const vec4 logits3 = decodeE3M4(codes[j].w);
        vec4 tapsA = vec4(logits1[j].zw, logits2.xy);
        vec4 tapsB = vec4(logits2.zw, logits3.xy);
        const vec4 m = max(tapsA, tapsB);
        const float maxLogit = max(max(max(m.x, m.y), max(m.z, m.w)), logits3.z);
        tapsA = exp(tapsA - maxLogit);
        tapsB = exp(tapsB - maxLogit);
        const float tapC = exp(logits3.z - maxLogit);
        const vec4 s = tapsA + tapsB;
        const float rcpSum = 1.0 / (((s.x + s.y) + (s.z + s.w)) + tapC);
        const float taps[9] = float[9](tapsA.x, tapsA.y, tapsA.z, tapsA.w,
                                       tapsB.x, tapsB.y, tapsB.z, tapsB.w, tapC);

        const ivec2 t = pyrGetColorPixel(p[j], PP);
        const ivec3 tx = clamp(t.x + ivec3(-1, 0, 1), ivec3(0), ivec3(colorMax.x));
        const ivec3 ty = clamp(t.y + ivec3(-1, 0, 1), ivec3(0), ivec3(colorMax.y));
        const ivec3 cx = tx - cBegin.x, cy = (ty - cBegin.y) * cSize.x;
        vec4 v = vec4(0.0);
        [[dont_unroll]] for (int kh = 0; kh < 3; ++kh)
          [[unroll]] for (int kw = 0; kw < 3; ++kw)
          {
            const int ci = (cy[kh] + cx[kw]) * 2;
            const vec4 col = vec4(uintBitsToFloat(localA[ci]), uintBitsToFloat(localA[ci + 1]));
            v = fma(col, vec4(taps[kh * 3 + kw]), v);
          }
        v *= rcpSum;

        const float histWeight = sigmoid(logits3.w) * histGate[j] * PP.accumScale;
        const uvec4 w = (p[j].x & 1) != 0 ? prevWords >> 16 : prevWords & 0xffffu;
        const vec4 prev = unpackHalf4(uvec2(w.x | (w.y << 16), w.z | (w.w << 16)));
        res[j] = fma(vec4(histWeight), prev - v, v);
      }

      [[unroll]] for (int c = 0; c < PYR_C; ++c)
      {
        const uint pv = pyrPackH(vec2(res[0][c], res[1][c]));
        const int idx = id * PYR_C + c;
        localA[L0_OFF + (idx >> 1)][idx & 1] = pv;
        PP.pyramid[0].d[((c * H + q.y) * pitch + q.x) >> 1] = pv;
      }
    }
  }
  if (blockBegin.x + TW * 2 - 1 > imageMax.x)
    return;
  barrier();

  // Pool complete groups of four rows. The coarse kernel handles the right and bottom edges.
  const int rows1 = rows0 >> 1, w1 = BW >> 1;
  if (id < rows1 * w1)
  {
    const int r = id / w1, x = id % w1;
    if (blockBegin.y + (r >> 1) * 4 + 3 <= imageMax.y)
    {
      const ivec2 sz1 = tileSz >> 1;
      const int pitch1 = (sz1.x + 31) & ~31;
      [[dont_unroll]] for (int c = 0; c < PYR_C; ++c)
      {
        const int i0 = ((2 * r) * BW + 2 * x) * PYR_C + c;
        const int j0 = i0 + BW * PYR_C;
        const uint a0 = localA[L0_OFF + (i0 >> 1)][i0 & 1];
        const uint a1 = localA[L0_OFF + ((i0 + PYR_C) >> 1)][(i0 + PYR_C) & 1];
        const uint b0 = localA[L0_OFF + (j0 >> 1)][j0 & 1];
        const uint b1 = localA[L0_OFF + ((j0 + PYR_C) >> 1)][(j0 + PYR_C) & 1];
        const vec2 sum = vec2(pyrPoolSum(unpackHalf(a0), unpackHalf(b0)),
                              pyrPoolSum(unpackHalf(a1), unpackHalf(b1)));
        const uint pv = pyrPackH(sum * 0.25);
        const int idx = id * PYR_C + c;
        localA[L1_OFF + (idx >> 1)][idx & 1] = pv;
        PP.pyramid[1].d[(c * sz1.y + (blockBegin.y >> 1) + r) * (pitch1 >> 1) + (blockBegin.x >> 2) + x] = pv;
      }
    }
  }
  barrier();

  const int rows2 = rows0 >> 2, w2 = BW >> 2;
  if (id < rows2 * w2)
  {
    const int r = id / w2, x = id % w2;
    if (blockBegin.y + r * 4 + 3 <= imageMax.y)
    {
      const ivec2 sz2 = tileSz >> 2;
      const int pitch2 = (sz2.x + 31) & ~31;
      [[dont_unroll]] for (int c = 0; c < PYR_C; ++c)
      {
        const int i0 = ((2 * r) * w1 + 2 * x) * PYR_C + c;
        const int j0 = i0 + w1 * PYR_C;
        const uint a0 = localA[L1_OFF + (i0 >> 1)][i0 & 1];
        const uint a1 = localA[L1_OFF + ((i0 + PYR_C) >> 1)][(i0 + PYR_C) & 1];
        const uint b0 = localA[L1_OFF + (j0 >> 1)][j0 & 1];
        const uint b1 = localA[L1_OFF + ((j0 + PYR_C) >> 1)][(j0 + PYR_C) & 1];
        const vec2 sum = vec2(pyrPoolSum(unpackHalf(a0), unpackHalf(b0)),
                              pyrPoolSum(unpackHalf(a1), unpackHalf(b1)));
        const uint pv = pyrPackH(sum * 0.25);
        PP.pyramid[2].d[(c * sz2.y + (blockBegin.y >> 2) + r) * (pitch2 >> 1) + (blockBegin.x >> 3) + x] = pv;
      }
    }
  }
}
