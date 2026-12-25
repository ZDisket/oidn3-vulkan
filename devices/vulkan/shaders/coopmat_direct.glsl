// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0 AND MIT

// Direct access to the elements of cooperative matrices, for subgroups of 32 invocations.
//
// Which elements of a matrix an invocation has is up to the driver. The kernels which include this file rely on the
// following layout, which the driver of NVIDIA has. VulkanEngine::isCoopMatDirect() checks it with
// coopmat_probe.comp, which includes this file too, and without it the other kernels are used.
//
// With c = invocation % 4 and r = invocation / 4, the elements 0 .. 7 of a 16 x 16 matrix (FP16 with the use A, Int32
// and FP32 accumulators) are at [row][column]:
//   [r][2c], [r][2c + 1], [r][2c + 8], [r][2c + 9], and the same in the row r + 8
// The matrices with the use B are transposed, and an element of 32 bits consists of 4 rows of Int8 or 2 rows of FP16.
//
// The host orders the output channels so that the 4 elements of a row are the channels 4c .. 4c + 3 of the 16
// (see getMatrixColumn() in vulkan_ops.cpp), i.e. an invocation has whole words of the output.

#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require

// Loads a matrix of 32 input x 16 output channels of Int8 weights. Each invocation loads its elements, which are
// contiguous in memory. The offset is in vectors of 4 words.
#define LOAD_WEIGHTS(b, ptr, offset) \
{ \
  const uvec4 words = Words4(ptr).d[(offset) + gl_SubgroupInvocationID]; \
  SET_WEIGHTS(b, words) \
}

// Sets such a matrix from the loaded words. The parameter must not have the name of a component.
#define SET_WEIGHTS(b, words) \
{ \
  const i8vec4 w0 = unpack8(int(words.x)), w1 = unpack8(int(words.y)); \
  const i8vec4 w2 = unpack8(int(words.z)), w3 = unpack8(int(words.w)); \
  b[0]  = w0[0]; b[1]  = w0[1]; b[2]  = w0[2]; b[3]  = w0[3]; \
  b[4]  = w1[0]; b[5]  = w1[1]; b[6]  = w1[2]; b[7]  = w1[3]; \
  b[8]  = w2[0]; b[9]  = w2[1]; b[10] = w2[2]; b[11] = w2[3]; \
  b[12] = w3[0]; b[13] = w3[1]; b[14] = w3[2]; b[15] = w3[3]; \
}

#define ActMat    coopmat<int8_t,  gl_ScopeSubgroup, 16, 32, gl_MatrixUseA>
#define WeightMat coopmat<int8_t,  gl_ScopeSubgroup, 32, 16, gl_MatrixUseB>
#define AccumMat  coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

#if defined(FLOAT16)
  #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

  // Loads a matrix of 16 input x 16 output channels of FP16 weights, as above
  #define LOAD_HALF_WEIGHTS(b, ptr, offset) \
  { \
    const uvec4 w = Words4(ptr).d[(offset) + gl_SubgroupInvocationID]; \
    const f16vec2 w0 = unpackFloat2x16(w.x), w1 = unpackFloat2x16(w.y), w2 = unpackFloat2x16(w.z), \
                  w3 = unpackFloat2x16(w.w); \
    b[0] = w0[0]; b[1] = w0[1]; b[2] = w1[0]; b[3] = w1[1]; \
    b[4] = w2[0]; b[5] = w2[1]; b[6] = w3[0]; b[7] = w3[1]; \
  }

  #define HalfInputMat  coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
  #define HalfWeightMat coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
  #define HalfAccumMat  coopmat<float,     gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#endif
