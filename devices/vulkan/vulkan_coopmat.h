// Copyright 2026 ZDisket
// Copyright 2026 Intel Corporation (the parts derived from Open Image Denoise)
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "vulkan_engine.h"

OIDN_NAMESPACE_BEGIN

  // Order of the weights for the kernels which access the elements of cooperative matrices directly.
  // See shaders/coopmat_direct.glsl for the layout of the elements and LOAD_WEIGHTS.

  // Returns the column of an output channel in a matrix of 16. The channels 4c .. 4c + 3 are in the columns
  // 2c, 2c + 1, 2c + 8, 2c + 9, which are those of an invocation.
  inline int getMatrixColumn(int o)
  {
    return o / 4 * 2 + o % 2 + o % 4 / 2 * 8;
  }

  // Returns the position of an Int8 weight in a matrix of 32 input x 16 output channels. The rows of the matrix are
  // in the order of the activations in shared memory: the words of the channels 4c and 16 + 4c alternate.
  inline int getMatrixWeightIndex(int i, int o)
  {
    const int row = (i % 16 / 4 * 2 + i / 16) * 4 + i % 4;
    const int column = getMatrixColumn(o);
    const int invocation = column % 8 * 4 + row % 16 / 4;
    return invocation * 16 + (row / 16 + column / 8 * 2) * 4 + row % 4;
  }

  // Returns the position of a FP16 weight in a matrix of 16 x 16
  inline int getMatrixHalfWeightIndex(int row, int column)
  {
    const int invocation = column % 8 * 4 + row % 8 / 2;
    return invocation * 8 + (row / 8 + column / 8 * 2) * 2 + row % 2;
  }

  // Runs shaders/coopmat_probe.comp, and returns whether the driver has the expected layout.
  // If fastPackHalf is non-null (for Int8 probe), also reports whether packHalf2x16 matches software RNE.
  bool probeCoopMatDirect(VulkanEngine* engine, bool isFloat16, bool* fastPackHalf = nullptr);

OIDN_NAMESPACE_END
