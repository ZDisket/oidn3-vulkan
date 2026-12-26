// Copyright 2018 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common/common.h"
#include <cstdint>
#include <fstream>
#include <limits>
#include <vector>

OIDN_NAMESPACE_BEGIN

  // The caller owns the shared weights until the filter is released.
  inline std::vector<char> loadWeights(const std::string& filename)
  {
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file)
      throw std::runtime_error("cannot open file: '" + filename + "'");

    const std::streamoff size = file.tellg();
    std::vector<char> weights;
    if (size <= 0 || std::uintmax_t(size) > weights.max_size() ||
        size > std::numeric_limits<std::streamsize>::max())
      throw std::runtime_error("invalid weights file size: '" + filename + "'");

    weights.resize(size_t(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(weights.data(), std::streamsize(size)))
      throw std::runtime_error("error reading from file: '" + filename + "'");
    return weights;
  }

OIDN_NAMESPACE_END
