# Licenses

This repository contains work under two licenses.

**Intel Open Image Denoise: Apache License 2.0** ([LICENSE.txt](LICENSE.txt)). This is most of the repository, including
the network weights in `weights/`. It was imported from https://github.com/RenderKit/oidn, branch `oidn3`, commit `b5a6e46`,
in the first commit.

**The Vulkan additions: MIT** ([LICENSE-MIT](LICENSE-MIT)). The files in `devices/vulkan/`,
`include/OpenImageDenoise/oidn_vulkan.h`, `README.md`, `doc/vulkan.md` and `doc/vulkan-performance.md` are new. The backend and
its shaders implement the same operations as Intel's SYCL backend and use its interfaces, so parts of them derive from Intel's
code and stay under Apache 2.0 too. Their headers therefore say `Apache-2.0 AND MIT`: follow both licenses when you use them.

`external/vulkan/` contains the Vulkan headers of the Khronos Group, under the licenses named in the files.
Other third-party code is listed in `third-party-programs*.txt`.

## Changes to Intel's files

- `CMakeLists.txt`, `apps/CMakeLists.txt`, `cmake/oidn_platform.cmake`: the Vulkan device, MinGW; Vulkan is on and SYCL off by default
- `common/platform.h`, `core/module.cpp`: MinGW, and loading beside an OIDN 2 in the same process
- `core/kpunet_filter.cpp`, `core/input_embed.h`: the inputs are set before the operations are finalized, so that the kernels can be
  compiled at the commit
- `CHANGELOG.md`, `doc/api.md`, `doc/api_draft.md`, `doc/compilation.md`, `doc/overview.md`: documentation of the Vulkan device
- `README.md` was renamed to `README-oidn.md`
- added `weights/rtvtdu_col_dsalb_nrm_rgh_z_mvzb_lite_i8.tza`, which is derived from Intel's weights (Apache 2.0)
- left out: `.github`; the submodule `weights` was replaced by its files

The second commit shows all of these changes.
