# Intel® Open Image Denoise weights

This repository contains trained neural network weights used by filters in Intel
Open Image Denoise (released under the [Apache 2.0
license](http://www.apache.org/licenses/LICENSE-2.0)), stored in a custom binary
format. See the [main source
repository](https://github.com/OpenImageDenoise/oidn) for code that parses and
uses these weights.

## Temporal viewport models

| Model | TZA file | Origin |
|---|---|---|
| Full | `rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza` | Original default temporal model |
| Y05 | `rtvtdu_col_dsalb_nrm_rgh_z_mvzb_y05_i8.tza` | Channel and tap pruning with offline calibration |
| OIDN3 Pruned | `rtvtdu_col_dsalb_nrm_rgh_z_mvzb_game_i8.tza` | Structured pruning and fine-tuning |
| Lite | `rtvtdu_col_dsalb_nrm_rgh_z_mvzb_lite_i8.tza` | Earlier reduced expansion model |

The three smaller models derive from Full. All use the same temporal inputs and output dimensions.
OIDN3 Pruned retains 32 convolutions and uses 35,297.5 convolution MACs per output pixel, down from 118,829.5.
The [offline converter](../devices/vulkan/tests/make_game_weights.py) reproduces Y05 with its external
calibration data. OIDN3 Pruned used recurrent quantization-aware fine-tuning (C5glass, step 2000).
Its training data is separate.

Use `--weights` with the benchmark or bind a file [before filter commit](../doc/vulkan.md#full-resolution-game-models).
The CMake option `OIDN_FILTER_RT_GAME=ON` embeds OIDN3 Pruned. Earlier development builds used the same game filename
for Y05. Check these SHA-256 digests when updating an existing installation.

```text
8ba517693123a81b0cf33bb5c2c243c557b3bcbbe86a145a22ca83f00764b52e  rtvtdu_col_dsalb_nrm_rgh_z_mvzb_game_i8.tza
1566ad1d56e8518d9b8d163b351b01d2bac2459479afe9b07491e7abf079a555  rtvtdu_col_dsalb_nrm_rgh_z_mvzb_y05_i8.tza
```
