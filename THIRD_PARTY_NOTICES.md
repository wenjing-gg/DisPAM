# Third-Party Notices

## MONAI VISTA3D

`dispam/models/vista3d.py`

Copyright (c) MONAI Consortium
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Parts of the prompt encoder, mask decoder, and transformer were adapted from
[Segment Anything](https://github.com/facebookresearch/segment-anything).

## Primus and PrimusV2

`dispam/models/primusv2.py` and the bundled `dynamic_network_architectures/`
modules derive from MIC-DKFZ software.

Copyright (c) MIC-DKFZ and contributors. [Apache-2.0](LICENSE).

## U-RWKV

`dispam/models/urwkv.py` implements a U-RWKV segmentation student. The upstream U-RWKV repository declares the MIT License.

## SegMambaV2

`dispam/models/segmambav2.py` defines the SegMambaV2 student. Upstream research software terms apply.

## PAM

`dispam/pam_model/` contains the PAM network definition.

## timm

The following notices apply to the named files in `timm/layers/`.

- Hacked together by / Copyright 2020 Ross Wightman. `activations.py`, `activations_me.py`, `adaptive_avgmax_pool.py`, `cbam.py`, `classifier.py`, `cond_conv2d.py`, `conv2d_same.py`, `conv_bn_act.py`, `create_act.py`, `create_conv2d.py`, `create_norm_act.py`, `drop.py`, `evo_norm.py`, `helpers.py`, `median_pool.py`, `mixed_conv2d.py`, `mlp.py`, `padding.py`, `patch_embed.py`, `pool2d_same.py`, `selective_kernel.py`, `separable_conv.py`, `split_batchnorm.py`, `test_time_pool.py`

- Hacked together by / Copyright 2021 Ross Wightman. `attention_pool2d.py`, `bottleneck_attn.py`, `create_attn.py`, `filter_response_norm.py`, `gather_excite.py`, `global_context.py`, `halo_attn.py`, `lambda_layer.py`, `squeeze_excite.py`

- Hacked together by Chris Ha and Ross Wightman. `blur_pool.py`

- Copyright 2022 Ross Wightman. `create_norm.py`

- Hacked together by / Copyright 2022 Ross Wightman. `fast_norm.py`, `norm.py`, `norm_act.py`, `pos_embed.py`, `pos_embed_rel.py`, `pos_embed_sincos.py`

- Hacked together by / Copyright 2023 Ross Wightman. `grn.py`

- Copyright Shane Barratt, Apache 2.0 license. `interpolate.py`

- Hacked together by / copyright Ross Wightman, 2021.. `std_conv.py`


## ECA-Net

`timm/layers/eca.py` derives from [ECA-Net](https://github.com/BangguWu/ECANet). Chris Ha adapted its circular implementation for timm.

```text
MIT License

Copyright (c) 2019 BangguWu, Qilong Wang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
