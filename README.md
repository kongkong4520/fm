<div align="center">

# Flow Matching

[![arXiv](assets/arXiv-2412.06264-red.svg)](https://arxiv.org/abs/2412.06264)
[![CI](https://github.com/facebookresearch/flow_matching/actions/workflows/ci.yaml/badge.svg)](https://github.com/facebookresearch/flow_matching/actions/workflows/ci.yaml)
[![Coverage](https://github.com/facebookresearch/flow_matching/raw/refs/heads/gh-pages/coverage/coverage-badge.svg)](https://stunning-potato-4k4z71e.pages.github.io/coverage/)
[![License: CC BY-NC 4.0](assets/License-CC_BY--NC_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
[![PyPI](https://img.shields.io/pypi/v/flow-matching)](https://pypi.org/project/flow-matching/)


</div>

`flow_matching` is a PyTorch library for Flow Matching algorithms, featuring continuous and discrete implementations. It includes examples for both text and image modalities. This repository is part of [Flow Matching Guide and Codebase](https://arxiv.org/abs/2412.06264).


![](./assets/teaser.png)

## Installation

This repository requires Python 3.9 and Pytorch 2.1 or greater. To install the latest version run:
```
pip install flow_matching
```

## Repository structure

The core and example folders are structured in the following way:
```bash
.
├── flow_matching                  # Core library
│   ├── loss                       # Loss functions
│   │   └── ...
│   ├── path                       # Path and schedulers
│   │   ├── ...
│   │   └── scheduler              # Schedulers and transformations
│   │       └── ...
│   ├── solver                     # Solvers for continuous and discrete flows
│   │   └── ...
│   └── utils
│       └── ...
└── examples                       # Synthetic, image, and text examples
    ├── ...
    ├── image
    │       └── ...
    └── text 
            └── ...
```

## Development

To create a conda environment with all required dependencies, run:
```
conda env create -f environment.yml
conda activate flow_matching
```

Install pre-commit hook. This will ensure that all linting is done on each commit
```
pre-commit install
```

Install the `flow_matching` package in an editable mode:
```
pip install -e .
```

## repa 分支

目的：实现 REPA 论文中的加速 Flow Matching 训练方法。

该分支基于主分支最新代码，添加了 REPA 所需的模块和训练逻辑修改，主要包括：
1. 引入外部预训练编码器（如 CLIP 图像编码器），用于提取干净图像的语义特征  。
2. 在 Flow Matching 模型的指定层添加一个可训练的 MLP 投影头，将该层隐状态  投影到与外部编码器特征  相同的维度空间 。
3. 修改训练过程，在计算损失时同时考虑生成损失  和对齐损失  ，实现双目标协同优化。

对于 train.py, train_loop.py相较于baseline分支基本没有改动，只是加了一些参数，引入了teacher_model传入method1中。

具体软件实现方式，参考baseline分支架构，只是在method1中实现了REPA的训练逻辑，软件设计思路是全托管模式，即所有数据处理和模型前向计算都在method1中完成，train_loop只负责调用method1的compute_loss，保证了baseline训练不会受影响。

训练方式与测评方式与原来一致,只是要把`--accel_mode 1`加入参数中。

unet进行了调整，引入一个mlp_projection_head模块。

**注意**：因为需要引入teacher model，所以**python版本需要3.10**，可能需要重装环境。