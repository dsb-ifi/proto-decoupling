Official PyTroch implementation for *Why Prototypes Collapse: Diagnosing and Preventing Partial Collapse in Prototypical Self-Supervised Learning*

![Alt Text](assets/prototype_dist.png)

Project webpage: https://dsb-ifi.github.io/proto-decoupling/

# Running scripts

### Run ViT-small Model on ImageNet

```
torchrun --nproc-per-node=8 main.py --config <path/to/code_dir>/tomls/CARP_Dec_ViT_S_IN1k_800epochs.toml --data_path <path/to/imagenet/train> --custom_runid <name/of/job> --savedir </path/to/dump_folder/>
```

### Run ViT-Base Model on ImageNet

```
torchrun --nproc-per-node=8 main.py --config <path/to/code_dir>/tomls/CARP_Dec_ViT_B_IN1k_400epochs.toml --data_path <path/to/imagenet/train> --custom_runid <name/of/job> --savedir </path/to/dump_folder/>
```

## Abstract

*Prototypical self-supervised learning methods consistently suffer from partial prototype collapse, where multiple prototypes converge to nearly identical representations. This undermines their central purpose, providing diverse and informative targets to guide encoders toward rich representations, and has led practitioners to over-parameterize prototype sets or add ad-hoc regularizers, which mitigate symptoms rather than address the root cause. We empirically trace the collapse to the joint optimization of encoders and prototypes, which encourages a type of shortcut learning: early in training prototypes drift toward redundant representations that minimize loss without necessarily enhancing representation diversity. To break the joint optimization, we introduce a fully decoupled training strategy that learns prototypes and encoders under separate objectives. Concretely, we model prototypes as a Gaussian mixture updated with an online EM-style procedure, independent of the encoder's loss. This simple yet principled decoupling eliminates prototype collapse without explicit regularization and yields consistently diverse prototypes, which in several settings translate to improved downstream performance.*

## Reference

```
@inproceedings{arteaga2026prototypes,
title={Why Prototypes Collapse: Diagnosing and Preventing Partial Collapse in Prototypical Self-Supervised Learning},
author={Arteaga, Gabriel Y. and Aasan, Marius and Chakraborty, Rwiddhi and Hjelkrem-Tan, Martine and Silva, Thalles and Kampffmeyer, Michael and Ram\'irez Rivera, Ad\'in},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=fVJEWdwvLO}
}
```