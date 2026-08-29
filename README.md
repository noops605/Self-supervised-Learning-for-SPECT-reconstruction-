# Self-Supervised Learning for SPECT Reconstruction

This repository contains the work carried out during my Master's thesis within the **TOMORADIO** team at **CREATIS**. Over a six-month period, I worked on **self-supervised neural networks for SPECT image denoising**, with a particular focus on reconstruction-aware training pipelines and adapted loss functions.

## Overview

The repository is organized into three main folders:

- **`IDRIS`**: core implementation of the denoising and reconstruction pipelines, including network architectures, loss functions, physics modules, and training scripts.
- **`reconstruction`**: scripts for metric computation and graph generation.
- **`utils`**: helper functions used throughout the project.

The `reconstruction` and `utils` folders are relatively straightforward and therefore are not described in further detail here. Most of the project logic is located in the **`IDRIS`** folder.

## `IDRIS` Folder

### `sure4SPECT`

This module contains an adaptation of the **PGUNSURE loss** from the [deepinv repository](https://github.com/deepinv/deepinv), modified to be compatible with the [`pytomography`](https://github.com/PyTomography/PyTomography) library.

In particular, the original `physic.A` and `physic.A_transpose` operators were replaced with `physic.forward` and `physic.backward`, following the operator conventions used in `pytomography`.

The class `SurePGLoss4Reg` was specifically designed for the regularization framework implemented in `Regularisation.py`.

### `identity_physics` and `SPECTphysics`

These modules define two physics classes used to interface the SPECT reconstruction setting with the PGUNSURE loss originally implemented in `deepinv`.

### `LOSS`

This folder contains a collection of loss functions that can be used during network training. Although several alternatives are implemented, they were not used in the main experiments reported in this work.

### `NET`

This folder gathers the neural network architectures used during training, including **RuNet**, **ResNet**, and variants with different model sizes.

## Training Scripts

### `Main_pipeline`

`Main_pipeline` is the main training script for the **DoubleNet** self-supervised framework. It is designed to train on *IEC_Exp* and *VP_x* sinograms rather than on a conventional dataset structure.

The script relies on several utility functions and classes, which are documented directly in the file.

Example usage:

```bash
python -m IDRIS.Main_pipeline train --env jz --epochs 400 --data IEC_EXP --sigma_scale 1 --name test
```

The command-line arguments are linked to the `path.json` file, which stores the paths to the data required during training.

### `Main_pipeline4Dataset_~`

This script is a dataset-based version of `Main_pipeline`, intended to be used with `--env VP_single_activity`.

The default processing pipeline is:

```text
RuNet -> MLEM/OSEM -> RuNet
```

However, both the network architecture and the reconstruction algorithm can be modified.

This version also allows continuing the training of an already trained model using the `--load_weights` argument.

### `Main_pipeline4Dataset_Sinodeblurring~`

This script is another variant of `Main_pipeline`, designed for the *multinoise* dataset and used with `--env multinoise`.

In this setting, the objective is to denoise the **sinogram only**, without performing additional denoising on the reconstructed 3D image.

### `Regularisation`

This script uses the same overall pipeline as `Main_pipeline`, with the addition of two regularization terms in the loss function.

These terms are intended to constrain the training separately in the **sinogram domain** and in the **image domain**. At this stage, this approach remains exploratory and has not yet shown strong efficiency.

## Notes

This repository mainly reflects research and experimental development work carried out during the thesis. As a result, some scripts are tailored to specific acquisition settings, datasets, or training configurations used during the project.
