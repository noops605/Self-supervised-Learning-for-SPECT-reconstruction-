# Self supervised learning for SPECT reconstruction 

This git contains the work I did for master thesis in the TOMORADIO team of CREATIS. During those 6 months I worked on self-supervised neural network to denoise SPECT images.

## Folder summary 

This repository is organized into three folders. The main folder, `IDRIS`, contains the core functions for SPECT denoising, including network architectures, loss functions, and training scripts. 
The `reconstruction` folder is dedicated to metric computation and graph generation.
Finally, the `utils` folder contains a collection of helper functions widely used throughout the project.
\\
The two last folders don't really need more details as they are pretty easy to understand.

### `IDRIS` 

-`sure4SPECT`: PGUNSURE Loss from [deepinv git](https://github.com/deepinv/deepinv) with modification to be compatible with the [`pytomography`](https://github.com/PyTomography/PyTomography) library. Especially by changing the original `physic.A` and `physic.A_transpose` by `physic.forward` and `pjysic.backward` like in the pytomography library.
`SurePGLoss4Reg` is specially designed for the regularisation Loss used in `Regularisation.py`.

-`identity_physics` and `SPECTphysic` :  Two SPECTphysics class to manage the PGUNSURE Loss from `deepinv`. 

-`LOOS` : It contains many looses that can be used for training your network, however I did not used this selection of loss functions for my training.

-`NET` : It is a collection of the network used in the training process such as RuNet, ResNet with different number of weights.

-`Main_pipeline~` : \\ 
1. `Main_pipeline` is the main training script for the *DoubleNet* self-supervised Network, it is trainable only on the *IEC_Exp* and *VP_x* sinograms and not on a dataset. This script is made with several functions and classes which are all summarised in the script itself. \\ 
This script use the argparse to enter the argument needed for the training process, an example use of the script is : 
`python -m IDRIS.Main_pipeline train --env jz --epochs 400 --data IEC_EXP --sigma_scale 1 --name test` \\
Those arguments are linked to the json file `path.json` which contains all the path to the data that can be usefull for the training.\\
2. `Main_pipeline4Dataset_~` is the version of `Main_pipeline` made to train on a dataset `--env VP_single_activity` in argparse. The pipeline is RuNet -> MLEM/OSEM -> RuNet, but any net can be change as well as the reconstruction algo. 
This script also have the option to continue the training of an already trained network with the argument `--load_weights`.
3. `Main_pipeline4Dataset_Sinodeblurring~`is the version of `Main_pipeline`for the mutinoise dataset; `--env multinoise`.
The goal of this scrpit is only to denoise the sinogram and not to denoise also the 3D image. 

-`Regularisation`: This script uses the same pipeline as `Main_pipeline` with the add of two regulaization terms in the Loss that force the net to train separately in the sinogram and image domain, it is not really efficient yet...