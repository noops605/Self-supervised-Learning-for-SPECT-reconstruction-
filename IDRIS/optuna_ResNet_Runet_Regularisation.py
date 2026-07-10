import torch
import torch.nn as nn
import argparse
from pathlib import Path
import SimpleITK as sitk
import numpy as np
import os
import matplotlib.pyplot as plt
import deepinv
import pytomography
import json
import time
import nibabel as nib
from deepinv.loss.loss import Loss
import optuna
from optuna.trial import TrialState

from typing import TYPE_CHECKING, Callable

from identity_physics import IdentityPhysics

if TYPE_CHECKING:
    from deepinv.physics import Physics
from pytomography.projectors.SPECT import SPECTSystemMatrix
from pytomography.transforms.SPECT import SPECTAttenuationTransform, SPECTPSFTransform
from pytomography.metadata.SPECT import SPECTObjectMeta, SPECTProjMeta
from pytomography.io.SPECT import dicom
from pytomography.metadata.SPECT import spect_metadata
from utils.data_utils import load_mha_as_torch
from utils.DL_utils import NRMSE
from self_augmentation import Augmentation
from matplotlib.widgets import Slider
from NET import ResNet_133
from NET import RUNet
from sure4SPECT import SurePGLoss, SurePGLoss4Reg
from SPECTphysic import SPECTphysics


EPOCHS = 400
INPUT_PATH = Path("/lustre/fsn1/projects/rech/hbu/upf11fz/VP/0")
SOURCE_PATH = Path("/lustre/fsn1/projects/rech/hbu/upf11fz/VP/0/source.nii.gz")
LABELS_PATH = Path("/lustre/fsn1/projects/rech/hbu/upf11fz/Self-supervised-Learning-for-SPECT-reconstruction-/reconstruction/labelsVP0.nii.gz")
n_trials = 100
study_name = "optuna_ResNet_Runet_RegularisationLoss_400_VP0"
storage_name = "sqlite:///{study_name}.db".format(study_name)

def open_image(path):
    r"""Read and convert a SimpleITK image to a PyTorch tensor. 
    Returns the tensor.
    
    :param str path: path to the image file.
    """
    image_itk = sitk.ReadImage(path)
    image_np = sitk.GetArrayFromImage(image_itk)
    return torch.from_numpy(image_np)

def save_image(path,image_torch):
    r"""Save a PyTorch tensor as a SimpleITK image.
    
    :param str path: path to save the image file.
    :param torch.Tensor image_torch: image to save.
    """
    image_np = image_torch.cpu().numpy().astype(np.float32)
    image_itk = sitk.GetImageFromArray(image_np)
    sitk.WriteImage(image_itk, path)

def init(input_path):
    r"""Initialize the reconstruction system for the IEC patient . That includes the load
    of the attenuation and psf, the load of the sinograms and the construction of the system matrix.
    Returns the system matrix and the sinograms.
    
    :param pathlib.Path input_path: path to the input data directory.
    """
    # My data are in .nii (Nifty) so they have fewer metadata than .dcom (DICOM) so I can't compute the SystemMatrix then I assume that the matrix is still the same between the IEC and de virtual patients
    index_peak = 0    
    index_lower = 1
    index_upper = 2
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    calib_factor = 0.00089
    frame_duration = 15.001

    n_iters, n_subsets = 10, 8

    # Open DICOM
    if str(input_path).endswith('IEC_Exp') : 
        path_CT = input_path  / 'CT'
        files_CT = [os.path.join(path_CT, file) for file in os.listdir(path_CT)]
        file_NM = input_path  / 'projection_data.dcm'
        proj = dicom.get_projections(file_NM, index_peak=index_peak)
        scatter = dicom.get_energy_window_scatter_estimate(file_NM, index_peak=index_peak, index_lower=index_lower, index_upper=index_upper)

        #Define metadata and transforms
        object_meta, proj_meta = dicom.get_metadata(file_NM, index_peak=index_peak)
        att_transform = SPECTAttenuationTransform(filepath=files_CT)
        att_transform.configure(object_meta, proj_meta)
        print(att_transform)

        psf_meta = dicom.get_psfmeta_from_scanner_params('SY-ME', energy_keV=208, intrinsic_resolution=0.38)
        psf_meta.sigma_fit_params = [np.float64(0.035363042582603), np.float64(0.11684338873367237), np.float64(0)] # This is the parameter use in generation, 
                                                                                                                    # based on experimental mesurement on the 
                                                                                                                    # spect system used for the experimental 
                                                                                                                    # IEC aquisition.
        psf_transform = SPECTPSFTransform(psf_meta)

        # System matrix
        system_matrix = SPECTSystemMatrix(
            obj2obj_transforms = [att_transform, psf_transform],    # Just remove transform if you don't want to reconstruct with att/psf modeling
            proj2proj_transforms = [],                                      # use system_matrix.forward/system_matrix.backward to do Ax/A^Ty
            object_meta = object_meta,
            proj_meta = proj_meta)
        return (system_matrix, proj)
            
            
    else :
        im_spacing = (0.47951998710631993, 0.47951998710631993, 0.47951998710631993)
        im_size = (128, 128, 128)
        proj_spacing = (0.47951998710631993, 0.47951998710631993)
        proj_size = (128, 128)
        n_angles = 120
        radii = 28

        n_iters, n_subsets = 10, 8

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        input_path = Path(input_path)

        attmap = open_image(input_path/"attmap.nii.gz").to(device)
        proj = open_image(input_path/"projection.nii.gz").to(device)

        #Define metadata and transforms
        object_meta = SPECTObjectMeta(dr = im_spacing, shape=im_size)
        proj_meta = SPECTProjMeta(projection_shape= proj_size, dr= proj_spacing, angles= np.linspace(0, 360, n_angles, endpoint=False).tolist(), radii=[radii] * n_angles)

        attenuation_transform = SPECTAttenuationTransform(attmap)
        psf_meta = dicom.get_psfmeta_from_scanner_params('SY-ME', energy_keV=208, intrinsic_resolution=0.38)
        psf_meta.sigma_fit_params = [np.float64(0.03235363042582603), np.float64(0.11684338873367237), np.float64(0)] # This is the parameter use in generation, 
                                                                                                                    # based on experimental mesurement on the 
                                                                                                                    # spect system used for the experimental 
                                                                                                                    # IEC aquisition.
        psf_transform = SPECTPSFTransform(psf_meta)

        # System matrix
        system_matrix = SPECTSystemMatrix(
            obj2obj_transforms = [attenuation_transform, psf_transform],    # Just remove transform if you doesn't want to reconstruct with att/psf modeling
            proj2proj_transforms = [],                                      # use system_matrix.forward/system_matrix.backward to do Ax/A^Ty
            object_meta = object_meta,
            proj_meta = proj_meta)
        return (system_matrix, proj)
class Projection_CNN(torch.autograd.Function):
    r"""Redefine the projection operation for use in a CNN. It enables the autograd functionality for the projection operation."""
    @staticmethod
    def forward(ctx, matrix, sino, mode):
        r"""Forward pass of the projection operation. Simply apply the system matrix in the specified mode.
        
        :param matrix: system matrix to be used for the projection operation
        :param sino: sinogram to be projected
        :param mode: "forward" or "backward" mode
        """

        ctx.matrix = matrix
        ctx.mode = mode

        if mode == "backward":
            recon = matrix.backward(sino)
        else:
            recon = matrix.forward(sino)

        return recon
    
    @staticmethod
    def backward(ctx, grad_output):
        r"""Backward pass of the projection operation. Apply the adjoint system matrix in the specified mode. 
        Such that the grad of the forward is the backward and the grad of the backward is the forward.
        Returns the grad of the projection operator.
        
        :param grad_output: gradient of the output
        """

        if ctx.mode == "backward":
            grad_input = ctx.matrix.forward(grad_output)
        else:
            grad_input = ctx.matrix.backward(grad_output)

        return None, grad_input, None
    
class Sino_Net(nn.Module):
    r"""Define the CNN Net and a ramp filter in order to denoise the Poisson noise directly from the Sinogramm"""
    def __init__(self, sino,physic):
        super(Sino_Net, self).__init__()
        self.cnn = ResNet_133()
        self.cnn2 = RUNet()
        self.relu = nn.ReLU()
        self.sino = sino
        self.physic = physic
        self.sino_ones = torch.ones_like(sino)  #usefull for the normalisation of the data
        self.sens_image = self.physic.backward(self.sino_ones) #usefull for the normalisation of the data

    def forward(self, sino : torch.tensor, physics=None):
        r"""Denoise the sinogramm by appliying the cnn then de ramp filter"""

        cnn_input = sino

        cnn_sino = self.cnn(cnn_input)

        bp = Projection_CNN.apply(self.physic, cnn_sino, "backward")

        bp_norm = bp / (self.sens_image + 1e-6)
        bp_norm = (bp_norm - torch.mean(bp_norm))/(torch.var(bp_norm) + 1e-6)

        cnn_bp = self.cnn2(bp_norm)
    

        return cnn_bp, cnn_sino,

def objective(trial) :

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    system_matrix, proj = init(input_path = INPUT_PATH)
    model = Sino_Net(proj, system_matrix)
    
    alpha = trial.suggest_float(name ='alpha', low = 0., high = 1., step = 0.01)
    beta = trial.suggest_float(name = 'beta', low = 0., high = 1., step = 0.01)
    gamma = trial.suggest_float(name = 'gamma', low = 0., high = 1., step = 0.01)
    lr = trial.suggest_categorical(name = 'lr', choices=[5e-04, 1e-04, 5e-05, 1e-05, 5e-06])
    
    # Training of the model
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr = lr)
    data = [proj]
    loss_fn1 = torch.nn.MSELoss()
    loss_fn2 = SurePGLoss4Reg(sigma=0.0, gain=4.0, second_derivative=True, unsure=True)
    physic = IdentityPhysics(device = device)

    for proj in data :
        for ep in range (EPOCHS) : 
            output, filtred_sino = model(proj, physic)
            rec_fp = Projection_CNN.apply(system_matrix, output, "forward")

            loss1 = alpha*loss_fn1(rec_fp, proj)
            loss2 = beta*loss_fn2(y=proj, x_net=filtred_sino, physics = physic, model = model, output=1)
            loss3 = gamma*loss_fn1(rec_fp, filtred_sino)
            loss = loss1 + loss2 + loss3
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        
        # Validation of the model

        model.eval()

        with torch.no_grad():

            bp_ep = output
            recon_ep = bp_ep * torch.pi / system_matrix.proj_meta.shape[0]

            labels = load_mha_as_torch(LABELS_PATH, device)
            src = load_mha_as_torch(SOURCE_PATH, device)
            
            nrmse = NRMSE(recon_ep, labels, src)

        optuna.Trial.report(nrmse, ep)

        # Handle the puning based on the intermediate value
        if trial.should_prune : 
            raise optuna.exceptions.TrialPruned()
        
    return nrmse

if __name__ == "__main__" :
    study = optuna.create_study(study_name=study_name, storage=storage_name, load_if_exists=True, direction = 'minimize')
    study.optimize(objective, n_trials = n_trials, timeout = None )

    pruned_trials = study.get_trials(deepcopy=False, states = [TrialState.PRUNED])
    complete_trials = study.get_trials(deepcopy=False, states = [TrialState.COMPLETE])

    print("Study statistics: ")
    print("  Number of finished trials: ", len(study.trials))
    print("  Number of pruned trials: ", len(pruned_trials))
    print("  Number of complete trials: ", len(complete_trials))

    print("Best trial:")
    trial = study.best_trial

    print("  Value: ", trial.value)

    print("  Params: ")
    for key, value in trial.params.items():
        print("    {key}: {value}".format(key=key, value=value))
    







