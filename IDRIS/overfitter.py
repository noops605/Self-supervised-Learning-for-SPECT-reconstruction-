import torch
import torch.nn as nn
import argparse
from pathlib import Path
import SimpleITK as sitk
import numpy as np
import os
import matplotlib.pyplot as plt
import pytomography
import deepinv
import json
import time
import h5py

import Metrics_VP
import Metrics_IEC
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from deepinv.physics import Physics
from pytomography.projectors.SPECT import SPECTSystemMatrix
from pytomography.transforms.SPECT import SPECTAttenuationTransform, SPECTPSFTransform
from pytomography.metadata.SPECT import SPECTObjectMeta, SPECTProjMeta
from pytomography.io.SPECT import dicom
from pytomography.metadata.SPECT import spect_metadata
from Metrics_IEC import load_mha_as_torch, rescale, NRMSE, CNR, RC, CRC
from Metrics_VP import load_mha_as_torch, rescale, NRMSE, CNR, RC, CRC
from self_augmentation import Augmentation
from matplotlib.widgets import Slider
from NET import ResNet, ResNet_133
from NET import RUNet
from sure4SPECT import SurePGLoss
from SPECTphysic import SPECTphysics
from Main_pipeline4Dataset import Sino_Net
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


def split_list(alist, wanted_parts=1):
    length = len(alist)
    return [ alist[i*length // wanted_parts: (i+1)*length // wanted_parts] 
             for i in range(wanted_parts) ]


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
            

    im_spacing = (0.47951998710631993, 0.47951998710631993, 0.47951998710631993)
    im_size = (128, 128, 128)
    proj_spacing = (0.47951998710631993, 0.47951998710631993)
    proj_size = (128, 128)
    n_angles = 120
    radii = 28
    proj = []
    system_matrix = []

    with h5py.File(input_path, "r") as f :
        for patient in f.keys() :
            proj.append(torch.tensor(np.array(f[patient]['proj']), dtype = torch.float32, device= device))
            
            attmap = torch.tensor(np.array(f[patient]['attmap']), dtype = torch.float32, device= device)

            #Define metadata and transforms
            object_meta = SPECTObjectMeta(dr = im_spacing, shape=im_size)
            proj_meta = SPECTProjMeta(projection_shape= proj_size, dr= proj_spacing, angles= np.linspace(0, 360, n_angles, endpoint=False).tolist(), radii=[radii] * n_angles)

            attenuation_transform = SPECTAttenuationTransform(attmap)
            psf_meta = dicom.get_psfmeta_from_scanner_params('SY-ME', energy_keV=208, intrinsic_resolution=0.38)
            attenuation_transform = SPECTAttenuationTransform(attmap)
            psf_meta = dicom.get_psfmeta_from_scanner_params('SY-ME', energy_keV=208, intrinsic_resolution=0.38)
            psf_meta.sigma_fit_params = [np.float64(0.03235363042582603), np.float64(0.11684338873367237), np.float64(0)] # This is the parameter use in generation, 
                                                                                                                # based on experimental mesurement on the 
                                                                                                                # spect system used for the experimental 
                                                                                                                # IEC aquisition.
            psf_transform = SPECTPSFTransform(psf_meta)

            # System matrix
            sys_matrix = SPECTSystemMatrix(
                obj2obj_transforms = [attenuation_transform, psf_transform],    # Just remove transform if you doesn't want to reconstruct with att/psf modeling
                proj2proj_transforms = [],                                      # use system_matrix.forward/system_matrix.backward to do Ax/A^Ty
                object_meta = object_meta,
                proj_meta = proj_meta)
            system_matrix.append(sys_matrix)
    return (system_matrix, (torch.stack(proj, dim=0)).unsqueeze(1).to(device)) # proj.shape = (N,1,theta,x,y)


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
    


#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
dict_LOSS = {}
dict_NRMSE = {}


L = [str(k) for k in range (45)]
L.sort()
NET = "Runet_Runet_MSE_60"
EPOCHS = 20
#NUM_PATIENT = 12

for NUM_PATIENT in range (45) : 

    PATIENT = 'patient_'+ str(NUM_PATIENT)
    index = int(L[NUM_PATIENT])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open("/lustre/fswork/projects/rech/hbu/upf11fz/Self-supervised-Learning-for-SPECT-reconstruction-/IDRIS/path.json") as j : 
        print("Fichier réel :", j.name)
        print("Contenu réel :", repr(j.read()))
        cfg = Path(json.load(j)["state_dict"][NET])
        sino_path = Path(json.load(j)["jz"]["VP_single_activity"]["test_dir"])
        model_path = Path(json.load(j)["jz"]["VP_single_activity"]["models_dir"])

    test_system_matrix, test_proj = init(sino_path)
    test_system_matrix, test_proj = split_list(test_system_matrix, len(test_system_matrix)), torch.split(test_proj, 1, dim=0)

    cloned = Sino_Net().to(device)
    cloned.load_state_dict(torch.load(cfg, map_location=device))
    cloned.train()
    optimizer = torch.optim.Adam(cloned.parameters(), lr=1e-04)
    loss_fn = nn.MSELoss()
    dict_LOSS['test_' + PATIENT + '_' + NET + '_' + str(EPOCHS)] = []
    dict_NRMSE['test_' + PATIENT + '_' + NET + '_' + str(EPOCHS)] = []


    with h5py.File(sino_path, "r") as f :

        with torch.no_grad():
                
            #overtfiting training loop 
            for epoch in range (EPOCHS) :
                recon = cloned(test_proj[index], test_system_matrix[index])
                cloned_fp = Projection_CNN.apply(test_system_matrix[index][0], recon.squeeze(0).squeeze(0), "forward")
                loss = loss_fn(cloned_fp,test_proj[index].squeeze(0).squeeze(0))
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()


                dict_LOSS['test_' + PATIENT + '_' + NET + '_' + str(EPOCHS)].append(loss.item())
            with torch.no_grad() :

                cloned.eval()


                ones = torch.ones(128,128,128).to(device)
                dict_NRMSE['test_' + PATIENT + '_' + NET + '_' + str(EPOCHS)].append(NRMSE(recon.squeeze(0).squeeze(0), ones, torch.tensor(np.array(f[PATIENT]['source'])).to(device)))


                recon_overfitted = recon.squeeze(0).squeeze(0)
                out = NET + str(EPOCHS) + '_VP_sg_overfitted_'  + PATIENT + ".nii.gz"
                save_image(Path("/lustre/fswork/projects/rech/hbu/upf11fz/Self-supervised-Learning-for-SPECT-reconstruction-/IDRIS/apply_img/overfitted_recon")/out, recon_overfitted)


                #torch.save(dict_LOSS['test_' + PATIENT + '_' + NET + '_' + str(EPOCHS)], model_path / ("loss_" + PATIENT + "_" + NET + "_" + str(EPOCHS) + ".pth"))
                #torch.save(dict_NRMSE['test_' + PATIENT + '_' + NET + '_' + str(EPOCHS)], model_path / ("nrmse_" + PATIENT + "_" + NET + "_" + str(EPOCHS) + ".pth"))