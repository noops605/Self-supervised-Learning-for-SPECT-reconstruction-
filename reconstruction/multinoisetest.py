import torch
import numpy as np
import h5py
from pathlib import Path 
from pytomography.projectors.SPECT import SPECTSystemMatrix
from pytomography.transforms.SPECT import SPECTAttenuationTransform, SPECTPSFTransform
from pytomography.metadata.SPECT import SPECTObjectMeta, SPECTProjMeta
from pytomography.io.SPECT import dicom
from pytomography.likelihoods import PoissonLogLikelihood
from pytomography.algorithms.preconditioned_gradient_ascent import OSEM

from utils.data_utils import open_image, save_image
noise = 10
data_name = "/lustre/fsn1/projects/rech/hbu/upf11fz/multinoise/test/" + str(noise) + ".h5"
path = Path(data_name)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

with h5py.File(path, "r") as f : 

    im_spacing = (0.47951998710631993, 0.47951998710631993, 0.47951998710631993)
    im_size = (128, 128, 128)
    proj_spacing = (0.47951998710631993, 0.47951998710631993)
    proj_size = (128, 128)
    n_angles = 120
    radii = 28

    index_peak = 0      
    index_lower = 1    
    index_upper = 2

    calib_factor = 0.00089
    frame_duration = 15.001

    n_iters, n_subsets = 10, 8

    for patient in f.keys() : 

        attmap = torch.tensor(np.array(f[patient]['attmap']), dtype = torch.float32, device= device)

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

        for idx in range (5) : 
            name = "/lustre/fswork/projects/rech/hbu/upf11fz/Self-supervised-Learning-for-SPECT-reconstruction-/IDRIS/apply_img/direct_recon/RuNet_UNPURE_multinoise_g" + str(noise) + "_60" + patient + "(" + str(idx) + ").nii.gz"
            path_idx = Path(name)
            proj = open_image(path=path_idx).to(device)
            likelihood = PoissonLogLikelihood(sys_matrix, projections=proj)
            reconstruction_algorithm = OSEM(likelihood)                                                 # You can replace this par any pytomography or homemade algorithm 
            reconstructed_object = reconstruction_algorithm(n_iters= n_iters, n_subsets=n_subsets)      # using system_matrix.forward/system_matrix.backward    
            reconstructed_object_calibrated = reconstructed_object / (calib_factor * frame_duration)
            save_name = "/lustre/fsn1/projects/rech/hbu/upf11fz/Self-supervised-Learning-for-SPECT-reconstruction-/IDRIS/apply_img/OSEM_recon/" + "OSEM_recon_" + "RuNet_UNPURE_multinoise_g" + str(noise) + "_60" + patient + "(" + str(idx) + ").nii.gz" 
            save_image(Path(save_name),reconstructed_object_calibrated)