import torch
from pathlib import Path
import SimpleITK as sitk
import numpy as np
import os
import time
from pytomography.metadata.SPECT import SPECTObjectMeta, SPECTProjMeta
from pytomography.projectors.SPECT import SPECTSystemMatrix
from pytomography.transforms.SPECT import SPECTAttenuationTransform, SPECTPSFTransform
from pytomography.io.SPECT import dicom
from pytomography.likelihoods import PoissonLogLikelihood
from pytomography.algorithms.preconditioned_gradient_ascent import OSEM

def open_image(path):
    image_itk = sitk.ReadImage(path)
    image_np = sitk.GetArrayFromImage(image_itk)
    return torch.from_numpy(image_np)

def save_image(path,image_torch):
    image_np = image_torch.cpu().numpy()
    image_itk = sitk.GetImageFromArray(image_np)
    sitk.WriteImage(image_itk, path)

index_peak = 0      
index_lower = 1    
index_upper = 2

calib_factor = 0.00089
frame_duration = 15.001

n_iters, n_subsets = 10, 8

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
input_path = Path("/lustre/fsn1/projects/rech/hbu/upf11fz/IEC_Exp")
output_path = Path("/lustre/fsn1/projects/rech/hbu/upf11fz/Self-supervised-Learning-for-SPECT-reconstruction-/IDRIS/output_main")

# Open DICOM
path_CT = input_path / 'CT'
files_CT = [os.path.join(path_CT, file) for file in os.listdir(path_CT)]
file_NM = input_path / 'projection_data.dcm'
proj = dicom.get_projections(file_NM, index_peak=index_peak)
scatter = dicom.get_energy_window_scatter_estimate(file_NM, index_peak=index_peak, index_lower=index_lower, index_upper=index_upper)

#Define metadata and transforms
object_meta, proj_meta = dicom.get_metadata(file_NM, index_peak=index_peak)
att_transform = SPECTAttenuationTransform(filepath=files_CT)
att_transform.configure(object_meta, proj_meta)

psf_meta = dicom.get_psfmeta_from_scanner_params('SY-ME', energy_keV=208, intrinsic_resolution=0.38)
psf_meta.sigma_fit_params = [np.float64(0.03235363042582603), np.float64(0.11684338873367237), np.float64(0)] # This is the parameter use in generation, 
                                                                                                              # based on experimental mesurement on the 
                                                                                                              # spect system used for the experimental 
                                                                                                              # IEC aquisition.
psf_transform = SPECTPSFTransform(psf_meta)

# System matrix
system_matrix = SPECTSystemMatrix(
    obj2obj_transforms = [att_transform, psf_transform],    # Just remove transform if you doesn't want to reconstruct with att/psf modeling
    proj2proj_transforms = [],                                      # use system_matrix.forward/system_matrix.backward to do Ax/A^Ty
    object_meta = object_meta,
    proj_meta = proj_meta)

# Reconstruction 
start_timer = time.perf_counter()
proj = torch.abs(proj)
likelihood = PoissonLogLikelihood(system_matrix, projections=proj, additive_term=scatter)
reconstruction_algorithm = OSEM(likelihood)                                                 # You can replace this par any pytomography or homemade algorithm 
reconstructed_object = reconstruction_algorithm(n_iters= n_iters, n_subsets=n_subsets)      # using system_matrix.forward/system_matrix.backward    
reconstructed_object_calibrated = reconstructed_object / (calib_factor * frame_duration)
end_timer = time.perf_counter()
print(f"Reconstruction completed in {end_timer - start_timer:.2f} seconds")
# Note that here I juste save an image without taking in account the spacing, origin etc
save_image(output_path/'Filtred_OSEM_IEC.nii.gz', reconstructed_object_calibrated)