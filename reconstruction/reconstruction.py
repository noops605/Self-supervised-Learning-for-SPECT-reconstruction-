import torch
from pathlib import Path
import SimpleITK as sitk
import numpy as np
import nibabel as nib
import json
from pytomography.metadata.SPECT import SPECTObjectMeta, SPECTProjMeta
from pytomography.projectors.SPECT import SPECTSystemMatrix
from pytomography.transforms.SPECT import SPECTAttenuationTransform, SPECTPSFTransform
from pytomography.io.SPECT import dicom
from pytomography.likelihoods import PoissonLogLikelihood
from pytomography.algorithms.preconditioned_gradient_ascent import OSEM
from Metrics_VP import load_mha_as_torch, CNR, RC, CRC, NRMSE

def open_image(path):
    image_itk = sitk.ReadImage(path)
    image_np = sitk.GetArrayFromImage(image_itk)
    return torch.from_numpy(image_np)

def save_image(path,image_torch):
    image_np = image_torch.cpu().numpy()
    image_itk = sitk.GetImageFromArray(image_np)
    sitk.WriteImage(image_itk, path)

im_spacing = (0.47951998710631993, 0.47951998710631993, 0.47951998710631993)
im_size = (128, 128, 128)
proj_spacing = (0.47951998710631993, 0.47951998710631993)
proj_size = (128, 128)
n_angles = 120
radii = 28

n_iters, n_subsets = 10, 8

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
input_path = Path("/lustre/fsn1/projects/rech/hbu/upf11fz/VP/0")
output_path = Path("/lustre/fswork/projects/rech/hbu/upf11fz/Self-supervised-Learning-for-SPECT-reconstruction-/IDRIS/output_main")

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

# Reconstruction
mask_np = nib.load(str("/lustre/fsn1/projects/rech/hbu/upf11fz/VP/0/segmentation/mask_liver.nii.gz")).get_fdata()
mask_tensor = torch.tensor(mask_np, device = device, dtype = torch.float32)
likelihood = PoissonLogLikelihood(system_matrix, projections=proj)
reconstruction_algorithm = OSEM(likelihood)                                                # You can replace this par any pytomography or homemade algorithm 
reconstructed_object = reconstruction_algorithm(n_iters= n_iters, n_subsets=n_subsets)      # using system_matrix.forward/system_matrix.backward  
reconstructed_object = reconstructed_object


METRIC_LABEL_DIR = Path("/lustre/fsn1/projects/rech/hbu/upf11fz/Self-supervised-Learning-for-SPECT-reconstruction-/reconstruction/labelsVP0.nii.gz")
METRIC_SOURCE_DIR = Path("/lustre/fsn1/projects/rech/hbu/upf11fz/VP/0/source.nii.gz")
labels = load_mha_as_torch(METRIC_LABEL_DIR, device)
src = load_mha_as_torch(METRIC_SOURCE_DIR, device)

L_CNR = {'1': [], '2': [], '3': []}
L_RC = {'1': [], '2': [], '3': []}
L_CRC = {'1': [], '2': [], '3': []}
L_NRMSE = []
for k in range(3):
    L_CNR[f'{k+1}'].append(CNR(reconstructed_object, k + 2, labels))
    L_RC[f'{k+1}'].append(RC(reconstructed_object, k + 2, labels, src))
    L_CRC[f'{k+1}'].append(CRC(reconstructed_object, k + 2, labels, src))
L_NRMSE.append(NRMSE(reconstructed_object, labels, src))

torch.save(L_NRMSE, output_path / "nrmse_OsemVP0.pth")
torch.save(L_CNR, output_path / "cnr_OsemVP0.pth")
torch.save(L_RC, output_path / "rc_OsemVP0.pth")
torch.save(L_CRC, output_path / "crc_OsemVP0.pth")

#save_image(output_path/'Filtred_OSEM_IEC.nii.gz', reconstructed_object_calibrated)
# Note that here I juste save an image without taking in account the spacing, origin etc
#save_image(output_path/'OSEM_VP0.nii.gz', reconstructed_object)