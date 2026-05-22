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
from Metrics_IEC import load_mha_as_torch, CNR, RC, CRC, NRMSE 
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
input_path = Path("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp")
output_path = Path("/lustre/fsn1/projects/rech/hbu/upf11fz/Self-supervised-Learning-for-SPECT-reconstruction-/IDRIS/output_main")
METRIC_LABEL_DIR = Path("/lustre/fsn1/projects/rech/hbu/upf11fz/Self-supervised-Learning-for-SPECT-reconstruction-/IDRIS/metrics/labels_4mm.mha")
METRIC_SOURCE_DIR = Path("/lustre/fsn1/projects/rech/hbu/upf11fz/Self-supervised-Learning-for-SPECT-reconstruction-/IDRIS/metrics/source_4mm.mha")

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

def RampFilter(w):
    return torch.abs(w)

#c'est degeux mais bon
def HammingFilter(w, wh = 0.9, wl = 0.1):
    wh = wh/2
    wl = wl/2

    w = w.cpu().numpy()
    filter = np.piecewise(
    w,
    [np.abs(w)<=wl, (wl<np.abs(w))*(wh>=np.abs(w)), np.abs(w)>wh],
    [lambda w: 1, lambda w: 1/2*(1+np.cos(np.pi*(np.abs(w)-wl)/(wh-wl))), lambda w: 0])

    return torch.tensor(filter).to(device)

def Filtrage(projections, filtre):
    freq_fft = torch.fft.fftfreq(projections.shape[-2]).reshape((-1,1)).to(device)
    filter_total = filtre(freq_fft)
    proj_fft = torch.fft.fft(projections, axis=-2)
    proj_fft = proj_fft* filter_total
    proj_filtered = torch.fft.ifft(proj_fft, axis=-2).real
    return proj_filtered

def FBP(projections, filtre):
    filtred_proj = Filtrage(projections, filtre)
    bp = system_matrix.backward(filtred_proj)
    return bp * torch.pi / system_matrix.proj_meta.shape[0]

# Reconstruction 
#start_timer = time.perf_counter()
#likelihood = PoissonLogLikelihood(system_matrix, projections=proj, additive_term=scatter)
#reconstruction_algorithm = OSEM(likelihood)                                                 # You can replace this par any pytomography or homemade algorithm 
#reconstructed_object = reconstruction_algorithm(n_iters= n_iters, n_subsets=n_subsets)      # using system_matrix.forward/system_matrix.backward    
#reconstructed_object_calibrated = reconstructed_object / (calib_factor * frame_duration)
reconstructed_object_calibrated = FBP(proj, RampFilter)
reconstructed_object_calibrated = torch.transpose(reconstructed_object_calibrated, 0,2) 
# Note that here I juste save an image without taking in account the spacing, origin etc
#L_NRMSE = []
#L_CNR = {'1' : [], '2' : [], '3' : [], '4' : []}
#L_RC = {'1' : [], '2' : [], '3' : [], '4' : []}
#L_CRC = {'1' : [], '2' : [], '3' : [], '4' : []}
 
#labels = load_mha_as_torch(METRIC_LABEL_DIR, device)
#src = load_mha_as_torch(METRIC_SOURCE_DIR, device)

#for k in range(4):
  #  L_CNR[f'{k+1}'].append(CNR(reconstructed_object_calibrated, k + 2, labels))
 #   L_RC[f'{k+1}'].append(RC(reconstructed_object_calibrated, k + 2, labels, src))
#    L_CRC[f'{k+1}'].append(CRC(reconstructed_object_calibrated, k + 2, labels, src))

#torch.save(L_NRMSE, output_path / "nrmse_Osem.pth")
#torch.save(L_CNR, output_path / "cnr_Osem.pth")
#torch.save(L_RC, output_path / "rc_Osem.pth")
#torch.save(L_CRC, output_path / "crc_Osem.pth")
output_path = Path("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Images")
save_image(output_path/'FBP_well_turned.nii.gz', reconstructed_object_calibrated)