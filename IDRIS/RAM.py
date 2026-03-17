from xml.parsers.expat import model
import torch
import argparse
from pathlib import Path
from ram import RAM
import deepinv as dinv
from deepinv.physics import LinearPhysics
import SimpleITK as sitk
import numpy as np
import os
import pytomography
from pytomography.utils import rotate_detector_z
from pytomography.transforms.SPECT.attenuation import get_prob_of_detection_matrix
from pytomography.projectors.SPECT import SPECTSystemMatrix
from pytomography.transforms.SPECT import SPECTAttenuationTransform, SPECTPSFTransform
from pytomography.io.SPECT import dicom
from kornia.geometry.transform import Translate
import ram.models.ram as ram_module


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def open_image(path):
    image_itk = sitk.ReadImage(path)
    image_np = sitk.GetArrayFromImage(image_itk)
    return torch.from_numpy(image_np)

def save_image(path,image_torch):
    image_np = image_torch.cpu().numpy()
    image_itk = sitk.GetImageFromArray(image_np)
    sitk.WriteImage(image_itk, path)

# def _translate_object(self, obj: torch.Tensor, translations: torch.Tensor):
#         """Internal function that applies translations to an object with a batch size dimension.

#         Args:
#             obj (torch.Tensor): Object to be translated
#             translations (torch.Tensor): Translations for each object in the batch

#         Returns:
#             torch.Tensor: Translated object
#         """
#         # Takes in object with batch dimension
#         translation = torch.zeros(len(translations), 2).to(pytomography.device)
#         translation[:,0] = translations
#         obj_translated = Translate(translation)(obj.permute((0,3,1,2))).permute((0,2,3,1))
#         return obj_translated

# def forward_att(proj_meta, object_meta, attenuation_map: torch.Tensor, object_i: torch.Tensor, ang_idx: torch.Tensor,)-> torch.Tensor:
# 		attenuation_map = attenuation_map.clone()
# 		norm_factor = get_prob_of_detection_matrix(rotate_detector_z(attenuation_map, proj_meta.angles[ang_idx]), object_meta.dx)
# 		return object_i*norm_factor

def init(input_path):
    index_peak = 0      
    index_lower = 1    
    index_upper = 2

    calib_factor = 0.00089
    frame_duration = 15.001

    n_iters, n_subsets = 10, 8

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
    psf_meta.sigma_fit_params = [np.float64(0.035363042582603), np.float64(0.11684338873367237), np.float64(0)] # This is the parameter use in generation, 
                                                                                                                # based on experimental mesurement on the 
                                                                                                                # spect system used for the experimental 
                                                                                                                # IEC aquisition.
    psf_transform = SPECTPSFTransform(psf_meta)

    obj2obj_transforms = [att_transform, psf_transform]

    system_matrix = SPECTSystemMatrix(
        obj2obj_transforms = [att_transform, psf_transform],    # Just remove transform if you don't want to reconstruct with att/psf modeling
        proj2proj_transforms = [],                                      # use system_matrix.forward/system_matrix.backward to do Ax/A^Ty
        object_meta = object_meta,
        proj_meta = proj_meta)
    
    return proj, system_matrix
    

def forward_projection(proj_meta, obj2obj_transforms, object, num):
    N_angles = 120

    angle_indices = torch.arange(N_angles).to(device)
    projections = torch.zeros((128, 128)).to(device)

    # for angle in torch.unique(proj_meta.angles[angle_indices]):
    angle = proj_meta.angles[angle_indices][num]

    idx = proj_meta.angles[angle_indices]==angle

    # offsets_i = proj_meta.offsets[angle_indices][idx]

    obj_rotate = rotate_detector_z(object, angles = angle)

    for transform in obj2obj_transforms:
        # PSF transform depends on radial position
        if type(transform)==SPECTPSFTransform:
            # for i, j in enumerate(angle_indices[idx]):
            obj_rotate[0] = transform.forward(obj_rotate[0], ang_idx = angle_indices[idx][0])

        # Attenuation / other transforms that only depend on angle
        elif type(transform)==SPECTAttenuationTransform:
            obj_rotate = transform.forward(obj_rotate, ang_idx = angle_indices[idx][0])

    # obj_translate_rot = _translate_object(obj_rotate, offsets_i/object_meta.dx)
    # center = int(obj_rotate.shape[2] / 2)
    # obj_translate_cropped_rot = obj_translate_rot[:,:,:]
    projections[idx] = obj_rotate.sum(axis=1)
    return projections

def slow_forward_proj(num, object, system_matrix):

    system_matrix.set_n_subsets(120)

    return system_matrix.forward(object, num)






def new_base_conditioning(self, x, sigma, gamma):
    b, c, h, w = x.shape
    device = x.device

    sigma = sigma.to(device)
    gamma = gamma.to(device)

    noise_level_map = torch.ones((b,1,h,w), device = device) * sigma
    gamma_map = torch.ones((b,1,h,w), device = device) * gamma

    return torch.cat((x, noise_level_map, gamma_map), 1)

ram_module.RAM.base_conditioning = new_base_conditioning

class SPECTPhysics(LinearPhysics):
    def __init__(self, system_matrix, num, proj):
        super().__init__()
        self.matrix = system_matrix
        self.proj = proj
        self.num = num

    def A(self, x):
        x = x.squeeze()

        vol = torch.zeros((128,128,128)).to(device)
        vol[self.num] = x

        proj = self.matrix.forward(vol)[self.num]
        return proj.unsqueeze(0).unsqueeze(0)

    def A_adjoint(self, y):
        vol = y.squeeze()

        img = self.matrix.backward(vol)[self.num]

        return img.unsqueeze(0).unsqueeze(0)

def SPECT_RAM(name):
    output_path = Path("output_ram")
    input_path = Path("nuclivision_dataset/IEC Exp")

    pytomography.device = device

    proj, system_matrix = init(input_path)

    proj = proj.to(device)

    model = RAM(device=device, pretrained=False).to(device)

    weights_path = Path("weights/1292571adc3d15f9db5e7f5bd92265599030b6b816637367d0f5992d8dbdef7a")

    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)

    img = torch.zeros((128,128, 128)).to(device)

    for i in range(40,80):
        physics = SPECTPhysics(system_matrix, i, proj).to(device)

        y = proj[i].unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            x_hat = model(y, physics)

            img[i] = x_hat
            print(f"Slice number {i}.")

    # physics = SPECTPhysics(system_matrix, 69, proj).to(device)

    # y = proj[69].unsqueeze(0).unsqueeze(0).to(device)

    # with torch.no_grad():
    #     x_hat = model(y, physics)

    out = name + ".nii.gz"

    save_image(output_path/out, img)

def main():
    parser = argparse.ArgumentParser(
        description="Reconstruction pipeline using  RAM"
    )

    parser.add_argument("--name", type = str, required = True, help = "Output file name")

    args = parser.parse_args()

    SPECT_RAM(args.name)

if __name__ == "__main__":
    main()