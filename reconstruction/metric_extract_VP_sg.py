import pickle
import json
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import h5py
import SimpleITK as sitk
from pathlib import Path
import DL_utils

def open_image(path):
    image_itk = sitk.ReadImage(path)
    image_np = sitk.GetArrayFromImage(image_itk)
    return torch.from_numpy(image_np)

def save_image(path,image_torch):
    image_np = image_torch.cpu().numpy()
    image_itk = sitk.GetImageFromArray(image_np)
    sitk.WriteImage(image_itk, path)

def NRMSE(img, ref):
    rmse = torch.sqrt(torch.mean((ref - img) ** 2))
    return rmse / torch.mean(torch.abs(ref))

def NMAE(img, ref):
    mae = torch.mean(torch.abs(ref - img))
    return mae / torch.mean(torch.abs(ref))

def PSNR(img, ref):
    L = ref.max() - ref.min()
    mse = torch.mean((ref - img) ** 2)
    PSNR = 10 * torch.log10(L**2 / mse)
    return PSNR

def VAA(mask, img, src, percent=5):
    mask = mask.bool()
    img_masked = img[mask].float()
    src_masked = src[mask].float()

    relative_error = torch.abs(src_masked - img_masked) / (src_masked + 1e-8)
    return (relative_error < percent / 100).float().mean()


def RC(mask: torch.Tensor, img: torch.Tensor, src: torch.Tensor) -> float:
    """
    Calculate Recovery Coefficient (RC) using masked slicing.

    Args:
        img (torch.Tensor): Measured image.
        src (torch.Tensor): Ground truth/source image.
        mask (torch.Tensor): Boolean mask (same shape as img/src) indicating ROI.

    Returns:
        float: Recovery coefficient value.
    """
    # Ensure inputs are float and mask is boolean
    img = img.float()
    src = src.float()
    mask = mask.bool()

    # Slice using the mask
    measured_vals = img[mask]
    true_vals = src[mask]

    true_sum = torch.sum(true_vals)

    rc = torch.sum(measured_vals) / (true_sum + 1e-8)
    return rc
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~Global~Metrics~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

VP_SG_PATH = Path("/home/rmilhoud/SPECT_self_sup_denoising-main/VP_single_activity/test.h5")
RM_NRMSE = []
RM_NMAE = []
RM_PSNR = []

DATA_NRMSE = []
DATA_NMAE = []
DATA_PSNR = []

with h5py.File(VP_SG_PATH, 'r') as f :
    for patient in f.keys() : 

        source = torch.tensor(np.array(f[patient]['source']), dtype= torch.float32)
        RM = torch.tensor(np.array(f[patient]['RM']), dtype=torch.float32)

        RM_NRMSE.append(NRMSE(RM, source))

        RM_NMAE.append(NMAE(RM, source))

        RM_PSNR.append(PSNR(RM, source))


        directory = "/home/rmilhoud/SPECT_self_sup_denoising-main/VP_single_activity/Images/Runet_Runet_MSE_60_5_VP_sg_overfitted_" + patient + ".nii.gz"
        DATA_PATH = Path(directory)
        tensor = open_image(DATA_PATH)


        DATA_NRMSE.append(NRMSE(tensor,source))

        DATA_NMAE.append(NMAE(tensor,source))

        DATA_PSNR.append(PSNR(tensor,source))
    

    RM_NRMSE = torch.stack(RM_NRMSE, dim = 0)
    RM_NMAE = torch.stack(RM_NMAE, dim = 0)
    RM_PSNR = torch.stack(RM_PSNR, dim = 0)

    DATA_NRMSE = torch.stack(DATA_NRMSE, dim = 0)
    DATA_NMAE = torch.stack(DATA_NMAE, dim = 0)
    DATA_PSNR = torch.stack(DATA_PSNR, dim = 0)

    print(f"RM NRMSE : {RM_NRMSE.mean()}")
    print(f"RM NMAE : {RM_NMAE.mean()}")
    print(f"RM PSNR : {RM_PSNR.mean()}dB")
    print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
    print(f"DATA NRMSE : {DATA_NRMSE.mean()}")
    print(f"DATA NMAE : {DATA_NMAE.mean()}")
    print(f"DATA PSNR : {DATA_PSNR.mean()}dB")


#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~Local~Metrics~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
RM_VAA = {  'mask_liver.nii.gz' : [],
                    'mask_pancreas.nii.gz' : [],
                    'mask_spleen.nii.gz' : [],
                    'mask_gallbladder.nii.gz' : [],
                    'mask_kidney.nii.gz' : [],
                    #'mask_lesions.nii.gz' : []
                    }
RM_RC = {  'mask_liver.nii.gz' : [],
                    'mask_pancreas.nii.gz' : [],
                    'mask_spleen.nii.gz' : [],
                    'mask_gallbladder.nii.gz' : [],
                    'mask_kidney.nii.gz' : [],
                    #'mask_lesions.nii.gz' : []
                    }

DATA_VAA = {  'mask_liver.nii.gz' : [],
                    'mask_pancreas.nii.gz' : [],
                    'mask_spleen.nii.gz' : [],
                    'mask_gallbladder.nii.gz' : [],
                    'mask_kidney.nii.gz' : [],
                    #'mask_lesions.nii.gz' : []
                    }
DATA_RC = {  'mask_liver.nii.gz' : [],
                    'mask_pancreas.nii.gz' : [],
                    'mask_spleen.nii.gz' : [],
                    'mask_gallbladder.nii.gz' : [],
                    'mask_kidney.nii.gz' : [],
                    #'mask_lesions.nii.gz' : []
                    }

with h5py.File(VP_SG_PATH, 'r') as f :
    print(f[patient]['segmentation'].keys())
    for patient in f.keys() :

        source = torch.tensor(np.array(f[patient]['source']), dtype= torch.float32)
        RM = torch.tensor(np.array(f[patient]['RM']), dtype=torch.float32)

        directory = "/home/rmilhoud/SPECT_self_sup_denoising-main/VP_single_activity/Images/Runet_Runet_MSE_60_5_VP_sg_overfitted_" + patient + ".nii.gz"
        DATA_PATH = Path(directory)
        tensor = open_image(DATA_PATH)

        for mask in ['mask_liver.nii.gz','mask_pancreas.nii.gz','mask_spleen.nii.gz','mask_gallbladder.nii.gz','mask_kidney.nii.gz'] :

            if mask == 'mask_kidney.nii.gz' : 
                tensor_mask = torch.tensor(np.array(f[patient]['segmentation']['mask_kidney_right.nii.gz']),dtype=torch.float32) + torch.tensor(np.array(f[patient]['segmentation']['mask_kidney_left.nii.gz']),dtype=torch.float32)

            elif mask == 'mask_lesions.nii.gz' : 

                L = [torch.tensor(np.array(f[patient]['segmentation']['mask_lesion_0.nii.gz']), dtype = torch.float32),
                     torch.tensor(np.array(f[patient]['segmentation']['mask_lesion_1.nii.gz']), dtype = torch.float32),
                     torch.tensor(np.array(f[patient]['segmentation']['mask_lesion_2.nii.gz']), dtype = torch.float32),
                     torch.tensor(np.array(f[patient]['segmentation']['mask_lesion_3.nii.gz']), dtype = torch.float32),
                     torch.tensor(np.array(f[patient]['segmentation']['mask_lesion_4.nii.gz']), dtype = torch.float32)]
                L = torch.stack(L, dim=0)
                tensor_mask = torch.sum(L, dim = 0)
            else : 
                tensor_mask = torch.tensor(np.array(f[patient]['segmentation'][mask]), dtype=torch.float32)
            
            RM_VAA[mask].append(VAA(tensor_mask, RM, source))

            DATA_VAA[mask].append(VAA(tensor_mask, tensor, source))

            RM_RC[mask].append(RC(tensor_mask, RM, source))

            DATA_RC[mask].append(RC(tensor_mask, tensor, source))
    
    for mask in DATA_RC.keys() :

        RM_VAA[mask] = torch.stack(RM_VAA[mask], dim=0)
        RM_RC[mask] = torch.stack(RM_RC[mask], dim=0)
        DATA_VAA[mask] = torch.stack(DATA_VAA[mask], dim=0)
        DATA_RC[mask] = torch.stack(DATA_RC[mask], dim=0)

        print(f"_________________________{mask}____________________")
        print(f"RM VAA for {mask} is : {RM_VAA[mask].mean()}")
        print(f"RM RC for {mask} is {RM_RC[mask].mean()}")
        print("~~~~~~~~~~~~~~~~~~")
        print(f"DATA VAA for {mask} is : {DATA_VAA[mask].mean()}")
        print(f"DATA RC for {mask} is {DATA_RC[mask].mean()}")



            




