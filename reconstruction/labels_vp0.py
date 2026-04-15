import torch
import torch.nn as nn
from pathlib import Path
import SimpleITK as sitk
import numpy as np
import os
import nibabel as nib
def save_image(path,image_torch):
    r"""Save a PyTorch tensor as a SimpleITK image.
    
    :param str path: path to save the image file.
    :param torch.Tensor image_torch: image to save.
    """
    image_np = image_torch.cpu().numpy().astype(np.float32)
    image_itk = sitk.GetImageFromArray(image_np)
    sitk.WriteImage(image_itk, path)



COLON_DIR = Path("/home/rmilhoud/SPECT_self_sup_denoising-main/VP/0/segmentation/mask_colon.nii.gz")
LEFT_KIDNEY_DIR = Path("/home/rmilhoud/SPECT_self_sup_denoising-main/VP/0/segmentation/mask_kidney_left.nii.gz")
RIGHT_KIDNEY_DIR = Path("/home/rmilhoud/SPECT_self_sup_denoising-main/VP/0/segmentation/mask_kidney_right.nii.gz")
LIVER_DIR = Path("/home/rmilhoud/SPECT_self_sup_denoising-main/VP/0/segmentation/mask_liver.nii.gz")

colon_np = nib.load(str(COLON_DIR)).get_fdata()
left_kidney_np = nib.load(str(LEFT_KIDNEY_DIR)).get_fdata()
right_kidney_np = nib.load(str(RIGHT_KIDNEY_DIR)).get_fdata()
liver_np = nib.load(str(LIVER_DIR)).get_fdata()

colon_tensor = 4 * torch.tensor(colon_np, device = 'cpu', dtype = torch.float32)
colon_tensor = colon_tensor.transpose(0,2)

left_kidney_tensor = torch.tensor(left_kidney_np, device = 'cpu', dtype = torch.float32)
right_kidney_tensor = torch.tensor(right_kidney_np, device = 'cpu', dtype = torch.float32)
kidney_tensor = 3 * (left_kidney_tensor + right_kidney_tensor)
kidney_tensor = kidney_tensor.transpose(0,2)

liver_tensor = 2 * torch.tensor(liver_np, device = 'cpu', dtype = torch.float32)
liver_tensor = liver_tensor.transpose(0,2)

background_tensor = torch.zeros_like(colon_tensor)
background_tensor = background_tensor.transpose(0,2)

for x in range (11) : 
    for y in range (11) :
        for z in range (11) : 
            background_tensor[x+80, y+60, z+50] = 1

labels_tensor = background_tensor + liver_tensor + kidney_tensor + colon_tensor
print(labels_tensor.shape, labels_tensor.unique())

for x in range (128) : 
    for y in range (128) : 
        for z in range (128) :
            if labels_tensor[x,y,z] == 5. :
                print(x,y,z)

save_image("/home/rmilhoud/Workflow/reconstruction/labels.nii.gz", labels_tensor)