import torch
import math
import numpy as np
import SimpleITK as sitk

# IMPORTANT : the image (when F2 on vv) is displayed as follows [depth-cross-arrow, width-right-to-left, height-up]
# IMPORTANT : the image in the source file is displayed as follows [width-right-to-left, height-up, depth-cross-arrow]
# NOT ANYMORE BCS TRANSPOSED

def load_mha_as_torch(path, device):
    r"""Load a .mha file and return it as a torch tensor on the given device.
    Returns the tensor.
    
    :param str path: path to the .mha file.
    :param torch.device device: device to load the tensor on.
    """
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img)
    tensor = torch.from_numpy(arr).float().to(device)
    return tensor

r"""IMPORTANT : Note that the following metrics are defined for the phantom patient IEC.
"""

def rescale(recon, labels, src):
    r"""Rescale the reconstructed image to match the mean of the source image in the background region.
    Returns the rescaled image.
    
    :param torch.Tensor recon: reconstructed image.
    :param torch.Tensor labels: labels of the image.
    :param torch.Tensor src: source image.
    """
    bg_mask = labels == 1

    scale = src[bg_mask].mean() / recon[bg_mask].mean()
    recon_scale = recon * scale

    return recon_scale

def CNR(recon, sphere_label, labels):
    r"""Compute the Contrast-to-Noise Ratio (CNR) of a reconstructed image depending on the sphere label chosen.
    Returns the CNR value.

    :param torch.Tensor recon: reconstructed image.
    :param int sphere_label: label of the sphere in the image.
    :param torch.Tensor labels: labels of the image.
    """
    bg = recon[labels == 1]
    sp = recon[labels == sphere_label]

    mean_bg = bg.mean()
    std_bg = bg.std()
    mean_sp = sp.mean()

    cnr = torch.abs(mean_sp - mean_bg) / (std_bg + 1e-08)
    return cnr.item()

def NRMSE(recon, labels, src):
    r"""Compute the Normalized Root Mean Square Error (NRMSE) of a reconstructed image.
    Returns the NRMSE value.

    :param torch.Tensor recon: reconstructed image.
    :param torch.Tensor labels: labels of the image.
    :param torch.Tensor src: source image.
    """
    recon_scale = rescale(recon, labels, src)

    somme = torch.sum(torch.abs(src))
    loss = torch.nn.MSELoss()
    mse = loss(src, recon_scale)

    nrmse = mse / somme

    return nrmse.item()

def RC(recon, sphere_label, labels, src):
    r"""Compute the Recovery Coefficient (RC) of the reconstructed image depending on the sphere label chosen.
    Returns the RC value for the sphere.

    :param torch.Tensor recon: reconstructed image.
    :param int sphere_label: label of the sphere in the image.
    :param torch.Tensor labels: labels of the image.
    :param torch.Tensor src: source image.
    """
    recon_scale = rescale(recon, labels, src)
    mean_rec = recon_scale[labels == sphere_label].mean()
    mean_src = src[labels == sphere_label].mean()

    rc = mean_rec / (mean_src + 1e-08)

    return rc.item()

def CRC(recon, sphere_label, labels, src):
    r"""Compute the Contrast Recovery Coefficient (CRC) of a reconstructed image depending on the sphere label chosen.
    Returns the CRC value for the sphere.

    :param torch.Tensor recon: reconstructed image.
    :param int sphere_label: label of the sphere in the image.
    :param torch.Tensor labels: labels of the image.
    :param torch.Tensor src: source image.
    """
    recon = rescale(recon, labels, src)
    bg = recon[labels == 1]
    sp = recon[labels == sphere_label]

    mean_bg = bg.mean()
    mean_sp = sp.mean()

    bg_src = src[labels == 1]
    sp_src = src[labels == sphere_label]

    mean_bg_src = bg_src.mean()
    mean_sp_src = sp_src.mean()

    diff_recon = mean_sp - mean_bg
    diff_src = mean_sp_src - mean_bg_src

    crc_absolute = diff_recon / (diff_src + 1e-08)

    crc = ((mean_sp / (mean_bg + 1e-08)) - 1) / ((mean_sp_src / (mean_bg_src + 1e-08)) - 1)

    return (crc.item(), crc_absolute.item())