import torch
import time
import copy
from tqdm import tqdm
from pytomography.projectors.SPECT import SPECTSystemMatrix
from pytomography.metadata.SPECT import SPECTObjectMeta, SPECTProjMeta
from pytomography.transforms.SPECT import SPECTAttenuationTransform
from pytomography.likelihoods import PoissonLogLikelihood
from pytomography.projectors.SPECT import SPECTSystemMatrix
from pytomography.algorithms.preconditioned_gradient_ascent import OSEM
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_
import torch.autograd as autograd


def RMSE(img, ref):
    rmse = torch.sqrt(torch.mean((ref - img) ** 2))
    return rmse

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

def CNR(mask1, mask2, img):
    mu1 = torch.mean(img[mask1])
    mu2 = torch.mean(img[mask2])
    std1 = torch.std(img[mask1])
    std2 = torch.std(img[mask2])
    CNR = (mu1 - mu2) / std2
    return CNR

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


def local_RMSE(mask, img, src):
    return torch.sqrt(torch.sum((img[mask] - src[mask])**2) / torch.sum(mask))      # A verifié 

def local_NMAE(mask, img, src):
    return torch.mean(torch.abs(img[mask] - src[mask])) / torch.mean(torch.abs(src[mask]))

def RMS(mask, img):
    return torch.std(img[mask]) / torch.mean(img[mask])



