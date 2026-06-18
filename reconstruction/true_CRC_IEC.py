import matplotlib.pyplot as plt
import torch
import SimpleITK as sitk
from pathlib import Path
from reconstruction.Metrics_IEC import CRC, RC
from utils.data_utils import open_image
names = ["ResNetscale_Runet_MSE_400_IEC_Exp", "Runet_Runet_MSE_400_IEC_Exp", "ResNet133scale_Runet_MSE_400_IEC_Exp", "OSEM_IEC"]

for name in names : 
    path_recon = Path("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Images/" + name + ".nii.gz")
    path_src =Path("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/source_4mm.mha")
    path_labels = Path("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/labels_4mm.mha")

    def img_to_crc(path_recon, sphere_label, path_src, path_labels):
        r"""Compute the Contrast Recovery Coefficient (CRC) of a reconstructed image depending on the sphere label chosen.
        Returns the CRC value for the sphere.

        :param str path_recon: path to the reconstructed image.
        :param str path_labels: path to the labels of the image.
        :param str path_src: path to the source image.
        :param int sphere_label: label of the sphere in the image.
        """
        recon = open_image(path_recon)
        src = open_image(path_src)
        labels = open_image(path_labels)
        crc, crc_abs = CRC(recon, sphere_label, labels, src)
        rc = RC(recon, sphere_label, labels, src)
        return crc, crc_abs, rc

    data_crc = {'1' : [], '2' : [], '3' : [], '4' : []}
    data_crc_absolute = {'1' : [], '2' : [], '3' : [], '4' : []}
    data_rc = {'1' : [], '2' : [], '3' : [], '4' : []}
    directory = Path("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics")
    crc_file = "crc_" + name + ".pth"
    crc_absolute_file = "crc_absolute_" + name + ".pth"
    rc_file = "rc_" + name + ".pth"
    for k in range(4) : 
        sphere_label = k + 2
        crc, crc_abs, rc = img_to_crc(path_recon, sphere_label, path_src, path_labels)
        data_crc[str(k + 1)] = crc
        data_crc_absolute[str(k + 1)] = crc_abs
        data_rc[str(k + 1)] = rc
    torch.save(data_crc, directory / crc_file)
    torch.save(data_crc_absolute, directory / crc_absolute_file)
    torch.save(data_rc, directory / rc_file)