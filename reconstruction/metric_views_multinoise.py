import torch
import numpy as np
import matplotlib.pyplot as plt
import h5py
from pathlib import Path
import pandas as pd
from reconstruction.metric_extract_multinoise import global_metrics

noise = 10
img_path = "/home/rmilhoud/SPECT_self_sup_denoising-main/multinoise/OSEM_reconstructed/" + str(noise) + "/OSEM_recon_RuNet_PURE_multinoise_g10_50"
data_path = "/home/rmilhoud/SPECT_self_sup_denoising-main/multinoise/test/" + str(noise) + ".h5"
net_name = "OSEM_recon_RuNet_PURE_50"

metric_dict = global_metrics(DATA_PATH = data_path, IMG_PATH = img_path , NET_NAME = net_name)
rm_dict = global_metrics(DATA_PATH = data_path, IMG_PATH = img_path , NET_NAME = net_name, RM = True)

NRMSE_MEAN = []
NRMSE_VAR = []

PSNR_MEAN = []
PSNR_VAR = []


for idx in range(45) : 
    nrmse_mean_idx = metric_dict[net_name + "_NRMSE"][idx][0]
    nrmse_var_idx = metric_dict[net_name + "_NRMSE"][idx][1]

    psnr_mean_idx = metric_dict[net_name + "_PSNR"][idx][0]
    psnr_var_idx = metric_dict[net_name + "_PSNR"][idx][1]

    NRMSE_MEAN.append(nrmse_mean_idx)
    NRMSE_VAR.append(nrmse_var_idx)

    PSNR_MEAN.append(psnr_mean_idx)
    PSNR_VAR.append(psnr_var_idx)

NRMSE_MEAN = torch.stack(NRMSE_MEAN)
NRMSE_VAR = torch.stack(NRMSE_VAR)

PSNR_MEAN = torch.stack(PSNR_MEAN)
PSNR_VAR = torch.stack(PSNR_VAR)

print("NRMSE :")
print(f"NET MEAN_MEAN : {torch.mean(NRMSE_MEAN)} | RM MEAN_MEAN : {torch.mean(rm_dict["RM_NRMSE"])}")
print(f"NET MEAN_VAR : {torch.mean(NRMSE_VAR)}")

print("PSNR :")
print(f"NET MEAN_MEAN : {torch.mean(PSNR_MEAN)} | RM MEAN_MEAN : {torch.mean(rm_dict["RM_PSNR"])}")
print(f"NET MEAN_VAR : {torch.mean(PSNR_VAR)}")