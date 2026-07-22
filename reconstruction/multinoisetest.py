import torch
import numpy as np
import h5py
from pathlib import Path 

path = Path("/home/rmilhoud/SPECT_self_sup_denoising-main/multinoise/train/1.h5")

with h5py.File(path, "r") as f : 
    print (f["sample_patient_1"]["proj_no_noise"].shape)

test = torch.ones(5,120,128,128)
split = torch.split(test,1)
print(len(split))
print(split[0].shape)