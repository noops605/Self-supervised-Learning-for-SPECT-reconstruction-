import pickle
import json
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import h5py
from pathlib import Path
from utils.DL_utils import NRMSE, NMAE, PSNR, VAA, RC
from utils.data_utils import save_image, open_image, HDF5Dataset
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~Global~Metrics~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
def global_metrics( DATA_PATH , IMG_PATH, NET_NAME  , RM = False ) :
    """
    Return a dict composed of the list of the global metrics (NRMSE, NMAE, PSNR) for all patients.
    
    Args : 
    DATA_PATH (str) : The path to the data (where to find the source and RM results)
    IMG_PATH (str) : The output path of the net you want to evaluate (MUST BE TO THE FORM OF "IMG_PATHpatient_x.nii.gz")
    NET_NAME (str) : Name of your network
    RM (bool) : If you want to see the value of the metric for RM (IMG_Path is useless in that case)
    
    Returns : 
    dict : a dictionnary of list of metric results for each patient (metric : list(patient))"""

    if RM : 
        RM_NRMSE = []
        RM_NMAE = []
        RM_PSNR = []
    else :
        DATA_NRMSE = []
        DATA_NMAE = []
        DATA_PSNR = []

    dataset = HDF5Dataset(Path(DATA_PATH))

    L=sorted([str(k) for k in range (45)]) #this list is indexed the same way as the patients in the data

    for idx in L : 

        items = dataset.__getitem__(idx = int(idx) )

        source = items["source"]

        if RM : 
            RM_items = items["RM"]

            RM_NRMSE.append(NRMSE(RM_items, source))

            RM_NMAE.append(NMAE(RM_items, source))

            RM_PSNR.append(PSNR(RM_items, source))



        else : 

            DATA_NRMSE_real = []
            DATA_NMAE_real = []
            DATA_PSNR_real = []

            for real in range (5) : 
                directory = IMG_PATH + "sample_patient_" + idx + "(" + str(real) + ").nii.gz"  #Here you see the form of the IMG_PATH that can be use
                DATA_PATH = Path(directory)
                tensor = open_image(DATA_PATH)


                DATA_NRMSE_real.append(NRMSE(tensor,source))

                DATA_NMAE_real.append(NMAE(tensor,source))

                DATA_PSNR_real.append(PSNR(tensor,source))
            

            DATA_NRMSE_real = torch.stack(DATA_NRMSE_real, dim = 0)
            DATA_NMAE_real = torch.stack(DATA_NMAE_real, dim = 0)
            DATA_PSNR_real = torch.stack(DATA_PSNR_real, dim = 0)

            DATA_NRMSE_real_mean = torch.mean(DATA_NRMSE_real)
            DATA_NRMSE_real_var = torch.var(DATA_NRMSE_real)

            DATA_NMAE_real_mean = torch.mean(DATA_NMAE_real)
            DATA_NMAE_real_var = torch.var(DATA_NMAE_real)

            DATA_PSNR_real_mean = torch.mean(DATA_PSNR_real)
            DATA_PSNR_real_var = torch.var(DATA_PSNR_real)

            DATA_NRMSE.append((DATA_NRMSE_real_mean,DATA_NRMSE_real_var))
            DATA_NMAE.append((DATA_NMAE_real_mean,DATA_NMAE_real_var))
            DATA_PSNR.append((DATA_PSNR_real_mean,DATA_PSNR_real_var))

    if RM : 
        RM_NRMSE = torch.stack(RM_NRMSE, dim = 0)
        RM_NMAE = torch.stack(RM_NMAE, dim = 0)
        RM_PSNR = torch.stack(RM_PSNR, dim = 0)

        return ({'RM_NRMSE' : RM_NRMSE, 'RM_NMAE' : RM_NMAE, 'RM_PSNR' : RM_PSNR})
    
    else :

        return ({ NET_NAME + '_NRMSE' : DATA_NRMSE, NET_NAME + '_NMAE' : DATA_NMAE, NET_NAME + '_PSNR' : DATA_PSNR})