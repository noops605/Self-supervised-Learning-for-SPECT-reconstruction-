import pickle
import json
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import h5py
import SimpleITK as sitk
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

            RM_NRMSE = torch.stack(RM_NRMSE, dim = 0)
            RM_NMAE = torch.stack(RM_NMAE, dim = 0)
            RM_PSNR = torch.stack(RM_PSNR, dim = 0)

            return ({'RM_NRMSE' : RM_NRMSE, 'RM_NMAE' : RM_NMAE, 'RM_PSNR' : RM_PSNR})

        else : 
            directory = IMG_PATH + "patient_" + idx + ".nii.gz" #Here you see the form of the IMG_PATH that can be use
            DATA_PATH = Path(directory)
            tensor = open_image(DATA_PATH)


            DATA_NRMSE.append(NRMSE(tensor,source))

            DATA_NMAE.append(NMAE(tensor,source))

            DATA_PSNR.append(PSNR(tensor,source))
        

            DATA_NRMSE = torch.stack(DATA_NRMSE, dim = 0)
            DATA_NMAE = torch.stack(DATA_NMAE, dim = 0)
            DATA_PSNR = torch.stack(DATA_PSNR, dim = 0)

            return ({ NET_NAME + '_NRMSE' : DATA_NRMSE, NET_NAME + '_NMAE' : DATA_NMAE, NET_NAME + '_PSNR' : DATA_PSNR})


#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~Local~Metrics~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

def local_metrics( DATA_PATH, IMG_PATH, NET_NAME,  RM=False) :
    """Return a dict composed of the list of the local metrics (VAA, RC) for all patients,
    the mask used are : liver, pancreas, gallbladder and kidney (lesions are comming) 
    
    Args : 

    DATA_PATH (str) : The path to the data (where to find the source and RM results)
    IMG_PATH (str) : The output path of the net you want to evaluate (MUST BE TO THE FORM OF "IMG_PATHpatient_x.nii.gz")
    NET_NAME (str) : Name of your network
    RM (bool) : If you want to see the value of the metric for RM (IMG_Path is useless in that case)
    
    Returns : 
    
    dict : a dictionnary of list of metric results for each patient (metric : list(patient))
    """

    if RM :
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
        
    else : 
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
    dataset = HDF5Dataset(Path(DATA_PATH))

    L=sorted([str(k) for k in range (45)]) #this list is indexed the same way as the patients in the data

    for idx in L : 


        items = dataset.__getitem__(idx = int(idx))

        source = items["source"]

        if RM :
            RM_items = items["RM"]

        else :
            directory = IMG_PATH + 'patient_' + idx + ".nii.gz"
            DATA_PATH = Path(directory)
            tensor = open_image(DATA_PATH)

        for mask in ['mask_liver.nii.gz','mask_pancreas.nii.gz','mask_spleen.nii.gz','mask_gallbladder.nii.gz','mask_kidney.nii.gz'] :

            if mask == 'mask_kidney.nii.gz' : 
                idx_mask1 = items["masks_name"].index('mask_kidney_left.nii.gz')
                idx_mask2 = items["masks_name"].index('mask_kidney_right.nii.gz')
                tensor_mask = items["masks"][idx_mask1] + items["masks"][idx_mask2]

            elif mask == 'mask_lesions.nii.gz' : 
                None #this possibility is not done rn

            else : 
                idx_mask = items["masks_name"].index(mask)
                tensor_mask = items["masks"][idx_mask]
            
            if RM : 
                RM_VAA[mask].append(VAA(tensor_mask, RM_items, source))
                RM_RC[mask].append(RC(tensor_mask, RM_items, source))

            else :
                DATA_RC[mask].append(RC(tensor_mask, tensor, source))
                DATA_VAA[mask].append(VAA(tensor_mask, tensor, source))
    if RM : 
        for mask in RM_RC.keys() :

            RM_VAA[mask] = torch.stack(RM_VAA[mask], dim=0)
            RM_RC[mask] = torch.stack(RM_RC[mask], dim=0)

        return ({'RM_VAA' : RM_VAA, 'RM_RC' : RM_RC})
    else :
        for mask in DATA_RC.keys() :
            DATA_VAA[mask] = torch.stack(DATA_VAA[mask], dim=0)
            DATA_RC[mask] = torch.stack(DATA_RC[mask], dim=0)

        return({NET_NAME + '_VAA' : DATA_VAA, NET_NAME + '_RC' : DATA_RC})









