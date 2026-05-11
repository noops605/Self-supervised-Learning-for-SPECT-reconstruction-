import torch
import numpy as np
import matplotlib.pyplot as plt
import h5py
import SimpleITK as sitk
from pathlib import Path
import pandas as pd
from reconstruction.metric_extract_VP_sg import global_metrics, local_metrics


DATA_PATH = '/home/rmilhoud/SPECT_self_sup_denoising-main/VP_single_activity/test.h5'
IMG_PATH = '/home/rmilhoud/SPECT_self_sup_denoising-main/VP_single_activity/Images/Runet_Runet_MSE_60_5_VP_sg_overfitted_'
NET_NAME = 'Runet_Runet_MSE'

def local_metric_table(DATA_PATH, IMG_PATH, NET_NAME): 
    #Generating the table of choosen Data reconstruction compare to Osem reconstruction

    global_dict_data = global_metrics(DATA_PATH = DATA_PATH, IMG_PATH = IMG_PATH, NET_NAME=NET_NAME)
    global_dict_RM = global_metrics(DATA_PATH = DATA_PATH, IMG_PATH = None, NET_NAME=None, RM = True)

    reconstructor_list = [NET_NAME, 'RM']
    metric_list = ['PSNR', 'NRMSE', 'NMAE']

    n_metrics = len(metric_list)
    n_recon = len(reconstructor_list)


    L_metric_dataframe = []
    L_recon_dataframe = []

    for metric in metric_list:
        for recon in reconstructor_list:
            L_metric_dataframe.append(metric)
            L_recon_dataframe.append(recon)


    metric_values = []
    for metric in metric_list:
        for recon in reconstructor_list:
            if recon == 'RM':
                metric_values.append(float(torch.mean(global_dict_RM['RM_' + metric])))
            else:
                metric_values.append(float(torch.mean(global_dict_data[recon + '_' + metric])))

            


    dataframe_global_dict = { 'metric' : L_metric_dataframe,
                            'reconstructor' : L_recon_dataframe,
                            'values' : metric_values}

    df = pd.DataFrame(dataframe_global_dict)
    table = df.pivot_table(index='metric',
                        columns='reconstructor',
                        values='values')
    return table

print(local_metric_table(DATA_PATH, IMG_PATH, NET_NAME))





def local_metric_table_local(DATA_PATH, IMG_PATH, NET_NAME): 
    #Generating the table of choosen Data reconstruction compare to Osem reconstruction

    local_dict_data = local_metrics(DATA_PATH = DATA_PATH, IMG_PATH = IMG_PATH, NET_NAME=NET_NAME)
    local_dict_RM = local_metrics(DATA_PATH = DATA_PATH, IMG_PATH = None, NET_NAME=None,  RM = True)
    
    reconstructor_list = [NET_NAME, 'RM']
    organ_list = ['liver', 'kidney', 'spleen', 'gallbladder']
    metric_list = ['VAA', 'RC']
    table_list = []

    for metric in metric_list:

        L_recon_dataframe = []
        L_organ_dataframe = []

        for recon in reconstructor_list:
            for organ in organ_list:
                L_recon_dataframe.append(recon)
                L_organ_dataframe.append(organ)
        
        metric_values = []

        for recon in reconstructor_list:
            for organ in organ_list:
                if recon == 'RM':
                    metric_values.append(float(torch.mean(local_dict_RM['RM_' + metric]['mask_' + organ + '.nii.gz'])))
                else:
                    metric_values.append(float(torch.mean(local_dict_data[ NET_NAME + '_' + metric]['mask_' + organ + '.nii.gz'])))

                    
        dataframe_local_dict = {'reconstructor' : L_recon_dataframe,
                                'organ' : L_organ_dataframe,
                                'values' : metric_values}

        df = pd.DataFrame(dataframe_local_dict)
        table = df.pivot_table(index='organ',
                            columns='reconstructor',
                            values='values')
        table_list.append(table)

    df1 = table_list[0]
    df2 = table_list[1]

    df1 = df1.add_prefix('VAA_')
    df2 = df2.add_prefix('RC_')

    final_table = pd.concat([df1, df2], axis=1)

    return final_table

print(local_metric_table_local(DATA_PATH, IMG_PATH, NET_NAME))








