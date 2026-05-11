import torch
import numpy as np
import matplotlib.pyplot as plt
import h5py
import SimpleITK as sitk
from pathlib import Path
import pandas as pd
from reconstruction.metric_extract_VP_sg import global_metrics, local_metrics


DATA_PATH = '/home/rmilhoud/SPECT_self_sup_denoising-main/VP_single_activity/test.h5'
IMG_PATH = ['/home/rmilhoud/SPECT_self_sup_denoising-main/VP_single_activity/Images/Runet_Runet_MSE_60_5_VP_sg',
            '/home/rmilhoud/SPECT_self_sup_denoising-main/VP_single_activity/Images/Runet_Runet_MSE_6020_VP_sg_overfitted_',
            '/home/rmilhoud/SPECT_self_sup_denoising-main/VP_single_activity/Images/Runet_Runet_MSE_60_5_VP_sg_overfitted_']
NET_NAME = [ 'Runet_Runet_MSE','Runet_Runet_MSE_5','Runet_Runet_MSE_20']

def global_metric_table(DATA_PATH, IMG_PATH, NET_NAME): 
    #Generating the table of choosen Data reconstruction compare to Osem reconstruction

    global_dict_data = []

    for k in range (len(IMG_PATH)) :
        global_dict_data.append(global_metrics(DATA_PATH = DATA_PATH, IMG_PATH = IMG_PATH[k], NET_NAME=NET_NAME[k]))
    global_dict_RM = global_metrics(DATA_PATH = DATA_PATH, IMG_PATH = None, NET_NAME=None, RM = True)

    reconstructor_list = NET_NAME + ['RM']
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
        for i, recon in enumerate(reconstructor_list):
            if recon == 'RM':
                metric_values.append(float(torch.mean(global_dict_RM['RM_' + metric])))
            else:
                metric_values.append(float(torch.mean(global_dict_data[i][recon + '_' + metric])))

            


    dataframe_global_dict = { 'metric' : L_metric_dataframe,
                            'reconstructor' : L_recon_dataframe,
                            'values' : metric_values}

    df = pd.DataFrame(dataframe_global_dict)
    table = df.pivot_table(index='metric',
                        columns='reconstructor',
                        values='values')
    return table

print(global_metric_table(DATA_PATH, IMG_PATH, NET_NAME))





def local_metric_table(DATA_PATH, IMG_PATH, NET_NAME): 
    #Generating the table of choosen Data reconstruction compare to Osem reconstruction

    local_dict_data = []
    for k in range (len(IMG_PATH)) :
        local_dict_data.append(local_metrics(DATA_PATH = DATA_PATH, IMG_PATH = IMG_PATH[k], NET_NAME=NET_NAME[k]))
    local_dict_RM = local_metrics(DATA_PATH = DATA_PATH, IMG_PATH = None, NET_NAME=None,  RM = True)
    
    reconstructor_list = NET_NAME + ['RM']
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

        for i, recon in enumerate(reconstructor_list):
            for organ in organ_list:
                if recon == 'RM':
                    metric_values.append(float(torch.mean(local_dict_RM['RM_' + metric]['mask_' + organ + '.nii.gz'])))
                else:
                    metric_values.append(float(torch.mean(local_dict_data[i][NET_NAME[i] + '_' + metric]['mask_' + organ + '.nii.gz'])))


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

print(local_metric_table(DATA_PATH, IMG_PATH, NET_NAME))

def dataframe_to_latex(df):
    return df.to_latex(index=True, 
                       escape=False, 
                       column_format='|' + 'c|' * (len(df.columns) + 1),
                       bold_rows=True)

print(dataframe_to_latex(global_metric_table(DATA_PATH, IMG_PATH, NET_NAME)))







