import pickle
import json
import sys
import pandas as pd
import torch
import numpy as np
import matplotlib.pyplot as plt
import h5py
from pathlib import Path
from utils.data_utils import open_image 
from reconstruction.Metrics_VP import CNR, RC, CRC
from reconstruction.metrics_views_VP_sg import dataframe_to_latex

L = np.array(['Liver', 'Kidney', 'Colon'])
tensor = torch.tensor([1, 2, 1, 4, 1])
print(tensor[tensor == 1])

data ="/home/rmilhoud/SPECT_self_sup_denoising-main/VP/0/Images/ResNet133_Runet_MSE_800_VP0.nii.gz"
data2 = "/home/rmilhoud/SPECT_self_sup_denoising-main/VP/0/Images/ResNetscale_Runet_MSE_800_VP0.nii.gz"
data3 = "/home/rmilhoud/SPECT_self_sup_denoising-main/VP/0/Images/Runet_Runet_MSE_800_VP0.nii.gz"

osem = "/home/rmilhoud/SPECT_self_sup_denoising-main/VP/0/Images/OSEM_VP0.nii.gz"

name = data.split("/")[-1].split(".nii.gz")[0]
name2 = data2.split("/")[-1].split(".nii.gz")[0]
name3 = data3.split("/")[-1].split(".nii.gz")[0]
def metric_from_images(data, metric) :
    img = open_image(data)
    source = open_image("/home/rmilhoud/SPECT_self_sup_denoising-main/VP/0/source.nii.gz")
    labels_organs = open_image("/home/rmilhoud/Workflow/reconstruction/labelsVP0.nii.gz")
    L = np.array(['Liver', 'Kidney', 'Colon'])
    DATA_metric = {"Liver": [], "Kidney": [], "Colon": []}
    for k, name in enumerate(L):
        region = k + 2
        if metric == "RC" :
            DATA_metric[name].append(RC(img, region, labels_organs, source))
        elif metric == "CRC" :
            DATA_metric[name].append(CRC(img, region, labels_organs, source))
    return DATA_metric
print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~CRC Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")

CRC_data = metric_from_images(data, "CRC")
CRC_data2 = metric_from_images(data2, "CRC")
CRC_data3 = metric_from_images(data3, "CRC")
CRC_osem = metric_from_images(osem, "CRC")

reconstructor_list = [name, name2, name3, "Osem"]

organ_list = ['Liver', 'Kidney', 'Colon']

L_recon_dataframe = []
L_organ_dataframe = []

for recon in reconstructor_list:
    for organ in organ_list:
        L_recon_dataframe.append(recon)
        L_organ_dataframe.append(organ)

CRC_values = []

for recon in reconstructor_list:
    for organ in organ_list : 
        if recon == "Osem" :
            CRC_values.append(float(CRC_osem[organ][0]))
        elif recon == name : 
            CRC_values.append(float(CRC_data[organ][0]))
        elif recon == name2 : 
            CRC_values.append(float(CRC_data2[organ][0]))
        elif recon == name3 : 
            CRC_values.append(float(CRC_data3[organ][0]))

dataframe_local_dict = {'reconstructor' : L_recon_dataframe,
                        'organ' : L_organ_dataframe,
                        'values' : CRC_values}

df = pd.DataFrame(dataframe_local_dict)

table = df.pivot_table(index='organ',
                    columns='reconstructor',
                    values='values')
print(table)
print(dataframe_to_latex(table, caption="CRC values for different reconstructions and organs", label="tab:crc_values", float_format="%.4f"))


#----------------------------------------------------------------------------------------------------------------------------------------------#



print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~CNR Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")

#start the data at the second element to ignore the value for the first two iterations where the metric is not significative

#start = 10 
#liver = np.array(data['1'][start:])
#kidney = np.array(data['2'][start:])
#colon = np.array(data['3'][start:])

#sphere2_1 = np.array(data2['1'])
#sphere2_2 = np.array(data2['2'])
#sphere2_3 = np.array(data2['3'])
#sphere2_4 = np.array(data2['4'])

#derive1_1 = np.gradient(liver)
#derive1_2 = np.gradient(kidney)
#derive1_3 = np.gradient(colon)

#sigma = 0.3


#derive2_1 = np.gradient(sphere2_1)
#derive2_2 = np.gradient(sphere2_2)
#derive2_3 = np.gradient(sphere2_3)
#derive2_4 = np.gradient(sphere2_4)

#plt.figure(figsize=(20, 10))
#plt.subplot(2,2,1)
#plt.plot(np.arange(start, len(derive1_1)+ start),derive1_1, label='Runet_Runet_OSEM_MSE_400', color = 'r')
#plt.plot(derive2_1, label='ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color = 'b')
#plt.xlabel('Liver')
#plt.ylabel('CNR gradient Value')
#plt.grid()
#plt.subplot(2,2,2)
#plt.plot(np.arange(start, len(derive1_2)+ start),derive1_2, label='Runet_Runet_OSEM_MSE_400', color = 'r')
#plt.plot(derive2_2, label='ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color = 'b')
#plt.xlabel('Kidney')
#plt.ylabel('CNR gradient Value')
#plt.grid()
#plt.subplot(2,2,3)
#plt.plot(np.arange(start, len(derive1_3)+ start),derive1_3, label='Runet_Runet_OSEM_MSE_400', color = 'r')
#plt.plot(derive2_3, label='ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color = 'b')
#plt.xlabel('Colon')
#plt.ylabel('CNR gradient Value')
#plt.suptitle('CNR gradient Value vs Iteration')
#plt.legend()
#plt.grid()
#plt.show()


#----------------------------------------------------------------------------------------------------------------------------------------------#



print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~RC Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
RC_data = metric_from_images(data, "RC")
RC_data2 = metric_from_images(data2, "RC")
RC_data3 = metric_from_images(data3, "RC")
RC_osem = metric_from_images(osem, "RC")

L1 = np.array([RC_data['Liver'][0], RC_data['Kidney'][0], RC_data['Colon'][0]])
L2 = np.array([RC_data2['Liver'][0], RC_data2['Kidney'][0], RC_data2['Colon'][0]])
L3 = np.array([RC_data3['Liver'][0], RC_data3['Kidney'][0], RC_data3['Colon'][0]])
Losem = np.array([RC_osem['Liver'][0], RC_osem['Kidney'][0], RC_osem['Colon'][0]])

reconstructor_list = [name, name2, name3, "Osem"]

organ_list = ['Liver', 'Kidney', 'Colon']

L_recon_dataframe = []
L_organ_dataframe = []

for recon in reconstructor_list:
    for organ in organ_list:
        L_recon_dataframe.append(recon)
        L_organ_dataframe.append(organ)

RC_values = []

for recon in reconstructor_list:
    for organ in organ_list : 
        if recon == "Osem" :
            RC_values.append(float(RC_osem[organ][0]))
        elif recon == name : 
            RC_values.append(float(RC_data[organ][0]))
        elif recon == name2 : 
            RC_values.append(float(RC_data2[organ][0]))
        elif recon == name3 : 
            RC_values.append(float(RC_data3[organ][0]))

dataframe_local_dict = {'reconstructor' : L_recon_dataframe,
                        'organ' : L_organ_dataframe,
                        'values' : RC_values}

df = pd.DataFrame(dataframe_local_dict)

table = df.pivot_table(index='organ',
                    columns='reconstructor',
                    values='values')
print(table)
print(dataframe_to_latex(table, caption="RC values for different reconstructions and organs", label="tab:rc_values", float_format="%.4f"))


#----------------------------------------------------------------------------------------------------------------------------------------------#
sys.exit()

data = open_image("/home/rmilhoud/SPECT_self_sup_denoising-main/VP/0/Images/NRMSE_Runet_Runet_MSE_400_VP0_neighboor_noTranspose.nii.gz")
data2 = open_image("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Images/NRMSE_ResNet_Runet_RegularisationLoss_400_IEC_ExpV4.nii.gz")

print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~NRMSE Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")

plt.figure(figsize=(10, 5))
plt.plot(data, label='NRMSE ResNet_Runet_RegularisationLoss_400_IEC_Exp', color = 'b')
#plt.plot(data2, label='NRMSE ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color = 'r')
plt.xlabel('Iteration')
plt.ylabel('NRMSE Value')
plt.title('NRMSE Value vs Iteration')
plt.legend()
plt.grid()
plt.show()


#----------------------------------------------------------------------------------------------------------------------------------------------#


data = torch.load(
    "/home/rmilhoud/SPECT_self_sup_denoising-main/VP_single_activity/Metrics/loss_Runet_Runet_MSE_60_5_VP_sg.pth",
    map_location='cpu'
)
print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~Loss Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
np_data = np.array(data)
block_size = 150
num_blocks = len(np_data) // block_size
for i in range(num_blocks):
    start = i * block_size
    end = start + block_size
    block = np_data[start:end]
    argmax_local = np.argmax(block)
    print(f"Block {i} — argmax index in block: {argmax_local}")
plt.figure(figsize=(10, 5))
# Courbe de la loss
plt.plot(data, label='Loss Runet_Runet_MSE_60_VP_sg', color='b')
# Points rouges aux itérations multiples de 115
indices = np.arange(len(data))
mask94 = indices % 94 == 0
mask91 = indices % 91 == 0
plt.scatter(indices[mask94], np.array(data)[mask94], color='r', s=25, label='Every 94 iterations')
plt.scatter(indices[mask91], np.array(data)[mask91], color='g', s=25, label='Every 91 iterations')
plt.xlabel('Iteration')
plt.ylabel('Loss Value')
plt.title('Loss Value vs Iteration')
plt.legend()
plt.grid()
plt.show()