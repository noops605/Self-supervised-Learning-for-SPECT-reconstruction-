import pickle
import json
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import h5py
from pathlib import Path



L = np.array(['Liver', 'Kidney', 'Colon'])
data = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/VP/0/Metrics/crc_Runet_Runet_MSE_400_VP0_neighboor_noTranspose.pth", map_location='cpu')
#data2 = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/crc_ResNet_Runet_RegularisationLoss_400_IEC_ExpV4.pth", map_location='cpu')
osem = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/VP/0/Metrics/crc_OsemVP0.pth", map_location='cpu')

print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~CRC Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")

L1 = np.array([data['1'][399], data['2'][399], data['3'][399]])
#L2 = np.array([0, 0, data2['4'][349], data2['3'][399], data2['2'][399], data2['1'][399]])
Losem = np.array([osem['1'][0], osem['2'][0], osem['3'][0]])

# scatter
#plt.scatter(L, L2, label='CRC ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color='b')

plt.figure(figsize=(8, 5))

plt.scatter(L, L1, label='CRC DoubleRunet_MSE_400_neighboor_noTranspose', color='red')
plt.scatter(L, Losem, label='CRC Osem', color='blue')

plt.xlabel('Organ')
plt.ylabel('CRC Value')

ymin, ymax = plt.ylim()
step = 0.005
plt.yticks(np.arange(0.9, 1.2, 10*step))
plt.gca().set_yticks(np.arange(0.9, 1.2, step), minor=True)

plt.grid(which = 'major',axis='y', linestyle='-', alpha=0.7)
plt.grid(which = 'minor',axis='y', linestyle='--', alpha=0.3)

plt.legend()

plt.tight_layout()
plt.show()

#----------------------------------------------------------------------------------------------------------------------------------------------#


data = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/VP/0/Metrics/cnr_Runet_Runet_MSE_400_VP0_neighboor_noTranspose.pth", map_location='cpu')
data2 = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/cnr_ResNet_Runet_RegularisationLoss_400_IEC_ExpV4.pth", map_location='cpu')
osem = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/VP/0/Metrics/cnr_OsemVP0.pth", map_location='cpu')

print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~CNR Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
#start the data at the second element to ignore the value for the first two iterations where the metric is not significative

start = 10 
liver = np.array(data['1'][start:])
kidney = np.array(data['2'][start:])
colon = np.array(data['3'][start:])

#sphere2_1 = np.array(data2['1'])
#sphere2_2 = np.array(data2['2'])
#sphere2_3 = np.array(data2['3'])
#sphere2_4 = np.array(data2['4'])

derive1_1 = np.gradient(liver)
derive1_2 = np.gradient(kidney)
derive1_3 = np.gradient(colon)

sigma = 0.3


#derive2_1 = np.gradient(sphere2_1)
#derive2_2 = np.gradient(sphere2_2)
#derive2_3 = np.gradient(sphere2_3)
#derive2_4 = np.gradient(sphere2_4)

plt.figure(figsize=(20, 10))
plt.subplot(2,2,1)
plt.plot(np.arange(start, len(derive1_1)+ start),derive1_1, label='DoubleRunet_MSE_400_neighboor_noTranspose', color = 'r')
#plt.plot(derive2_1, label='ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color = 'b')
plt.xlabel('Liver')
plt.ylabel('CNR gradient Value')
plt.grid()
plt.subplot(2,2,2)
plt.plot(np.arange(start, len(derive1_2)+ start),derive1_2, label='DoubleRunet_MSE_400_neighboor_noTranspose', color = 'r')
#plt.plot(derive2_2, label='ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color = 'b')
plt.xlabel('Kidney')
plt.ylabel('CNR gradient Value')
plt.grid()
plt.subplot(2,2,3)
plt.plot(np.arange(start, len(derive1_3)+ start),derive1_3, label='DoubleRunet_MSE_400_neighboor_noTranspose', color = 'r')
#plt.plot(derive2_3, label='ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color = 'b')
plt.xlabel('Colon')
plt.ylabel('CNR gradient Value')
plt.suptitle('CNR gradient Value vs Iteration')
plt.legend()
plt.grid()
plt.show()


#----------------------------------------------------------------------------------------------------------------------------------------------#


data = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/VP/0/Metrics/rc_Runet_Runet_MSE_400_VP0_neighboor_noTranspose.pth", map_location='cpu')
data2 = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/rc_ResNet_Runet_RegularisationLoss_400_IEC_ExpV4.pth", map_location='cpu')
osem = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/VP/0/Metrics/rc_OsemVP0.pth", map_location='cpu')

print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~RC Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")

L1 = np.array([data['1'][399], data['2'][399], data['3'][399]])
#L2 = np.array([0, 0, data2['4'][349], data2['3'][399], data2['2'][399], data2['1'][399]])
Losem = np.array([osem['1'][0], osem['2'][0], osem['3'][0]])

# scatter
#plt.scatter(L, L2, label='CRC ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color='b')

plt.figure(figsize=(8, 5))

plt.scatter(L, L1, label='CRC DoubleRunet_MSE_400_neighboor_noTranspose', color='red')
plt.scatter(L, Losem, label='CRC Osem', color='blue')

plt.xlabel('Organ')
plt.ylabel('CRC Value')

ymin, ymax = plt.ylim()
step = 0.005
plt.yticks(np.arange(0.9, 1.2, 10*step))
plt.gca().set_yticks(np.arange(0.9, 1.2, step), minor=True)

plt.grid(which = 'major',axis='y', linestyle='-', alpha=0.7)
plt.grid(which = 'minor',axis='y', linestyle='--', alpha=0.3)

plt.legend()

plt.tight_layout()
plt.show()


#----------------------------------------------------------------------------------------------------------------------------------------------#


data = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/VP/0/Metrics/nrmse_Runet_Runet_MSE_400_VP0_neighboor_noTranspose.pth", map_location='cpu')
data2 = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/nrmse_ResNet_Runet_RegularisationLoss_400_IEC_ExpV4.pth", map_location='cpu')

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