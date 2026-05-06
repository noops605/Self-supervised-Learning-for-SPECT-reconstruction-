import pickle
import json
import sys
import nibabel as nib
import torch
import numpy as np
import matplotlib.pyplot as plt
import h5py
import SimpleITK as sitk
from pathlib import Path
from torch.utils.data import DataLoader

def save_image(path,image_torch):
    image_np = image_torch.cpu().numpy()
    image_itk = sitk.GetImageFromArray(image_np)
    sitk.WriteImage(image_itk, path)

def split_list(alist, wanted_parts=1):
    length = len(alist)
    return [ alist[i*length // wanted_parts: (i+1)*length // wanted_parts] 
             for i in range(wanted_parts) ]

L = [k for k in range(20)]
tensor = torch.ones((10,5,5,5))
tensor = tensor.split(10, dim=0)
path = Path("/home/rmilhoud/SPECT_self_sup_denoising-main/VP_single_activity/test.h5")
with h5py.File(path, "r") as f :
    for patient in f.keys() :
        data = np.array(f[patient]['source'])

        out = Path("/home/rmilhoud/SPECT_self_sup_denoising-main/VP_single_activity/Images") / f"source_{patient}.nii.gz"
        save_image(out, torch.tensor(data))
    sys.exit()


L = np.array([4.2, 9.2, 20.6, 44.6, 92, 212.2])
data = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/crc_ResNet3D_Runet_MSE_350_IEC_Exp.pth", map_location='cpu')
data2 = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/crc_ResNet_Runet_RegularisationLoss_400_IEC_ExpV4.pth", map_location='cpu')
osem = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/crc_Osem.pth", map_location='cpu')

print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~CRC Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")

L1 = np.array([0, 0, data['4'][349], data['3'][349], data['2'][349], data['1'][349]])
L2 = np.array([0, 0, data2['4'][349], data2['3'][399], data2['2'][399], data2['1'][399]])
Losem = np.array([0, 0, osem['4'][0], osem['3'][0], osem['2'][0], osem['1'][0]])

# coeffs
coeffs1 = [[(L1[k]-L1[k+1])/(L[k]-L[k+1]),
            L1[k] - L[k]*(L1[k]-L1[k+1])/(L[k]-L[k+1])]
           for k in range(len(L)-1)]

coeffs2 = [[(L2[k]-L2[k+1])/(L[k]-L[k+1]),
            L2[k] - L[k]*(L2[k]-L2[k+1])/(L[k]-L[k+1])]
           for k in range(len(L)-1)]

coeffsosem = [[(Losem[k]-Losem[k+1])/(L[k]-L[k+1]),
            Losem[k] - L[k]*(Losem[k]-Losem[k+1])/(L[k]-L[k+1])]
           for k in range(len(L)-1)]

lin_L = np.linspace(0, max(L), int(max(L)*10))

plt.figure(figsize=(10, 5))

# scatter
plt.scatter(L, L2, label='CRC ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color='b')
plt.scatter(L, L1, label='CRC ResNet3D Runet MSE 350', color='r')
plt.scatter(L, Losem, label='CRC Osem', color='g')

# segments
for k in range(len(L)-1):

    start = int(L[k]*10)
    end = int(L[k+1]*10)

    x_seg = lin_L[start:end]

    y1 = coeffs1[k][0]*x_seg + coeffs1[k][1]
    y2 = coeffs2[k][0]*x_seg + coeffs2[k][1]
    yosem = coeffsosem[k][0]*x_seg + coeffsosem[k][1]

    plt.plot(x_seg, y2, color='b')
    plt.plot(x_seg, y1, color='r')
    plt.plot(x_seg, yosem, color='g')

plt.xlabel('Volume')
plt.ylabel('CRC Value')
plt.title('CRC Value vs Volume')
plt.xticks(L)
plt.legend()
plt.grid()
plt.show()


#----------------------------------------------------------------------------------------------------------------------------------------------#


data = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/cnr_ResNet3D_Runet_MSE_350_IEC_Exp.pth", map_location='cpu')
data2 = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/cnr_ResNet_Runet_RegularisationLoss_400_IEC_ExpV4.pth", map_location='cpu')
osem = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/cnr_Osem.pth", map_location='cpu')

print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~CNR Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")

sphere1_1 = np.array(data['1'])
sphere1_2 = np.array(data['2'])
sphere1_3 = np.array(data['3'])
sphere1_4 = np.array(data['4'])

sphere2_1 = np.array(data2['1'])
sphere2_2 = np.array(data2['2'])
sphere2_3 = np.array(data2['3'])
sphere2_4 = np.array(data2['4'])

derive1_1 = np.gradient(sphere1_1)
derive1_2 = np.gradient(sphere1_2)
derive1_3 = np.gradient(sphere1_3)
derive1_4 = np.gradient(sphere1_4)

derive2_1 = np.gradient(sphere2_1)
derive2_2 = np.gradient(sphere2_2)
derive2_3 = np.gradient(sphere2_3)
derive2_4 = np.gradient(sphere2_4)

plt.figure(figsize=(20, 10))
plt.subplot(2,2,1)
plt.plot(derive1_1, label='ResNet3D Runet MSE 350 Sphere 1', color = 'r')
plt.plot(derive2_1, label='ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color = 'b')
plt.xlabel('Sphere 1')
plt.ylabel('CNR gradient Value')
plt.subplot(2,2,2)
plt.plot(derive1_2, label='ResNet3D Runet MSE 350 Sphere 2', color = 'r')
plt.plot(derive2_2, label='ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color = 'b')
plt.xlabel('Sphere 2')
plt.ylabel('CNR gradient Value')
plt.subplot(2,2,3)
plt.plot(derive1_3, label='ResNet3D Runet MSE 350 Sphere 3', color = 'r')
plt.plot(derive2_3, label='ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color = 'b')
plt.xlabel('Sphere 3')
plt.ylabel('CNR gradient Value')
plt.subplot(2,2,4)
plt.plot(derive1_4, label='ResNet3D Runet MSE 350 Sphere 4', color = 'r')
plt.plot(derive2_4, label='ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color = 'b')
plt.xlabel('Sphere 4')
plt.ylabel('CNR gradient Value')
plt.suptitle('CNR gradient Value vs Iteration')
plt.legend()
plt.grid()
plt.show()


#----------------------------------------------------------------------------------------------------------------------------------------------#


data = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/rc_ResNet3D_Runet_MSE_350_IEC_Exp.pth", map_location='cpu')
data2 = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/rc_ResNet_Runet_RegularisationLoss_400_IEC_ExpV4.pth", map_location='cpu')
osem = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/rc_Osem.pth", map_location='cpu')

print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~RC Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")

L1 = np.array([0, 0, data['4'][349], data['3'][349], data['2'][349], data['1'][349]])
L2 = np.array([0, 0, data2['4'][349], data2['3'][399], data2['2'][399], data2['1'][399]])
Losem = np.array([0, 0, osem['4'][0], osem['3'][0], osem['2'][0], osem['1'][0]])

# coeffs
coeffs1 = [[(L1[k]-L1[k+1])/(L[k]-L[k+1]),
            L1[k] - L[k]*(L1[k]-L1[k+1])/(L[k]-L[k+1])]
           for k in range(len(L)-1)]

coeffs2 = [[(L2[k]-L2[k+1])/(L[k]-L[k+1]),
            L2[k] - L[k]*(L2[k]-L2[k+1])/(L[k]-L[k+1])]
           for k in range(len(L)-1)]

coeffsosem = [[(Losem[k]-Losem[k+1])/(L[k]-L[k+1]),
            Losem[k] - L[k]*(Losem[k]-Losem[k+1])/(L[k]-L[k+1])]
           for k in range(len(L)-1)]

lin_L = np.linspace(0, max(L), int(max(L)*10))

plt.figure(figsize=(10, 5))

# scatter
plt.scatter(L, L2, label='RC ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color='b')
plt.scatter(L, L1, label='RC ResNet3D Runet MSE 350', color='r')
plt.scatter(L, Losem, label='RC Osem', color='g')

# segments
for k in range(len(L)-1):

    start = int(L[k]*10)
    end = int(L[k+1]*10)

    x_seg = lin_L[start:end]

    y1 = coeffs1[k][0]*x_seg + coeffs1[k][1]
    y2 = coeffs2[k][0]*x_seg + coeffs2[k][1]
    yosem = coeffsosem[k][0]*x_seg + coeffsosem[k][1]

    plt.plot(x_seg, y2, color='b')
    plt.plot(x_seg, y1, color='r')
    plt.plot(x_seg, yosem, color='g')

plt.xlabel('Volume')
plt.ylabel('RC Value')
plt.title('RC Value vs Volume')
plt.xticks(L)
plt.legend()
plt.grid()
plt.show()


#----------------------------------------------------------------------------------------------------------------------------------------------#


data = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/nrmse_ResNet3D_Runet_MSE_350_IEC_Exp.pth", map_location='cpu')
data2 = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/nrmse_ResNet_Runet_RegularisationLoss_400_IEC_ExpV4.pth", map_location='cpu')

print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~NRMSE Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")

plt.figure(figsize=(10, 5))
plt.plot(data, label='NRMSE ResNet_Runet_RegularisationLoss_400_IEC_Exp', color = 'b')
plt.plot(data2, label='NRMSE ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color = 'r')
plt.xlabel('Iteration')
plt.ylabel('NRMSE Value')
plt.title('NRMSE Value vs Iteration')
plt.legend()
plt.grid()
plt.show()

#----------------------------------------------------------------------------------------------------------------------------------------------#


data = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/loss_ResNet_Runet_RegularisationLoss_400_IEC_ExpV4.pth", map_location='cpu')

print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~Loss Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")

plt.figure(figsize=(10, 5))
plt.plot(data, label='Loss ResNet_Runet_RegularisationLoss_400_IEC_Exp', color = 'b')
plt.xlabel('Iteration')
plt.ylabel('Loss Value')
plt.title('Loss Value vs Iteration')
plt.legend()
plt.grid()
plt.show()