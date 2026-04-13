import pickle
import json
import torch
import numpy as np
import matplotlib.pyplot as plt


data = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/crc_MSE_400_ResNet_133__Runet_.pth", map_location='cpu')
data2 = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/crc_ResNet_Runet_noAsc_MSE_400_IEC.pth", map_location='cpu')
print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~CRC Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
#for k in range (400) : 
    #if k%10 == 0 :
     #   print(data['1'][k],data2['1'][k])
      #  print(data['2'][k], data2['2'][k])
       # print(data['3'][k], data2['3'][k])
    #Plotting the values
plt.figure(figsize=(10, 5))
plt.plot(data2['1'], label='CRC ResNet_Runet_noAsc_MSE_400_IEC', color = 'b')
plt.plot(data['1'], label='CRC MSE_400_ResNet_133__Runet_', color = 'r')
plt.xlabel('Iteration')
plt.ylabel('CRC Value')
plt.title('CRC Value vs Iteration')
plt.legend()
plt.grid()
plt.show()
    
data = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/cnr_MSE_400_ResNet_133__Runet_.pth", map_location='cpu')
data2 = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/cnr_ResNet_Runet_noAsc_MSE_400_IEC.pth", map_location='cpu')
print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~CNR Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
#for k in range (400) : 
    #if k%10 == 0 :
     #   print(data['1'][k],data2['1'][k])
      #  print(data['2'][k], data2['2'][k])
       # print(data['3'][k], data2['3'][k])
    #Plotting the values
plt.figure(figsize=(10, 5))
plt.plot(data2['1'], label='CNR ResNet_Runet_noAsc_MSE_400_IEC', color = 'b')
plt.plot(data['1'], label='CNR MSE_400_ResNet_133__Runet_', color = 'r')
plt.xlabel('Iteration')
plt.ylabel('CNR Value') 
plt.title('CNR Value vs Iteration')
plt.legend()
plt.grid()
plt.show()
data = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/rc_MSE_400_ResNet_133__Runet_.pth", map_location='cpu')
data2 = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/rc_ResNet_Runet_noAsc_MSE_400_IEC.pth", map_location='cpu')
print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~RC Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
for k in range (400) : 
    if k%10 == 0 :
        print(data['1'][k], data2['1'][k])
        print(data['2'][k], data2['2'][k])
        print(data['3'][k], data2['3'][k])
    #Plotting the values
#plt.figure(figsize=(10, 5))
#plt.plot(data2['1'], label='RC ResNet3D_Runet_MSE_400_IEC', color = 'b')
#plt.plot(data['1'], label='RC MSE_400_ResNet_133__Runet_', color = 'r')
#plt.xlabel('Iteration')
#plt.ylabel('RC Value')
#plt.title('RC Value vs Iteration')
#plt.legend()
#plt.grid()
#plt.show()
data = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/nrmse_ResNet_Runet_RegularisationLoss_400_IEC_Exp.pth", map_location='cpu')
data2 = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/nrmse_ResNet_Runet_RegularisationLoss_100_IEC_Exp.pth", map_location='cpu')
for k in range (400) : 
    if data[k] > 0.25 : 
        data[k] = 0
        print(k)
print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~NRMSE Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
plt.figure(figsize=(10, 5))
plt.plot(data, label='NRMSE ResNet_Runet_RegularisationLoss_400_IEC_Exp', color = 'b')
plt.plot(data2, label='NRMSE ResNet_Runet_RegularisationLoss_100_IEC_Exp', color = 'r')
plt.xlabel('Iteration')
plt.ylabel('NRMSE Value')
plt.title('NRMSE Value vs Iteration')
plt.legend()
plt.grid()
plt.show()
data = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/loss_ResNet_Runet_RegularisationLoss_100_IEC_Exp.pth", map_location='cpu')
print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~Loss Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
plt.figure(figsize=(10, 5))
plt.plot(data, label='Loss ResNet_Runet_RegularisationLoss_400_IEC_Exp', color = 'b')
plt.xlabel('Iteration')
plt.ylabel('Loss Value')
plt.title('Loss Value vs Iteration')
plt.legend()
plt.grid()
plt.show()