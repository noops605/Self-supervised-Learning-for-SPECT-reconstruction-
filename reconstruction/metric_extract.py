import pickle
import json
import torch
import numpy as np
import matplotlib.pyplot as plt

L = np.array([4.2, 9.2, 20.6, 44.6, 92, 212.2])
data = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/crc_ResNet3D_Runet_MSE_350_IEC_Exp.pth", map_location='cpu')
data2 = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/crc_ResNet_Runet_RegularisationLoss_400_IEC_ExpV4.pth", map_location='cpu')
print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~CRC Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
#for k in range (400) : 
    #if k%10 == 0 :
     #   print(data['1'][k],data2['1'][k])
      #  print(data['2'][k], data2['2'][k])
       # print(data['3'][k], data2['3'][k])
    #Plotting the values with refernence to the L volume values for each sphere
L1 = np.array([0, 0, 0, data['3'][349], data['2'][349], data['1'][349]])
L2 = np.array([0, 0, 0, data2['3'][399], data2['2'][399], data2['1'][399]])
plt.figure(figsize=(10, 5))
plt.scatter(L, L2, label='CRC ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color = 'b')
plt.scatter(L, L1, label='CRC ResNet3D_Runet_MSE_350_IEC_Exp', color = 'r')
plt.xlabel('Volume')
plt.ylabel('CRC Value')
plt.title('CRC Value vs Iteration')
plt.legend()
plt.grid()
plt.show()
    
data = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/cnr_ResNet3D_Runet_MSE_350_IEC_Exp.pth", map_location='cpu')
data2 = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/cnr_ResNet_Runet_RegularisationLoss_400_IEC_ExpV4.pth", map_location='cpu')
print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~CNR Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
#for k in range (400) : 
    #if k%10 == 0 :
     #   print(data['1'][k],data2['1'][k])
      #  print(data['2'][k], data2['2'][k])
       # print(data['3'][k], data2['3'][k])
    #Plotting the values
plt.figure(figsize=(10, 5))
plt.plot(data2['1'], label='CNR ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color = 'b')
plt.plot(data['1'], label='CNR MSE_400_ResNet_133__Runet_', color = 'r')
plt.xlabel('Iteration')
plt.ylabel('CNR Value') 
plt.title('CNR Value vs Iteration')
plt.legend()
plt.grid()
plt.show()
data = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/rc_ResNet3D_Runet_MSE_350_IEC_Exp.pth", map_location='cpu')
data2 = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/rc_ResNet_Runet_RegularisationLoss_400_IEC_ExpV4.pth", map_location='cpu')
print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~RC Value~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
#for k in range (350) : 
    #if k%10 == 0 :
   #     print(data['1'][k], data2['1'][k])
  #      print(data['2'][k], data2['2'][k])
 #       print(data['3'][k], data2['3'][k])
#for k in range (50) : 
    #print(data2['1'][k+350], data2['2'][k+350], data2['3'][k+350])
    #Plotting the values
print(data.keys())
L1 = np.array([0, 0, data['4'][349], data['3'][349], data['2'][349], data['1'][349]])
L2 = np.array([0, 0, data2['4'][349], data2['3'][399], data2['2'][399], data2['1'][399]])

# coeffs
coeffs1 = [[(L1[k]-L1[k+1])/(L[k]-L[k+1]),
            L1[k] - L[k]*(L1[k]-L1[k+1])/(L[k]-L[k+1])]
           for k in range(len(L)-1)]

coeffs2 = [[(L2[k]-L2[k+1])/(L[k]-L[k+1]),
            L2[k] - L[k]*(L2[k]-L2[k+1])/(L[k]-L[k+1])]
           for k in range(len(L)-1)]

lin_L = np.linspace(0, max(L), int(max(L)*10))

plt.figure(figsize=(10, 5))

# scatter
plt.scatter(L, L2, label='CRC ResNet_Runet_RegularisationLoss_400_IEC_ExpV4', color='b')
plt.scatter(L, L1, label='CRC ResNet3D_Runet_MSE_350_IEC_Exp', color='r')

# segments
for k in range(len(L)-1):

    start = int(L[k]*10)
    end = int(L[k+1]*10)

    x_seg = lin_L[start:end]

    y1 = coeffs1[k][0]*x_seg + coeffs1[k][1]
    y2 = coeffs2[k][0]*x_seg + coeffs2[k][1]

    plt.plot(x_seg, y2, color='b')
    plt.plot(x_seg, y1, color='r')

plt.xlabel('Volume')
plt.ylabel('CRC Value')
plt.title('CRC Value vs Volume')
plt.legend()
plt.grid()
plt.show()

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