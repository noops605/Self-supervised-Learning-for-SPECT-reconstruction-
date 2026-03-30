import pickle
import json
import torch
import numpy as np



data = torch.load("/home/rmilhoud/SPECT_self_sup_denoising-main/IEC_Exp/Metrics/rc_MSE_400_ResNet_133__Runet_.pth", map_location='cpu')
for k in range (400) : 
    if k%10 == 0 :
        print(data['1'][k],data['2'][k], data['3'][k])