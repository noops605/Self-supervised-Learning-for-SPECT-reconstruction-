
import torch
import torch.nn as nn
from pathlib import Path
import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
import deepinv
import pytomography

class SPECTphysics(deepinv.physics.Physics) : 
    def __init__(self, system_matrix, noise_model=None, device='cpu'):
        super().__init__(noise_model=noise_model)
        self.device = device
        self.system_matrix = system_matrix

    def forward(self, x) :
        # Forward projector
        x_np = x.detach()
        y_np = self.system_matrix.forward(x_np)
        return (torch.tensor(y_np, device = self.device , dtype = x.dtype))
    
    def backward(self,y):
        # backpropagation
        y_np = y.detach()
        x_np = self.system_matrix.backward(y_np)
        return (torch.tensor(x_np, device = self.device, dtype = y.dtype))
    
    def A_dagger(self):
        # Not necessary 
        return('Not implemented')

