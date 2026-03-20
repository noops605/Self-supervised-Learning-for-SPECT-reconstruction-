
import torch
import torch.nn as nn
import argparse
from pathlib import Path
import SimpleITK as sitk
import numpy as np
import os
import matplotlib.pyplot as plt
import deepinv
import pytomography

class SPECTphysics(deepinv.physics.LinearPhysics) : 
    def __init__(self, system_matrix, noise_model=None, device='cpu'):
        super().__init__(noise_model=noise_model)
        self.device = device
        self.A = system_matrix

    def A(self, x) :
        # Forward projector
        x_np = x.detach().cpu().numpy()
        y_np = self.A.forward(x_np)
        return (torch.tensor(y_np, device = self.device , dtype = x.dtype))
    
    def A_adjoint(self,y):
        # backpropagation
        y_np = y.detach().cpu().numpy()
        x_np = self.A.backward(y_np)
        return (torch.tensor(x_np, device = self.device, dtype = y.dtype))
    
    def A_dagger(self):
        # Not necessary 
        return('Not implemented')

