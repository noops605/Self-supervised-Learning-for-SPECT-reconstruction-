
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
from deepinv.loss.loss import Loss
from pytomography.projectors.SPECT import SPECTSystemMatrix
from pytomography.transforms.SPECT import SPECTAttenuationTransform, SPECTPSFTransform
from pytomography.io.SPECT import dicom
from pytomography.metadata.SPECT import spect_metadata

class SPECTphysics(deepinv.physics.LinearPhysics) : 
    def __init__(self, system_matrix, noise_model=None, device='cpu'):
        super().__init__(noise_model=noise_model)
        self.device = device
        self.A = system_matrix.to(device)

    def A(self, x) :
        # Forward projector
        return self.H.forward(x)
    
    def A_adjoint(self,y):
        # backpropagation
        return self.H.backward(y)
    
    def A_dagger(self,x):
        # Not necessary 
        return('Not implemented')

