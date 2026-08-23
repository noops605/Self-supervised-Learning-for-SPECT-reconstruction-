import torch
import torch.nn as nn
from pathlib import Path
import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
import deepinv

class IdentityPhysics(deepinv.physics.Physics):
    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
    def forward(self, x):
        return x
    def backward(self, y):
        return y