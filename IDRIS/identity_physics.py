import torch
import torch.nn as nn
from pathlib import Path
import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
import deepinv

class IdentityPhysics(dinv.physics.Physics):
    def A(self, x):
        return x
    def A_adj(self, y):
        return y