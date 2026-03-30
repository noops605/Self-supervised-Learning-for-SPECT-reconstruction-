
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
import json
import time
from deepinv.loss.loss import Loss

from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from deepinv.physics import Physics
from pytomography.projectors.SPECT import SPECTSystemMatrix
from pytomography.transforms.SPECT import SPECTAttenuationTransform, SPECTPSFTransform
from pytomography.io.SPECT import dicom
from pytomography.metadata.SPECT import spect_metadata
from Metrics_IEC import load_mha_as_torch, rescale, NRMSE, CNR, RC, CRC
from self_augmentation import Augmentation
from matplotlib.widgets import Slider
from NET import ResNet_133
from sure4SPECT import SurePGLoss
from SPECTphysic import SPECTphysics
from identity_physics import IdentityPhysics


def open_image(path):
    r"""Read and convert a SimpleITK image to a PyTorch tensor. 
    Returns the tensor.
    
    :param str path: path to the image file.
    """
    image_itk = sitk.ReadImage(path)
    image_np = sitk.GetArrayFromImage(image_itk)
    return torch.from_numpy(image_np)

def save_image(path,image_torch):
    r"""Save a PyTorch tensor as a SimpleITK image.
    
    :param str path: path to save the image file.
    :param torch.Tensor image_torch: image to save.
    """
    image_np = image_torch.cpu().numpy().astype(np.float32)
    image_itk = sitk.GetImageFromArray(image_np)
    sitk.WriteImage(image_itk, path)

def init(input_path):
    r"""Initialize the reconstruction system for the IEC patient. That includes the load
    of the attenuation and psf, the load of the sinograms and the construction of the system matrix.
    Returns the system matrix and the sinograms.
    
    :param pathlib.Path input_path: path to the input data directory.
    """
    index_peak = 0      
    index_lower = 1    
    index_upper = 2

    calib_factor = 0.00089
    frame_duration = 15.001

    n_iters, n_subsets = 10, 8

    # Open DICOM
    path_CT = input_path / 'CT'
    files_CT = [os.path.join(path_CT, file) for file in os.listdir(path_CT)]
    file_NM = input_path / 'projection_data.dcm'
    proj = dicom.get_projections(file_NM, index_peak=index_peak)
    scatter = dicom.get_energy_window_scatter_estimate(file_NM, index_peak=index_peak, index_lower=index_lower, index_upper=index_upper)

    #Define metadata and transforms
    object_meta, proj_meta = dicom.get_metadata(file_NM, index_peak=index_peak)
    print(object_meta,proj_meta)
    att_transform = SPECTAttenuationTransform(filepath=files_CT)
    att_transform.configure(object_meta, proj_meta)

    psf_meta = dicom.get_psfmeta_from_scanner_params('SY-ME', energy_keV=208, intrinsic_resolution=0.38)
    psf_meta.sigma_fit_params = [np.float64(0.035363042582603), np.float64(0.11684338873367237), np.float64(0)] # This is the parameter use in generation, 
                                                                                                                # based on experimental mesurement on the 
                                                                                                                # spect system used for the experimental 
                                                                                                                # IEC aquisition.
    psf_transform = SPECTPSFTransform(psf_meta)

    # System matrix
    system_matrix = SPECTSystemMatrix(
        obj2obj_transforms = [att_transform, psf_transform],    # Just remove transform if you don't want to reconstruct with att/psf modeling
        proj2proj_transforms = [],                                      # use system_matrix.forward/system_matrix.backward to do Ax/A^Ty
        object_meta = object_meta,
        proj_meta = proj_meta)
            
    return system_matrix, proj
class Projection_CNN(torch.autograd.Function):
    r"""Redefine the projection operation for use in a CNN. It enables the autograd functionality for the projection operation."""
    @staticmethod
    def forward(ctx, matrix, sino, mode):
        r"""Forward pass of the projection operation. Simply apply the system matrix in the specified mode.
        
        :param matrix: system matrix to be used for the projection operation
        :param sino: sinogram to be projected
        :param mode: "forward" or "backward" mode
        """

        ctx.matrix = matrix
        ctx.mode = mode

        if mode == "backward":
            recon = matrix.backward(sino)
        else:
            recon = matrix.forward(sino)

        return recon
    
    @staticmethod
    def backward(ctx, grad_output):
        r"""Backward pass of the projection operation. Apply the adjoint system matrix in the specified mode. 
        Such that the grad of the forward is the backward and the grad of the backward is the forward.
        Returns the grad of the projection operator.
        
        :param grad_output: gradient of the output
        """

        if ctx.mode == "backward":
            grad_input = ctx.matrix.forward(grad_output)
        else:
            grad_input = ctx.matrix.backward(grad_output)

        return None, grad_input, None

class Denoiz_Sino(nn.Module):
    r"Define the CNN Net and a ramp filter in order to denoise the Poisson noise directly from the Sinogramm"
    def __init__(self, sino, physic ) : 
        super(Denoiz_Sino, self).__init__()
        self.cnn = ResNet_133()
        self.relu = nn.ReLU()
        self.sino = sino
        self.physic = physic 
        self.sino_ones = torch.ones_like(sino)  #usefull for the normalisation of the data
        self.sens_image = self.physic.backward(self.sino_ones) #usefull for the normalisation of the data

    def forward(self,sino, physics=None):
        r""
        #Denoise the sinogramm by appliying the cnn then de ramp filter
        cnn_sino = self.cnn(sino)
        filtred_sino = torch.abs(cnn_sino)
        #Backpropagation of the denoised sinogram
        bp = Projection_CNN.apply(self.physic, filtred_sino, "backward")
        bp_norm = bp / (self.sens_image + 1e-6)
        return bp_norm

class Reconstruction():
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.input_path = Path(DATA_DIR)
        self.output_path = Path(MODELS_DIR)

        self.system_matrix, self.proj = init(self.input_path)
        self.proj = self.proj.to(self.device)

        self.cnn = None
        self.recon_img = None

        self.LOSS = {}
        self.NRMSE = {}
        self.CNR = {}
        self.RC = {}
        self.CRC = {}

        self.labels = load_mha_as_torch(METRIC_LABEL_DIR, self.device)
        self.src = load_mha_as_torch(METRIC_SOURCE_DIR, self.device)

        self.increase = Augmentation(self.proj, self.system_matrix, self.device)

    def train(self, epochs, bruit, directory, file_name):
        r"""Train the FBP CNN network depending on the parameters given. Load the cnn if aleady exists. At the end apply 
        the trained network to the test data.
            
        :param epochs: number of epochs to train
        :param bruit: whether to add Poisson noise to the data (every epochs)
        :param directory: directory where the trained network is saved
        :param file_name: name of the file to save the trained network
        """
        loss_name = 'UNPURE'
        self.cnn = ResNet_133().to(self.device)
        self.recon_img = Denoiz_Sino(self.proj, self.system_matrix).to(self.device)
        name = loss_name + "_" + str(epochs) + "_ResNet_133_" + bruit + "_" 
        cnn_file = name + ".pth"
        loss_file = "loss_" + cnn_file
        nrmse_file = "nrmse_" + cnn_file
        cnr_file = "cnr_" + cnn_file
        rc_file = "rc_" + cnn_file
        crc_file = "crc_" + cnn_file
        start_time = time.perf_counter()
        for file in directory.iterdir():
            if file.name == cnn_file:
                self.recon_img.load_state_dict(torch.load(directory / cnn_file, weights_only = False))

                loss = torch.load(directory / loss_file, weights_only = False)
                nrmse = torch.load(directory / nrmse_file, weights_only = False)
                cnr = torch.load(directory / cnr_file, weights_only = False)
                rc = torch.load(directory / rc_file, weights_only = False)
                crc = torch.load(directory / crc_file, weights_only = False)
                self.LOSS[name] = loss
                self.NRMSE[name] = nrmse
                self.CNR[name] = cnr
                self.RC[name] = rc
                self.CRC[name] = crc
                self.apply(file_name)
                return

        self.LOSS[name] = []
        self.NRMSE[name] = []
        self.CNR[name] = {'1' : [], '2' : [], '3' : [], '4' : []}
        self.RC[name] = {'1' : [], '2' : [], '3' : [], '4' : []}
        self.CRC[name] = {'1' : [], '2' : [], '3' : [], '4' : []}

        self.recon_img.train()
        optimizer = torch.optim.Adam(self.recon_img.parameters(), lr=1e-04)
        data = [self.proj]
        loss_fn = SurePGLoss(sigma = 0.0, gain = 0.5, tau1 = 1e-3, tau2 = 1e-2, second_derivative = True, unsure = True)
        physic = SPECTphysics(self.system_matrix, device=self.device)

        for proj in data:
            for ep in range(epochs):
                rec_fp = self.recon_img(proj)
                if bruit == "Y":
                    noise = torch.poisson(proj)
                    scalar = np.random.random_sample()/2
                    # scalar = 0.35
                    noise = torch.mul(noise, scalar)
                    rec_fp = noise + rec_fp

                loss = loss_fn(y=proj, x_net=rec_fp, physics= physic, model = self.recon_img)
                
                self.LOSS[name].append(loss.item())

                with torch.no_grad() :

                    bp_ep = self.system_matrix.backward(rec_fp)
                    recon_ep = bp_ep * torch.pi / self.system_matrix.proj_meta.shape[0]

                    self.NRMSE[name].append(NRMSE(recon_ep, self.labels, self.src))

                    for k in range(4):
                        self.CNR[name][f'{k+1}'].append(CNR(recon_ep, k + 2, self.labels))
                        self.RC[name][f'{k+1}'].append(RC(recon_ep, k + 2, self.labels, self.src))
                        self.CRC[name][f'{k+1}'].append(CRC(recon_ep, k + 2, self.labels, self.src))
                 
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

        torch.save(self.recon_img.state_dict(), directory / cnn_file)
        torch.save(self.LOSS[name], directory / loss_file)
        torch.save(self.NRMSE[name], directory / nrmse_file)
        torch.save(self.CNR[name], directory / cnr_file)
        torch.save(self.RC[name], directory / rc_file)
        torch.save(self.CRC[name], directory / crc_file)

        self.apply(file_name)
        end_time = time.perf_counter()
        print(f"Total training time : {end_time - start_time:.2f} seconds")
    
    def apply(self, name):
        r"""Apply the trained FBP CNN network to a sinogram and save the result true image.
        
        :param name: name of the output file
        """
        
        self.recon_img.eval()

        with torch.no_grad():
            # sino = self.fbpnet(self.proj)
            filtred_bp = self.recon_img(self.proj)
            recon = filtred_bp * torch.pi / self.system_matrix.proj_meta.shape[0]

            out = name + ".nii.gz"


            
            save_image(Path("apply_img")/out, recon)


def main():
    r"""Core of the reconstruction pipeline. Using argparse to enter the argument needed for the training process.
    """
    parser = argparse.ArgumentParser(
        description="Reconstruction pipeline using CNN + FBP"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)


    train_parser = subparsers.add_parser("train", help="Train a model")
    train_parser.add_argument("--epochs", type = int, required = True, help = "Number of epochs")
    train_parser.add_argument("--noise", type = str, choices = ["Y", "N"], default = "N", help = "Add noise (Y/N)")
    train_parser.add_argument("--name", type = str, required = True, help = "Output file name")
    train_parser.add_argument("--env", type=str, choices=["local","jz"], default="local")
    args = parser.parse_args()
    global DATA_DIR, MODELS_DIR, METRIC_LABEL_DIR, METRIC_SOURCE_DIR
    with open("path.json") as f :
        cfg = json.load(f)[args.env]
    DATA_DIR = cfg["data_dir"]
    MODELS_DIR = cfg["models_dir"]
    METRIC_LABEL_DIR = cfg["metric_label"]
    METRIC_SOURCE_DIR = cfg["metric_source"]

    app = Reconstruction()
    directory = Path(cfg["output_main"])

    if args.command == "train":
        app.train(args.epochs, args.noise, directory, args.name)


if __name__ == "__main__":
    main()



        