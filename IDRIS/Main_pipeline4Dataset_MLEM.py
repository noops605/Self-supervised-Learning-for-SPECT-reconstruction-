import torch
import torch.nn as nn
import argparse
from pathlib import Path
import SimpleITK as sitk
import numpy as np
import os
import matplotlib.pyplot as plt
import pytomography
import deepinv
import json
import time
import h5py

import Metrics_VP
import Metrics_IEC
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from deepinv.physics import Physics
from pytomography.projectors.SPECT import SPECTSystemMatrix
from pytomography.transforms.SPECT import SPECTAttenuationTransform, SPECTPSFTransform
from pytomography.metadata.SPECT import SPECTObjectMeta, SPECTProjMeta
from pytomography.io.SPECT import dicom
from pytomography.metadata.SPECT import spect_metadata
from Metrics_IEC import load_mha_as_torch, rescale, NRMSE, CNR, RC, CRC
from Metrics_VP import load_mha_as_torch, rescale, NRMSE, CNR, RC, CRC
from self_augmentation import Augmentation
from matplotlib.widgets import Slider
from NET import ResNet, ResNet_133
from NET import RUNet
from sure4SPECT import SurePGLoss
from SPECTphysic import SPECTphysics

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


def split_list(alist, wanted_parts=1):
    length = len(alist)
    return [ alist[i*length // wanted_parts: (i+1)*length // wanted_parts] 
             for i in range(wanted_parts) ]


def init(input_path):
    r"""Initialize the reconstruction system for the IEC patient . That includes the load
    of the attenuation and psf, the load of the sinograms and the construction of the system matrix.
    Returns the system matrix and the sinograms.
    
    :param pathlib.Path input_path: path to the input data directory.
    """
    # My data are in .nii (Nifty) so they have fewer metadata than .dcom (DICOM) so I can't compute the SystemMatrix then I assume that the matrix is still the same between the IEC and de virtual patients
    index_peak = 0    
    index_lower = 1
    index_upper = 2
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    calib_factor = 0.00089
    frame_duration = 15.001

    n_iters, n_subsets = 10, 8

    # Open DICOM
            

    im_spacing = (0.47951998710631993, 0.47951998710631993, 0.47951998710631993)
    im_size = (128, 128, 128)
    proj_spacing = (0.47951998710631993, 0.47951998710631993)
    proj_size = (128, 128)
    n_angles = 120
    radii = 28
    proj = []
    system_matrix = []
    rm = []

    with h5py.File(input_path, "r") as f :
        for patient in f.keys() :
            proj.append(torch.tensor(np.array(f[patient]['proj']), dtype = torch.float32, device= device))

            rm.append(torch.tensor(np.array(f[patient]['RM']), dtype = torch.float32, device= device))

            attmap = torch.tensor(np.array(f[patient]['attmap']), dtype = torch.float32, device= device)

            #Define metadata and transforms
            object_meta = SPECTObjectMeta(dr = im_spacing, shape=im_size)
            proj_meta = SPECTProjMeta(projection_shape= proj_size, dr= proj_spacing, angles= np.linspace(0, 360, n_angles, endpoint=False).tolist(), radii=[radii] * n_angles)

            attenuation_transform = SPECTAttenuationTransform(attmap)
            psf_meta = dicom.get_psfmeta_from_scanner_params('SY-ME', energy_keV=208, intrinsic_resolution=0.38)
            attenuation_transform = SPECTAttenuationTransform(attmap)
            psf_meta = dicom.get_psfmeta_from_scanner_params('SY-ME', energy_keV=208, intrinsic_resolution=0.38)
            psf_meta.sigma_fit_params = [np.float64(0.03235363042582603), np.float64(0.11684338873367237), np.float64(0)] # This is the parameter use in generation, 
                                                                                                                # based on experimental mesurement on the 
                                                                                                                # spect system used for the experimental 
                                                                                                                # IEC aquisition.
            psf_transform = SPECTPSFTransform(psf_meta)

            # System matrix
            sys_matrix = SPECTSystemMatrix(
                obj2obj_transforms = [attenuation_transform, psf_transform],    # Just remove transform if you doesn't want to reconstruct with att/psf modeling
                proj2proj_transforms = [],                                      # use system_matrix.forward/system_matrix.backward to do Ax/A^Ty
                object_meta = object_meta,
                proj_meta = proj_meta)
            system_matrix.append(sys_matrix)
    return (system_matrix, (torch.stack(proj, dim=0)).unsqueeze(1).to(device), (torch.stack(rm, dim=0)).unsqueeze(1).to(device)) # proj.shape = (N,1,theta,x,y)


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
def RampFilter(w):
    return torch.abs(w)

#c'est degeux mais bon
def HammingFilter(w, wh = 0.9, wl = 0.1):
    wh = wh/2
    wl = wl/2

    w = w.cpu().numpy()
    filter = np.piecewise(
    w,
    [np.abs(w)<=wl, (wl<np.abs(w))*(wh>=np.abs(w)), np.abs(w)>wh],
    [lambda w: 1, lambda w: 1/2*(1+np.cos(np.pi*(np.abs(w)-wl)/(wh-wl))), lambda w: 0])

    return torch.tensor(filter).to(torch.device)

def Filtrage(projections, filtre):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    freq_fft = torch.fft.fftfreq(projections.shape[-2]).reshape((-1,1)).to(device)
    filter_total = filtre(freq_fft)
    proj_fft = torch.fft.fft(projections, axis=-2)
    proj_fft = proj_fft* filter_total
    proj_filtered = torch.fft.ifft(proj_fft, axis=-2).real
    return proj_filtered

def FBP(projections, filtre, system_matrix):
    filtred_proj = Filtrage(projections, filtre)
    bp = system_matrix.backward(filtred_proj)
    return bp * torch.pi / system_matrix.proj_meta.shape[0]

def MLEM(sino, matrix, n_iters=10, eps=1e-8, x0=None):
    """
    MLEM utilisant Projection_CNN pour forward/backward.
    
    y : sinogramme (tensor)
    matrix : opérateur (définit forward et backward)
    n_iters : nombre d'itérations
    """
    
    # initialisation
    if x0 is None:
        x = torch.ones_like(
            Projection_CNN.apply(matrix, sino, "backward")
        )  # A^T y donne la bonne taille
    else:
        x = x0.clone()

    # pré-calcul A^T 1 (normalisation)
    ones = torch.ones_like(sino)
    AT1 = Projection_CNN.apply(matrix, ones, "backward") + eps

    # boucle MLEM
    for _ in range(n_iters):

        # projection : Ax
        Ax = Projection_CNN.apply(matrix, x, "forward") + eps

        # ratio : y / Ax
        ratio = sino / Ax

        # backprojection : A^T (y/Ax)
        AT_ratio = Projection_CNN.apply(matrix, ratio, "backward")

        # mise à jour multiplicative
        x = x * (AT_ratio / AT1)

    return x


class Sino_Net(nn.Module):
    r"""Define the CNN Net based on a RUNet in the Sinogramm and Image domain with a BackProjection in between"""
    def __init__(self):
        r"""Initialise the Double RUNet network"""

        super(Sino_Net, self).__init__()

        self.cnn = RUNet()
        self.cnn2 = RUNet()
        self.relu = nn.ReLU()
        self.norm = nn.InstanceNorm3d(1, affine=True)

    def forward(self, sino : torch.Tensor, physics : list[SPECTphysics], rm : torch.Tensor) -> torch.Tensor:
        r"""Forward pass on the Double RUNet network. First we normalize the sinogramm with InstanceNorm3d, then apply first RUNet, 
        the output of the CNN is then back projected and put as the input of the second RUNet.
        The output of the forward pass is the normalized image outputed from the second CNN.


        :param Tensor sino: sinogramm to be reconstructed (shape (B,C,x,y,z))

        :param list[SPECTphysics] physics: list of the system matrices of each of the sinogramms 
        
        :param Tensor rm: OSEM reconstruction of the sinogramm

        :return Tensor: normalized image from the second CNN 
        
        :raises ValueError: if shapes do not match expected dimensions
        
        :note: The forward and backward projection operations must remain differentiable so that PyTorch can track their gradients, as implemented in the `Projection_CNN` class.
        """
 
        batch_size = sino.shape[0]


        cnn_input = self.norm(sino)

        cnn_sino = self.cnn(cnn_input) 
        L_bp = []
        for batch in range(batch_size) : 
            # The input of the MLEM must be greater than 0
            #alpha = 0.8
            #sino_init = rm[batch].squeeze(0).squeeze(0)*alpha + torch.ones_like(rm[batch].squeeze(0).squeeze(0))*(1-alpha)
            #bp = MLEM(sino = cnn_sino[batch].squeeze(0).squeeze(0), matrix = physics[batch], x0 = sino_init)
            bp = FBP(cnn_sino[batch].squeeze(0).squeeze(0), RampFilter, physics[batch])
            bp_norm = (bp - torch.mean(bp))/(torch.var(bp) + 1e-6)
            L_bp.append(bp_norm)

        bp_norm = torch.stack(L_bp,dim=0).unsqueeze(1)

        cnn_bp = self.cnn2(bp_norm)
    

        return cnn_bp


class Reconstruction():
    r"""Reconstruction class for handling the reconstruction process.
    """
    def __init__(self, DATA_DIR, MODELS_DIR, TEST_DIR) -> None:
        r"""Initialize the reconstruction process. 
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.input_path = Path(DATA_DIR)
        self.output_path = Path(MODELS_DIR)
        self.test_path = Path(TEST_DIR)
        self.system_matrix, self.proj, self.rm = init(self.input_path)
        self.proj = self.proj.to(self.device)
        self.rm = self.rm.to(self.device)
        self.cnn1 = None
        self.cnn2 = None
        self.recon_img = None

        self.LOSS = {}
        self.NRMSE = {}
        self.CNR = {}
        self.RC = {}
        self.CRC = {}

        self.num_batches = 150
        self.batch_size = int(self.proj.shape[0]/self.num_batches)
        self.batched_proj = torch.split(self.proj, self.batch_size, dim=0)
        self.batched_rm = torch.split(self.rm, self.batch_size, dim=0)
        self.batched_system_matrix = split_list(self.system_matrix, self.num_batches)
        self.labels = None
        self.src = None

    
    def train(self, epochs, directory, file_name, load_weights = None) : 

        loss_name = 'MSE'
        self.cnn1 = RUNet()
        self.cnn2 = RUNet()

        name = str(file_name)
        self.directory = directory
        cnn_file = name + ".pth"
        loss_file = "loss_" + cnn_file
        nrmse_file = "nrmse_" + cnn_file
        cnr_file = "cnr_" + cnn_file
        rc_file = "rc_" + cnn_file
        crc_file = "crc_" + cnn_file

        self.LOSS[name] = []
        self.NRMSE[name] = []

        if load_weights != None : 

            self.recon_img = Sino_Net().to(self.device)
            load_weights_path = "output_main/" + load_weights
            state = torch.load(str(load_weights_path), map_location=self.device)
            self.recon_img.load_state_dict(state)
        else : 
            self.recon_img = Sino_Net().to(self.device)

        optimizer = torch.optim.Adam(self.recon_img.parameters(), lr=1e-04)
        loss_fn = torch.nn.MSELoss()
        self.recon_img.train()

        start_time = time.perf_counter()


        for epoch in range (epochs) : 
            
            #shuffle the data at each epoch
            perm = torch.randperm(self.proj.shape[0])
            self.batched_proj = [self.batched_proj[i] for i in perm.tolist()]
            self.batched_rm = [self.batched_rm[i] for i in perm.tolist()]
            self.batched_system_matrix = [self.batched_system_matrix[i] for i in perm.tolist()]

            for num_batch in range(self.num_batches):
            
                loss = 0 

                recon = self.recon_img(self.batched_proj[num_batch], self.batched_system_matrix[num_batch], self.batched_rm[num_batch])

                for k in range(self.batch_size) :

                    rec_fp = Projection_CNN.apply(self.batched_system_matrix[num_batch][k], recon[k].squeeze(0), "forward")
                    loss += loss_fn(rec_fp,self.batched_proj[num_batch][k].squeeze(0))
                loss = loss/self.batch_size
            
                self.LOSS[name].append(loss.item())

                 
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

        torch.save(self.recon_img.state_dict(), directory / cnn_file)
        torch.save(self.LOSS[name], directory / loss_file)

        end_time = time.perf_counter()

        test_system_matrix, test_proj, test_rm = init(self.test_path)
        test_system_matrix, test_proj, test_rm = split_list(test_system_matrix, len(test_system_matrix)), torch.split(test_proj, 1, dim=0), torch.split(test_rm, 1, dim=0)


        self.apply(file_name,test_proj, test_system_matrix, test_rm)
        print(f"Total training time : {end_time - start_time:.2f} seconds")

    def apply(self, name, test_proj, test_system_matrix, test_rm):
            r"""Apply the trained FBP CNN network to a sinogram and save the result true image.
            
            :param name: name of the output file
            """
            self.recon_img.eval()
            i = -1

            with h5py.File(self.test_path, "r") as f :

                with torch.no_grad():

                    for patient in f.keys() :

                    #saving the direct reconstruction into a dedicated folder
                        i += 1
                        recon = self.recon_img(test_proj[i], test_system_matrix[i], test_rm[i])
                        out = name + patient + ".nii.gz"
                        save_image(Path("apply_img/direct_recon")/out, recon.squeeze(0).squeeze(0))

                        #saving the overfitted reconstruction into a dedicated folder
                        cloned = Sino_Net().to(self.device)
                        cloned.load_state_dict(self.recon_img.state_dict())
                        cloned.train()
                        optimizer = torch.optim.Adam(cloned.parameters(), lr=1e-04)
                        loss_fn = nn.MSELoss()
                        self.LOSS['test_' + patient + '_' + name] = []
                        self.NRMSE['test_' + patient + '_' + name] = []
                return # No overfitting for the first training session, just save the direct recon
                for patient in f.keys() :
                    #overtfiting training loop 
                    for test_epochs in range (5) : 

                        recon = cloned(test_proj[i], test_system_matrix[i], test_rm[i])
                        cloned_fp = Projection_CNN.apply(test_system_matrix[i][0], recon.squeeze(0).squeeze(0), "forward")
                        loss = loss_fn(cloned_fp,test_proj[i].squeeze(0).squeeze(0))
                        loss.backward()
                        optimizer.step()
                        optimizer.zero_grad()


                        self.LOSS['test_' + patient + '_' + name].append(loss.item())
                    with torch.no_grad() :

                        cloned.eval()


                        ones = torch.ones(128,128,128).to(self.device)
                        self.NRMSE['test_' + patient + '_' + name].append(NRMSE(recon.squeeze(0).squeeze(0), ones, torch.tensor(np.array(f[patient]['source'])).to(self.device)))


                        recon_overfitted = recon.squeeze(0).squeeze(0)
                        out = name + '_overfitted_' + patient + ".nii.gz"
                        save_image(Path("apply_img/overfitted_recon")/out, recon_overfitted)


                        torch.save(self.LOSS['test_' + patient + '_' + name], self.directory / ("loss_" + patient + "_" + name + ".pth"))
                        torch.save(self.NRMSE['test_' + patient + '_' + name], self.directory / ("nrmse_" + patient + "_" + name + ".pth"))


def main():
    r"""Core of the reconstruction pipeline. Using argparse to enter the argument needed for the training process.
    """
    parser = argparse.ArgumentParser(
        description="Reconstruction pipeline using CNN + FBP"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)


    train_parser = subparsers.add_parser("train", help="Train a model")
    train_parser.add_argument("--epochs", type = int, required = True, help = "Number of epochs")
    train_parser.add_argument("--name", type = str, required = True, help = "Output file name")
    train_parser.add_argument("--env", type=str, choices=["local","jz"], default="local", required=True, help="What environment whould you like to train on ? -'local' or 'jz'")
    train_parser.add_argument("--data", type=str, choices = ["IEC_EXP", "VP_0", "VP_1", "VP_2", "VP_3", "VP_single_activity"], required=True, help= "On which Patient whould you like to train on ?")
    train_parser.add_argument("--load_weights", type=str, default=None, help="Path to the weights to load for the model before training, if you don't want to load any weight write nothing")
    #train_parser.add_argument("--mask", type=str, choices= [None, "mask_colon", "mask_duodenum", "mask_gallbladder", "mask_kidney_left",
    #                                                       "mask_kidney_right", "mask_lession_0", "mask_lession_1", "mask_lession_2", 
    #                                                      "mask_lession_3", "mask_lession_4", "mask_lession_5", "mask_lession_6" ,
    #                                                           "mask_lession_7", "mask_lession_8", "mask_lession_9", "mask_liver", "mask_pancreas", 
    #                                                           "mask_small_bowel", "mask_spleen", "mask_stomach", "mask_urinary_bladder"], required=True, 
    #                                                           help="Which mask whould you apply on the VP, if you don't want any mask wright nothing")
    args = parser.parse_args()
    global DATA_DIR, MODELS_DIR, METRIC_LABEL_DIR, METRIC_SOURCE_DIR, MASK_DIR
    with open("path.json") as f :
        cfg = json.load(f)[args.env][args.data]
    DATA_DIR = cfg["data_dir"]
    if args.data == "VP_single_activity":
        global TEST_DIR, VAL_DIR
        TEST_DIR = cfg["test_dir"]
        VAL_DIR = cfg["value_dir"]
    
    MODELS_DIR = cfg["models_dir"]

    if args.data == "IEC_Exp" or args.data == "VP_0" or args.data == "VP_1" or args.data == "VP_2" or args.data == "VP_3":
        METRIC_LABEL_DIR = cfg["metric_label"]
        METRIC_SOURCE_DIR = cfg["metric_source"]
    if args.data == "IEC_EXP" : 
        MASK_DIR = None
    #elif args.mask == None :
        #MASK_DIR = None
    else : 
        MASK_DIR = True #cfg[str(args.mask)]

    app = Reconstruction(DATA_DIR=DATA_DIR, MODELS_DIR=MODELS_DIR, TEST_DIR=TEST_DIR)
    directory = Path(cfg["output_main"])

    if args.command == "train":
        app.train(args.epochs, directory, args.name, load_weights=args.load_weights)


if __name__ == "__main__":
    main()
