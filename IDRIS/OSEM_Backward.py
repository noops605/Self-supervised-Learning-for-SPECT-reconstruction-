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
from pytomography.likelihoods import PoissonLogLikelihood
from pytomography.algorithms.preconditioned_gradient_ascent import OSEM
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
    if str(input_path).endswith('IEC_Exp') : 
        path_CT = input_path  / 'CT'
        files_CT = [os.path.join(path_CT, file) for file in os.listdir(path_CT)]
        file_NM = input_path  / 'projection_data.dcm'
        proj = dicom.get_projections(file_NM, index_peak=index_peak)
        scatter = dicom.get_energy_window_scatter_estimate(file_NM, index_peak=index_peak, index_lower=index_lower, index_upper=index_upper)

        #Define metadata and transforms
        object_meta, proj_meta = dicom.get_metadata(file_NM, index_peak=index_peak)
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
        return (system_matrix, proj)
            
    elif str(input_path).endswith("VP_single_activity/train.h5") :

        im_spacing = (0.47951998710631993, 0.47951998710631993, 0.47951998710631993)
        im_size = (128, 128, 128)
        proj_spacing = (0.47951998710631993, 0.47951998710631993)
        proj_size = (128, 128)
        n_angles = 120
        radii = 28
        proj = []
        system_matrix = []

        with h5py.File(input_path, "r") as f :
            for patient in f.keys() :
                proj.append(torch.tensor(np.array(f[patient]['proj']), dtype = torch.float32, device= device))
                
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
        return (system_matrix, (torch.stack(proj, dim=0)).unsqueeze(1).to(device)) # proj.shape = (N,1,theta,x,y)




    else :
        im_spacing = (0.47951998710631993, 0.47951998710631993, 0.47951998710631993)
        im_size = (128, 128, 128)
        proj_spacing = (0.47951998710631993, 0.47951998710631993)
        proj_size = (128, 128)
        n_angles = 120
        radii = 28

        n_iters, n_subsets = 10, 8

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        input_path = Path(input_path)

        attmap = open_image(input_path/"attmap.nii.gz").to(device)
        proj = open_image(input_path/"projection.nii.gz").to(device)

        #Define metadata and transforms
        object_meta = SPECTObjectMeta(dr = im_spacing, shape=im_size)
        proj_meta = SPECTProjMeta(projection_shape= proj_size, dr= proj_spacing, angles= np.linspace(0, 360, n_angles, endpoint=False).tolist(), radii=[radii] * n_angles)

        attenuation_transform = SPECTAttenuationTransform(attmap)
        psf_meta = dicom.get_psfmeta_from_scanner_params('SY-ME', energy_keV=208, intrinsic_resolution=0.38)
        psf_meta.sigma_fit_params = [np.float64(0.03235363042582603), np.float64(0.11684338873367237), np.float64(0)] # This is the parameter use in generation, 
                                                                                                                    # based on experimental mesurement on the 
                                                                                                                    # spect system used for the experimental 
                                                                                                                    # IEC aquisition.
        psf_transform = SPECTPSFTransform(psf_meta)

        # System matrix
        system_matrix = SPECTSystemMatrix(
            obj2obj_transforms = [attenuation_transform, psf_transform],    # Just remove transform if you doesn't want to reconstruct with att/psf modeling
            proj2proj_transforms = [],                                      # use system_matrix.forward/system_matrix.backward to do Ax/A^Ty
            object_meta = object_meta,
            proj_meta = proj_meta)
        return (system_matrix, proj.unsqueeze(0).unsqueeze(0).to(device)) # proj.shape = (1,1,theta,x,y)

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
    r"""Define the CNN Net and a ramp filter in order to denoise the Poisson noise directly from the Sinogramm"""
    def __init__(self, proj, sigma_scale,physic):

        super(Sino_Net, self).__init__()
        self.proj = proj
        
        if DATA_DIR.endswith('VP_single_activity/train.h5') : 
            self.batch_size = self.proj.shape[0]
        else : 
            self.batch_size = 1

        self.cnn = RUNet()
        self.cnn2 = RUNet()
        self.relu = nn.ReLU()
        self.sigma_scale = sigma_scale
        self.physic = physic

    def forward(self, sino : torch.tensor, physics=None):
        r"""Denoise the sinogramm by appliying the cnn then de ramp filter"""

        cnn_input = sino

        cnn_sino = self.cnn(cnn_input) 

        if DATA_DIR.endswith('VP_single_activity'):
            for batch in range(self.batch_size) : 
                L_bp = []
                bp = (Projection_CNN.apply(self.physic[batch], cnn_sino[batch], "backward"))
                bp_norm = (bp - torch.mean(bp))/(torch.var(bp) + 1e-6)
                L_bp.append(bp_norm)
            bp_norm = torch.stack(L_bp,dim=0).unsqueeze(1)
        else :
            bp = MLEM(sino = cnn_sino.squeeze(0).squeeze(0), matrix = self.physic)
            bp_norm = (bp_norm - torch.mean(bp_norm))/(torch.var(bp_norm) + 1e-6)

        cnn_bp = self.cnn2(bp_norm.unsqueeze(0).unsqueeze(0))
    

        return cnn_bp


class Reconstruction():
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.input_path = Path(DATA_DIR)
        self.output_path = Path(MODELS_DIR)
        self.system_matrix, self.proj = init(self.input_path)
        self.proj = self.proj.to(self.device)
        self.cnn1 = None
        self.cnn2 = None
        self.recon_img = None

        self.LOSS = {}
        self.NRMSE = {}
        self.CNR = {}
        self.RC = {}
        self.CRC = {}

        if DATA_DIR.endswith("VP_single_activity/train.h5") :
            self.num_batches = 4
            self.batch_size = self.proj.shape[0]/self.num_batches
            self.batched_proj = torch.split(self.proj, self.batch_size, dim=0)
            self.labels = None
            self.src = None
    
        else :
            self.batch_size = 1
            self.labels = load_mha_as_torch(METRIC_LABEL_DIR, self.device)
            self.src = load_mha_as_torch(METRIC_SOURCE_DIR, self.device)

    
    def train(self, epochs, sigma_scale, directory, file_name) : 

        loss_name = 'MSE'
        self.sigma_scale = sigma_scale
        self.cnn1 = RUNet()
        self.cnn2 = RUNet()

        name = str(file_name)
        cnn_file = name + ".pth"
        loss_file = "loss_" + cnn_file
        nrmse_file = "nrmse_" + cnn_file
        cnr_file = "cnr_" + cnn_file
        rc_file = "rc_" + cnn_file
        crc_file = "crc_" + cnn_file

        self.recon_img = Sino_Net(self.proj, self.sigma_scale, self.system_matrix).to(self.device)

        start_time = time.perf_counter()

        for file in directory.iterdir():
            if file.name == cnn_file:
                self.recon_img.load_state_dict(torch.load(directory / cnn_file, weights_only = False))

                loss = torch.load(directory / loss_file, weights_only = False)
                nrmse = torch.load(directory / nrmse_file, weights_only = False)
                if DATA_DIR.endswith("IEC_Exp") :  #Those metrics are only usefull with the IEC Exp
                    cnr = torch.load(directory / cnr_file, weights_only = False)
                    rc = torch.load(directory / rc_file, weights_only = False)
                    crc = torch.load(directory / crc_file, weights_only = False)
                    self.CNR[name] = cnr
                    self.RC[name] = rc
                    self.CRC[name] = crc
                self.LOSS[name] = loss
                self.NRMSE[name] = nrmse

                self.apply(file_name)
                return

        self.LOSS[name] = []
        self.NRMSE[name] = []
        if DATA_DIR.endswith("IEC_Exp") :

            local_metrics = True
            self.CNR[name] = {'1' : [], '2' : [], '3' : [], '4' : []}
            self.RC[name] = {'1' : [], '2' : [], '3' : [], '4' : []}
            self.CRC[name] = {'1' : [], '2' : [], '3' : [], '4' : []}

        elif DATA_DIR.endswith('VP/0') :   
            local_metrics = True                                                 # 1 = Liver | 2 = kidney | 3 = colon 
            self.CNR[name] = {'1' : [], '2' : [], '3' : []}
            self.RC[name] = {'1' : [], '2' : [], '3' : []}
            self.CRC[name] = {'1' : [], '2' : [], '3' : []}
        
        else : 
            local_metrics = False
        

        self.recon_img.train()
        optimizer = torch.optim.Adam(self.recon_img.parameters(), lr=1e-04)
        data = [self.proj]
        loss_fn = torch.nn.MSELoss()
        loss = 0 
        for proj in data:
            for ep in range(epochs):
                if self.batch_size == 1 :
                    recon = self.recon_img(proj).squeeze(0).squeeze(0) 
                    rec_fp = Projection_CNN.apply(self.system_matrix, recon, "forward")
                    loss = loss_fn(rec_fp, proj)
                else : 
                    recon = self.recon_img(proj)
                    for k in range(self.batch_size) :
                        rec_fp = Projection_CNN.apply(self.system_matrix[k], recon[k].squeeze(0), "forward")
                        loss += loss_fn(rec_fp,proj[k].squeeze(0))
                    loss = loss/self.batch_size
                
                self.LOSS[name].append(loss.item())

                with torch.no_grad() :

                    recon_ep = recon * torch.pi / self.system_matrix.proj_meta.shape[0]

                if DATA_DIR.endswith("IEC_Exp"):
                            metrics = Metrics_IEC
                            n_regions = 4
                elif DATA_DIR.endswith('VP/0') :
                            metrics = Metrics_VP
                            n_regions = 3
                else : 
                    n_regions = 0

                if n_regions > 0 :     
                    for k in range(n_regions):
                        region = k + 2
                        key = f"{k+1}"
                        self.CNR[name][key].append(metrics.CNR(recon_ep, region, self.labels))
                        self.RC[name][key].append(metrics.RC(recon_ep, region, self.labels, self.src))
                        self.CRC[name][key].append(metrics.CRC(recon_ep, region, self.labels, self.src))
                #elif DATA_DIR.endswith('VP_single_activity') :

                 
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

        torch.save(self.recon_img.state_dict(), directory / cnn_file)
        torch.save(self.LOSS[name], directory / loss_file)

        if n_regions > 0 :

            torch.save(self.NRMSE[name], directory / nrmse_file)

            if local_metrics : 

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
                if DATA_DIR.endswith("VP_single_activity/train.h5") :
                    k = -1
                    with h5py.File(TEST_DIR, "r") as f :

                        for patient in f.keys() : 


                            #saving the direct reconstruction into a dedicated folder
                            k += 1
                            recon = self.recon_img(self.proj)[k].squeeze(0) * torch.pi / self.system_matrix[k].proj_meta.shape[0]
                            out = patient + ".nii.gz"
                            save_image(Path("apply_img/direct_recon")/out, recon)


                            #saving the overfitted reconstruction into a dedicated folder
                            cloned = Sino_Net(self.proj, self.sigma_scale, self.system_matrix).to(self.device)
                            cloned.load_state_dict(self.recon_img.state_dict())
                            cloned.train()


                            #overtfiting training loop
                            for m in range (5) : 
                                optimizer = torch.optim.Adam(cloned.parameters(), lr=1e-04)
                                loss_fn = torch.nn.MSELoss()
                                cloned_fp = Projection_CNN.apply(self.system_matrix[k], cloned[k].squeeze(0), "forward")
                                loss = loss_fn(cloned_fp,self.proj[k].squeeze(0))
                                loss.backward()
                                optimizer.step()
                                optimizer.zero_grad()
                            recon_overfitted = cloned[k].squeeze(0) * torch.pi / self.system_matrix[k].proj_meta.shape[0]
                            save_image(Path("apply_img/overfitted_recon")/ patient + ".nii.gz", recon_overfitted)
                        return

                # sino = self.fbpnet(self.proj)
                filtred_bp = self.recon_img(self.proj).squeeze(0).squeeze(0)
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
    train_parser.add_argument("--sigma_scale", type = int, required= True, help = "Proportion of Gaussian noise of the sinogramm to add to the Net")
    train_parser.add_argument("--name", type = str, required = True, help = "Output file name")
    train_parser.add_argument("--env", type=str, choices=["local","jz"], default="local", required=True, help="What environment whould you like to train on ? -'local' or 'jz'")
    train_parser.add_argument("--data", type=str, choices = ["IEC_EXP", "VP_0", "VP_1", "VP_2", "VP_3", "VP_single_activity"], required=True, help= "On which Patient whould you like to train on ?")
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

    app = Reconstruction()
    directory = Path(cfg["output_main"])

    if args.command == "train":
        app.train(args.epochs, args.sigma_scale, directory, args.name)


if __name__ == "__main__":
    main()
