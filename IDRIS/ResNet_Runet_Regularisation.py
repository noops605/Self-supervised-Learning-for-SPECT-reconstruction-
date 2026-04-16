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
import nibabel as nib
from deepinv.loss.loss import Loss

from typing import TYPE_CHECKING, Callable

from identity_physics import IdentityPhysics

if TYPE_CHECKING:
    from deepinv.physics import Physics
from pytomography.projectors.SPECT import SPECTSystemMatrix
from pytomography.transforms.SPECT import SPECTAttenuationTransform, SPECTPSFTransform
from pytomography.metadata.SPECT import SPECTObjectMeta, SPECTProjMeta
from pytomography.io.SPECT import dicom
from pytomography.metadata.SPECT import spect_metadata
from Metrics_IEC import load_mha_as_torch, rescale, NRMSE, CNR, RC, CRC
from self_augmentation import Augmentation
from matplotlib.widgets import Slider
from NET import ResNet_133
from NET import RUNet
from sure4SPECT import SurePGLoss, SurePGLoss4Reg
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
        print(att_transform)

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
        return (system_matrix, proj)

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
    
class Sino_Net(nn.Module):
    r"""Define the CNN Net and a ramp filter in order to denoise the Poisson noise directly from the Sinogramm"""
    def __init__(self, sino,physic):
        super(Sino_Net, self).__init__()
        self.cnn = ResNet_133()
        self.cnn2 = RUNet()
        self.relu = nn.ReLU()
        self.sino = sino
        self.physic = physic
        self.sino_ones = torch.ones_like(sino)  #usefull for the normalisation of the data
        self.sens_image = self.physic.backward(self.sino_ones) #usefull for the normalisation of the data

    def forward(self, sino : torch.tensor, physics=None):
        r"""Denoise the sinogramm by appliying the cnn then de ramp filter"""

        cnn_input = sino

        cnn_sino = self.cnn(cnn_input)

        bp = Projection_CNN.apply(self.physic, cnn_sino, "backward")

        bp_norm = bp / (self.sens_image + 1e-6)
        bp_norm = (bp_norm - torch.mean(bp_norm))/(torch.var(bp_norm) + 1e-6)

        scaling_factor = 1/(torch.max(torch.abs(bp_norm)) + 1e-6) # to avoid the chekboard effect of the DruNet and to have a more stable training

        bp_norm = bp_norm * scaling_factor

        cnn_bp = self.cnn2(bp_norm)

        scaling_factor = 1/(torch.max(torch.abs(cnn_bp)) + 1e-6) # to avoid the chekboard effect of the DruNet and to have a more stable training

        cnn_bp = cnn_bp * scaling_factor
    

        return cnn_bp, cnn_sino,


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

        self.labels = load_mha_as_torch(METRIC_LABEL_DIR, self.device)
        self.src = load_mha_as_torch(METRIC_SOURCE_DIR, self.device)

        self.increase = Augmentation(self.proj, self.system_matrix, self.device)
    
    def train(self, epochs, alpha, beta, gamma, directory, file_name) : 

        loss_name = 'MSE'
        self.cnn1 = ResNet_133()
        self.cnn2 = RUNet()
        self.recon_img = Sino_Net(self.proj, self.system_matrix).to(self.device)
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        name = str(file_name)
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

        self.LOSS[name] = {'loss1' : [], 'loss2' : [], 'loss3' : [], 'loss' : []}
        self.NRMSE[name] = []
        if DATA_DIR.endswith("IEC_Exp") :
            self.CNR[name] = {'1' : [], '2' : [], '3' : [], '4' : []}
            self.RC[name] = {'1' : [], '2' : [], '3' : [], '4' : []}
            self.CRC[name] = {'1' : [], '2' : [], '3' : [], '4' : []}
        else :                                                    # 1 = Liver | 2 = kidney | 3 = colon 
            self.CNR[name] = {'1' : [], '2' : [], '3' : []}
            self.RC[name] = {'1' : [], '2' : [], '3' : []}
            self.CRC[name] = {'1' : [], '2' : [], '3' : []}

        self.recon_img.train()
        optimizer = torch.optim.Adam(self.recon_img.parameters(), lr=1e-04)
        data = [self.proj]
        loss_fn1 = torch.nn.MSELoss()
        loss_fn2 = SurePGLoss4Reg(sigma=0.0, gain=4.0, second_derivative=True, unsure=True)
        physic = IdentityPhysics(self.device)

        for proj in data:
            for ep in range(epochs):
                output, filtred_sino = self.recon_img(proj, physic)
                rec_fp = Projection_CNN.apply(self.system_matrix, output, "forward")

                loss1 = self.alpha*loss_fn1(rec_fp, proj)
                loss2 = self.beta*loss_fn2(y=proj, x_net=filtred_sino, physics = physic, model = self.recon_img, output=1)
                loss3 = self.gamma*loss_fn1(rec_fp, filtred_sino)

                if ep%10 == 0 :
                    print(f"Epoch {ep} - Loss1 : {loss1.item()} - Loss2 : {loss2.item()} - Loss3 : {loss3.item()}")

                
                loss = loss1 + loss2 + loss3

                self.LOSS[name]['loss1'].append(loss1.item())
                self.LOSS[name]['loss2'].append(loss2.item())
                self.LOSS[name]['loss3'].append(loss3.item())
                self.LOSS[name]['loss'].append(loss.item())

                with torch.no_grad() :

                    bp_ep = output
                    recon_ep = bp_ep * torch.pi / self.system_matrix.proj_meta.shape[0]

                    self.NRMSE[name].append(NRMSE(recon_ep, self.labels, self.src))
                if DATA_DIR.endswith("IEC_Exp") : 
                    for k in range(4):
                        self.CNR[name][f'{k+1}'].append(CNR(recon_ep, k + 2, self.labels))
                        self.RC[name][f'{k+1}'].append(RC(recon_ep, k + 2, self.labels, self.src))
                        self.CRC[name][f'{k+1}'].append(CRC(recon_ep, k + 2, self.labels, self.src))
                else : 
                    for k in range(3):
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
                filtred_bp = self.recon_img(self.proj)[0]
                recon = filtred_bp * torch.pi / self.system_matrix.proj_meta.shape[0]
                #Save the recon image with all the mask if we are in the VP case
                #if MASK_DIR is not None :
                 #   L_mask = ["mask_colon", "mask_duodenum", "mask_gallbladder", "mask_kidney_left",
                  #            "mask_kidney_right", "mask_lesion_0", "mask_lesion_1", "mask_lesion_2",
                   #             "mask_lesion_3", "mask_lesion_4", "mask_lesion_5", "mask_lesion_6",
                    #            "mask_lesion_7", "mask_lesion_8", "mask_lesion_9", "mask_liver", "mask_pancreas",
                     #             "mask_small_bowel","mask_spleen", "mask_stomach", "mask_urinary_bladder"]
                    #for mask in L_mask : 
                     #   mask_np = nib.load(str(DATA_DIR + "/segmentation/" + mask + ".nii.gz")).get_fdata()
                      #  mask_tensor = torch.tensor(mask_np, device = self.device, dtype = torch.float32)
                       # recon_mask = recon * (mask_tensor == 1)
                        #save_image(Path("apply_img")/(name + "_" + mask + ".nii.gz"), recon_mask)
             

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
    train_parser.add_argument("--alpha", type = float, required= True, help = "Proportion of the main loss it is necessary to give coherence between the two CNNs")
    train_parser.add_argument("--beta", type = float, required= True, help = "Proportion of the second loss representing the aptitude of the first net to denoise directly the sinogramm")
    train_parser.add_argument("--gamma", type = float, required= True, help = "Propotion of the third Loss representing the aptitude of the second net to recover the forward and backward operator")
    train_parser.add_argument("--name", type = str, required = True, help = "Output file name")
    train_parser.add_argument("--env", type=str, choices=["local","jz"], default="local", required=True, help="What environment whould you like to train on ? -'local' or 'jz'")
    train_parser.add_argument("--data", type=str, choices = ["IEC_EXP", "VP_0", "VP_1", "VP_2", "VP_3"], required=True, help= "On which Patient whould you like to train on ?")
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
    MODELS_DIR = cfg["models_dir"]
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
        app.train(args.epochs, args.alpha, args.beta, args.gamma, directory, args.name)


if __name__ == "__main__":
    main()
