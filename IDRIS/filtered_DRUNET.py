import torch
import torch.nn as nn
import argparse
from pathlib import Path
import SimpleITK as sitk
import numpy as np
import os
import matplotlib.pyplot as plt
from pytomography.projectors.SPECT import SPECTSystemMatrix
from pytomography.transforms.SPECT import SPECTAttenuationTransform, SPECTPSFTransform
from pytomography.io.SPECT import dicom
from Metrics_IEC import load_mha_as_torch, rescale, NRMSE, CNR, RC, CRC
from self_augmentation import Augmentation
from matplotlib.widgets import Slider
from NET import DRUNet, ResNet, Flat_UNet, UNet, RUNet, RUNet2, CNN
from LOSS import DeepInvNETWrapper, DeepInvPureWrapper, DeepInvSureWrapper, DeepInvUnsureWrapper, Loss_PG_UNSURE, Loss_UNSURE_Poiss, Loss_UNSURE, Loss_KL, Loss_GR2R_NLL, Loss_PURE, Loss_SURE

def get_str(number):
    diff = number - int(number)
    zero = ""
    while diff != 0:
        number *= 10
        diff = number - int(number)
        zero += "0"
    return zero + str(int(number))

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
    image_np = image_torch.cpu().numpy()
    image_itk = sitk.GetImageFromArray(image_np)
    sitk.WriteImage(image_itk, path)

def Filtrage(projections, filtre):
    r"""Filter a set of projections using a filter function.
    Returns the filtered projections.

    :param torch.Tensor projections: projections to be filtered.
    :param callable filtre: filter function to be applied.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    freq_fft = torch.fft.fftfreq(projections.shape[-2]).reshape((-1,1)).to(device)
    filter_total = filtre(freq_fft)
    proj_fft = torch.fft.fft(projections, axis=-2)
    proj_fft = proj_fft* filter_total
    proj_filtered = torch.fft.ifft(proj_fft, axis=-2).real
    return proj_filtered

def RampFilter(w):
    r"""Ramp filter function.
    Returns the absolute value of the entry tensor.

    :param torch.Tensor w: input tensor.
    """    
    return torch.abs(w)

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

class FBP_CNN_Net(nn.Module):
    r"""Define the FBP CNN network that combines backward pojection a CNN and forward projection. This is the core of the method."""
    def __init__(self, cnn, sino, matrix, sigma_scale):
        r"""Initialize the FBP CNN network.
        
        :param cnn: CNN to be used for denoising
        :param sino: sinogram to be used for initialization
        :param matrix: system matrix to be used for projection operations
        """
        super(FBP_CNN_Net, self).__init__()
        self.matrix = matrix

        self.sino_ones = torch.ones_like(sino) 
        self.sens_image = self.matrix.backward(self.sino_ones)
        self.sigma_scale = sigma_scale

        self.cnn = cnn
        self.relu = nn.ReLU()

    def forward(self, sino):
        r"""Forward pass of the FBP CNN network. Apply a backward projection, then a CNN, then a forward projection. 
        The image is normalized after the cnn.
        Returns the reconstructed sinogram.
        
        :param sino: sinogram to be reconstructed
        """
        sino = Filtrage(sino, RampFilter)
        bp = Projection_CNN.apply(self.matrix, sino, "backward")

        sigma = self.sigma_scale * torch.mean(bp).detach()
        noise_map = sigma * torch.ones_like(bp)

        bp = bp.unsqueeze(0).unsqueeze(0)
        noise_map = noise_map.unsqueeze(0).unsqueeze(0)

        cnn_input = torch.cat([bp, noise_map], dim=1)

        bp_cnn = self.cnn(cnn_input)
        bp_norm = bp_cnn / (self.sens_image + 1e-6)
        # new_bp = bp_norm + bp

        fpsino = Projection_CNN.apply(self.matrix, bp_norm, "forward")

        return fpsino

class Reconstruction:
    r"""Reconstruction class for handling the reconstruction process.
    """
    def __init__(self):
        r"""Initialize the reconstruction process. Defining the device to work on the paths and the projectors needed for the reconstruction.
        """

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.input_path = Path("nuclivision_dataset/IEC Exp")
        self.output_path = Path("output_main")

        self.system_matrix, self.proj = init(self.input_path)
        self.proj = self.proj.to(self.device)

        self.cnn = None
        self.fbpnet = None

        bp_init = self.system_matrix.backward(self.proj)
        recon_init = bp_init * torch.pi / self.system_matrix.proj_meta.shape[0]
        self.img_init = recon_init

        self.LOSS = {}
        self.NRMSE = {}
        self.CNR = {}
        self.RC = {}
        self.CRC = {}

        self.labels = load_mha_as_torch("metrics/labels_4mm.mha", self.device)
        self.src = load_mha_as_torch("metrics/source_4mm.mha", self.device)

        self.increase = Augmentation(self.proj, self.system_matrix, self.device)
    
    def train(self, epochs, bruit, loss_name, directory, augmentation, file_name, num, sigma_scale):
        r"""Train the FBP CNN network depending on the parameters given. Load the cnn if aleady exists. At the end apply 
        the trained network to the test data.
        
        :param epochs: number of epochs to train
        :param bruit: whether to add Poisson noise to the data (every epochs)
        :param loss_name: name of the loss function to use
        :param directory: directory where the trained network is saved
        :param augmentation: whether to use data augmentation
        :param file_name: name of the file to save the trained network
        :param num: number of augmented samples to generate
        """
        
        self.cnn = DRUNet().to(self.device)
        self.fbpnet = FBP_CNN_Net(self.cnn, self.proj, self.system_matrix, sigma_scale).to(self.device)

        if augmentation == "Y":
            name =  "filtered_" + loss_name + "_" + str(num) + "x" + str(epochs) + "_DRUNet_" + bruit + "_" + augmentation + "_sigma" + get_str(sigma_scale)
        else:
            name =  "filtered_" + loss_name + "_" + str(epochs) + "_DRUNet_" + bruit + "_" + augmentation + "_sigma" + get_str(sigma_scale)

        cnn_file = name + ".pth"
        loss_file = "loss_" + cnn_file
        nrmse_file = "nrmse_" + cnn_file
        cnr_file = "cnr_" + cnn_file
        rc_file = "rc_" + cnn_file
        crc_file = "crc_" + cnn_file

        for file in directory.iterdir():
            if file.name == cnn_file:
                self.fbpnet.load_state_dict(torch.load(directory / cnn_file, weights_only = False))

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
        
        optimizer = torch.optim.Adam(self.fbpnet.parameters(), lr=1e-04)

        if augmentation == "Y":
            data = self.increase.Sinos(int(num))
        else:
            data = [self.proj]

        for proj in data:
            for ep in range(epochs):
                rec_fp = self.fbpnet(proj)

                model = DeepInvNETWrapper(self.fbpnet)

                if bruit == "Y":
                    noise = torch.poisson(proj)
                    scalar = np.random.random_sample()/2
                    # scalar = 0.35
                    noise = torch.mul(noise, scalar)
                    rec_fp = noise + rec_fp

                if loss_name == "PG_UNSURE":
                    loss = Loss_PG_UNSURE(rec_fp, proj, self.fbpnet, self.device)
                elif loss_name == "PURE":
                    loss_fun = DeepInvPureWrapper(self.system_matrix)
                    loss = loss_fun(self.proj, rec_fp, model)
                    # loss = Loss_PURE(rec_fp, proj, self.fbpnet, self.device)
                elif loss_name == "SURE":
                    loss_fun = DeepInvSureWrapper(self.system_matrix)
                    loss = loss_fun(self.proj, rec_fp, model)
                    # loss = Loss_SURE(rec_fp, proj, self.fbpnet, self.device)
                elif loss_name == "UNSURE_Poiss":
                    loss = Loss_UNSURE_Poiss(rec_fp, proj, self.fbpnet, self.device)
                elif loss_name == "UNSURE":
                    loss_fun = DeepInvUnsureWrapper(self.system_matrix)
                    loss = loss_fun(self.proj, rec_fp, model)
                    # loss = Loss_UNSURE(rec_fp, proj, self.fbpnet, self.device)
                elif loss_name == "KL":
                    loss = Loss_KL(rec_fp, proj, 1e-8)
                    # loss = Loss_KL.apply(rec_fp, self.proj, 1e-8)
                elif loss_name == "MSE":
                    loss_fun = torch.nn.MSELoss()
                    loss = loss_fun(rec_fp, proj)
                
                self.LOSS[name].append(loss.item())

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

        torch.save(self.fbpnet.state_dict(), directory / cnn_file)
        torch.save(self.LOSS[name], directory / loss_file)
        torch.save(self.NRMSE[name], directory / nrmse_file)
        torch.save(self.CNR[name], directory / cnr_file)
        torch.save(self.RC[name], directory / rc_file)
        torch.save(self.CRC[name], directory / crc_file)

        self.apply(file_name, sigma_scale)

    
    def apply(self, name, sigma_scale):
        r"""Apply the trained FBP CNN network to a sinogram and save the result true image.
        
        :param name: name of the output file
        """
        
        self.fbpnet.eval()

        with torch.no_grad():
            sino = Filtrage(self.proj, RampFilter)
            bp = self.system_matrix.backward(sino)
            sigma = sigma_scale * torch.mean(bp).detach()
            noise_map = sigma * torch.ones_like(bp)

            cnn_input = torch.cat([bp.unsqueeze(0).unsqueeze(0), noise_map.unsqueeze(0).unsqueeze(0)], dim=1)
            filtered_bp = self.fbpnet.cnn(cnn_input)
            recon = filtered_bp * torch.pi / self.system_matrix.proj_meta.shape[0]

            out = name + ".nii.gz"

            recon.transpose_(0, 2)
            
            save_image(self.output_path/out, recon)


def main():
    r"""Core of the reconstruction pipeline. Using argparse to enter the argument needed for the training process.
    """
    parser = argparse.ArgumentParser(
        description="Reconstruction pipeline using FBP + CNN"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)


    train_parser = subparsers.add_parser("train", help="Train a model")
    train_parser.add_argument("--epochs", type = int, required = True, help = "Number of epochs")
    train_parser.add_argument("--loss", type = str, required = True, help = "Loss name (KL, MSE, etc.)")
    train_parser.add_argument("--augmentation", type = str, choices = ["Y", "N"], required = True, help = "Data augmentation (Y/N)")
    train_parser.add_argument('--num', type = int, help = "Number of augmented data")
    train_parser.add_argument("--noise", type = str, choices = ["Y", "N"], default = "N", help = "Add noise (Y/N)")
    train_parser.add_argument("--name", type = str, required = True, help = "Output file name")
    train_parser.add_argument("--sigma_scale", type = float, required = True, help = "Sigma scale for noise level")

    args = parser.parse_args()

    app = Reconstruction()
    directory = Path("Main_save")

    if args.command == "train":
        noise = "N" if args.augmentation == "Y" else args.noise
        num = args.num if args.augmentation == "Y" else None
        app.train(args.epochs, noise, args.loss, directory, args.augmentation, args.name, num, args.sigma_scale)

if __name__ == "__main__":
    main()