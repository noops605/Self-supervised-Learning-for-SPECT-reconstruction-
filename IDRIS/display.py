import torch
import torch.nn as nn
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
from NET import ResNet, Flat_UNet, UNet, RUNet, RUNet2,DRUNet
from LOSS import Loss_PG_UNSURE, Loss_UNSURE_Poiss, Loss_UNSURE, Loss_KL, Loss_GR2R_NLL, Loss_PURE, Loss_SURE

def load_img_as_torch(path, device):
    r"""Load a .mha file and return it as a torch tensor on the given device.
    Returns the tensor.
    
    :param str path: path to the .mha file.
    :param torch.device device: device to load the tensor on.
    """
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img)
    tensor = torch.from_numpy(arr).float().to(device)
    return tensor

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
    def __init__(self, cnn, sino, matrix):
        r"""Initialize the FBP CNN network.
        
        :param cnn: CNN to be used for denoising
        :param sino: sinogram to be used for initialization
        :param matrix: system matrix to be used for projection operations
        """
        super(FBP_CNN_Net, self).__init__()
        self.matrix = matrix

        self.sino_ones = torch.ones_like(sino) 
        self.sens_image = self.matrix.backward(self.sino_ones)

        self.cnn = cnn
        self.relu = nn.ReLU()

    def forward(self, sino):
        r"""Forward pass of the FBP CNN network. Apply a backward projection, then a CNN, then a forward projection. 
        The image is normalized after the cnn.
        Returns the reconstructed sinogram.
        
        :param sino: sinogram to be reconstructed
        """
        bp = Projection_CNN.apply(self.matrix, sino, "backward")

        bp_cnn = self.cnn(bp)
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
        self.directory = Path("Main_save")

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

        self.cnns = {}
        i = 0
        for file in self.directory.iterdir():
            if file.name.split('_')[0] != "loss" and file.name.split('_')[0] != "cnr" and file.name.split('_')[0] != "rc" and file.name.split('_')[0] != "crc" and file.name.split('_')[0] != "nrmse":
                self.cnns[i] = file.name.split(".")[0]
                i += 1


    def plot_loss(self):
        r"""Plot the loss per epochs or the loaded network.
        """

        for key in self.LOSS:
            plt.plot(self.LOSS[key], label = key)
        plt.legend(loc = 'best')
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.show()

    def plot_nrmse(self):
        r"""Plot the NRMSE per epochs or the loaded network.
        """

        for key in self.NRMSE:
            plt.plot(self.NRMSE[key], label = key)
        plt.legend(loc = 'best')
        plt.xlabel("Epoch")
        plt.ylabel("Normalized Root Mean Squared Error")
        plt.show()

    def plot_cnr(self):
        r"""Plot the CNR per epochs or the loaded network, depending on the sphere selected. Either 1 to 4 or all.
        """

        sphere = input("Which sphere : ")
        if sphere == "all":
            for i in range(1,5):
                for key in self.CNR:
                    plt.subplot(2,2,i)
                    plt.plot(self.CNR[key][f'{i}'], label = key)
                plt.legend(loc = 'best')
                plt.xlabel("Epoch")
                plt.ylabel(f"Contrast-to-Noise Ratio of sphere {i}")
            plt.show()
        else:
            for key in self.CNR:
                plt.plot(self.CNR[key][sphere], label = key)
            plt.legend(loc = 'best')
            plt.xlabel("Epoch")
            plt.ylabel(f"Contrast-to-Noise Ratio of sphere {sphere}")
            plt.show()
    
    def plot_rc(self):
        r"""Plot the Recovery Coefficient per epochs or the loaded network, depending on the sphere selected. Either 1 to 4 or all.
        """

        sphere = input("Which sphere : ")
        if sphere == "all":
            for i in range(1,5):
                for key in self.RC:
                    plt.subplot(2,2,i)
                    plt.plot(self.RC[key][f'{i}'], label = key)
                plt.legend(loc = 'best')
                plt.xlabel("Epoch")
                plt.ylabel(f"Recovery Coefficient of sphere {i}")
            plt.show()
        else:
            for key in self.RC:
                plt.plot(self.RC[key][sphere], label = key)
            plt.legend(loc = 'best')
            plt.xlabel("Epoch")
            plt.ylabel(f"Recovery Coefficient of sphere {sphere}")
            plt.show()

    def plot_crc(self):
        r"""Plot the Contrast Recovery Coefficient per epochs or the loaded network, depending on the sphere selected. Either 1 to 4 or all.
        """

        sphere = input("Which sphere : ")
        if sphere == "all":
            for i in range(1,5):
                for key in self.CRC:
                    plt.subplot(2,2,i)
                    plt.plot(self.CRC[key][f'{i}'], label = key)
                plt.legend(loc = 'best')
                plt.xlabel("Epoch")
                plt.ylabel(f"Contrast Recovery Coefficient of sphere {i}")
            plt.show()
        else:
            for key in self.CRC:
                plt.plot(self.CRC[key][sphere], label = key)
            plt.legend(loc = 'best')
            plt.xlabel("Epoch")
            plt.ylabel(f"Contrast Recovery Coefficient of sphere {sphere}")
            plt.show()

    def plot_line_profil(self):
        r"""Plot the line profile of the reconstruction compared with the ground truth IEC phantom. Sliders enable
        to change the depth and height of the line profile."""
        images = {}
        iter = 0
        for file in self.output_path.iterdir():
            images[iter] = file.name
            iter += 1
            print(f"{iter - 1}: {file.name}")
        choix = int(input("Choice : "))
        recon = load_img_as_torch(self.output_path / images[choix], self.device)

        recon_norm = rescale(recon, self.labels, self.src)

        recon_norm = recon_norm.detach().cpu()
        src = self.src.detach().cpu()

        fig, ax = plt.subplots()
        plt.subplots_adjust(bottom=0.25)

        line_recon, = ax.plot(recon_norm[64, :, 64], label = "Reconstruction", color="red")

        line_src, = ax.plot(src[64, :, 64], label = "Source", color="black")

        ax.set_xlabel("Pixel")
        ax.set_ylabel("Intensity")
        ax.set_title(f"Line profile depth={64}, height={64}")
        ax.legend()
        ax.grid(True)

        ax_depth = plt.axes([0.15, 0.1, 0.7, 0.03])
        ax_height = plt.axes([0.15, 0.05, 0.7, 0.03])

        slider_depth = Slider(ax_depth, "Depth", 0, 127, valinit = 64, valstep = 1)
        slider_height = Slider(ax_height, "Height", 0, 127, valinit = 64, valstep = 1)

        def update(val):
            depth = int(slider_depth.val)
            height = int(slider_height.val)

            line_recon.set_ydata(recon_norm[depth, :, height])
            line_src.set_ydata(src[depth, :, height])

            ax.set_title(f"Line profile depth={depth}, height={height}")

            fig.canvas.draw_idle()

        slider_depth.on_changed(update)
        slider_height.on_changed(update)

        plt.show()


    def load_model(self, directory):
        r"""Load a model from a given directory if it exists. Choose the CNN type and model name.
        """

        print("Choose a cnn : ")
        for i, name in enumerate(self.cnns.values()):
            print(f"{i} : {name}")
        choice = int(input("Choice : "))
        model_name = self.cnns[choice]

        cnn_file = model_name + ".pth"
        loss_file = "loss_" + cnn_file
        nrmse_file = "nrmse_" + cnn_file
        cnr_file = "cnr_" + cnn_file
        rc_file = "rc_" + cnn_file
        crc_file = "crc_" + cnn_file

        cnn_type = model_name.split("_")[3]

        for file in directory.iterdir():
            if file.name == cnn_file:
                if cnn_type == "ResNet":
                    self.cnn = ResNet().to(self.device)
                elif cnn_type == "UNet":
                    self.cnn = UNet().to(self.device)
                elif cnn_type == "Flat_Unet":
                    self.cnn = Flat_UNet().to(self.device)
                elif cnn_type == "RUNet":
                    self.cnn = RUNet().to(self.device)
                elif cnn_type == "DRUNet":
                    self.cnn = DRUNet().to(self.device)
                self.fbpnet = FBP_CNN_Net(self.cnn, self.proj, self.system_matrix).to(self.device)
                
                loss = torch.load(directory / loss_file, weights_only = False)
                nrmse = torch.load(directory / nrmse_file, weights_only = False)
                cnr = torch.load(directory / cnr_file, weights_only = False)
                rc = torch.load(directory / rc_file, weights_only = False)
                crc = torch.load(directory / crc_file, weights_only = False)
                self.LOSS[model_name] = loss
                self.NRMSE[model_name] = nrmse
                self.CNR[model_name] = cnr
                self.RC[model_name] = rc
                self.CRC[model_name] = crc
    
    def unload_model_metrics(self):
        r"""Unload model metrics from memory.
        """

        print("Choose a cnn : ")
        for i, name in enumerate(self.LOSS.keys()):
            print(f"{i} : {name}")
        choice = int(input("Choice : "))
        model_name = list(self.LOSS.keys())[choice]

        del self.LOSS[model_name]
        del self.NRMSE[model_name]
        del self.CNR[model_name]
        del self.RC[model_name]
        del self.CRC[model_name]


def main():
    r"""Core of the reconstruction pipeline. Menu to decide what to do, i.e one of the methods available in the Reconstruction class.
    """
    
    app = Reconstruction()
    directory = Path("Main_save")
    
    while True:
        print("\n=== Menu ===")
        print("1. Load model")
        print("2. Unload model metrics")
        print("3. Display LOSS")
        print("4. Display NRMSE")
        print("5. Display CNR")
        print("6. Display RC")
        print("7. Display CRC")
        print("8. Display a line profil")
        print("9. Quit")
        
        choice = input("Choix : ").strip()
        
        if choice == "1":
            app.load_model(directory)
        elif choice == "2":
            app.unload_model_metrics()
        elif choice == "3":
            app.plot_loss()
        elif choice == "4":
            app.plot_nrmse()
        elif choice == "5":
            app.plot_cnr()
        elif choice == "6":
            app.plot_rc()
        elif choice == "7":
            app.plot_crc()
        elif choice == "8":
            app.plot_line_profil()
        elif choice == "9":
            break


if __name__ == "__main__":
    main()