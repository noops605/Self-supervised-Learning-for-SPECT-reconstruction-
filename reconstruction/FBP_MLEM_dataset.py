import torch
import SimpleITK as sitk 
import h5py
from torch.utils.data import Dataset 
import matplotlib.pyplot as plt 
import numpy as np
from utils.data_utils import HDF5Dataset, save_image, open_image
from pytomography.projectors.SPECT import SPECTSystemMatrix
from pytomography.transforms.SPECT import SPECTAttenuationTransform, SPECTPSFTransform
from pytomography.metadata.SPECT import SPECTObjectMeta, SPECTProjMeta
from pytomography.io.SPECT import dicom

h5_path = "/lustre/fsn1/projects/rech/hbu/upf11fz/VP_single_activity/test.h5"

dataset = HDF5Dataset(h5_path)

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

system_matrix, projections, rm = init(h5_path)

for patient in range(projections.shape[0]):
    recon_fbp = FBP(projections[patient].squeeze(0), RampFilter, system_matrix[patient])
    recon_mlem = MLEM(projections[patient].squeeze(0), system_matrix[patient], n_iters=10)
    save_image( f"/lustre/fswork/projects/rech/hbu/upf11fz/Self-supervised-Learning-for-SPECT-reconstruction-/IDRIS/apply_img/fbp_patient_{patient}.nii.gz", recon_fbp)
    save_image( f"/lustre/fswork/projects/rech/hbu/upf11fz/Self-supervised-Learning-for-SPECT-reconstruction-/IDRIS/apply_img/mlem_patient_{patient}.nii.gz",recon_mlem)
        