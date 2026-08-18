from importlib.metadata import requires

from numpy import require, save
import torch
import SimpleITK as sitk
from pathlib import Path
from IDRIS.Main_pipeline4Dataset_sinodeblurring import Sino_Net
from utils.data_utils import save_image, open_image, HDF5Dataset

with torch.no_grad() : 

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    recon_img = Sino_Net().to(device)
    model_path = "/home/rmilhoud/SPECT_self_sup_denoising-main/multinoise/models/RuNet_UNPURE_multinoise_g10_50.pth"
    state = torch.load(model_path, map_location = device)
    recon_img.load_state_dict(state)


    sino_path = "/home/rmilhoud/SPECT_self_sup_denoising-main/multinoise/test/10.h5"
    dataset = HDF5Dataset(h5_path = sino_path)
    dict = dataset.__getitem__(idx = 0)
    sino = dict["proj"][0].unsqueeze(0).unsqueeze(0)
    sino_deblur = recon_img(sino)[0].squeeze(0).squeeze(0)
    print(sino_deblur.shape)
    save_path = Path("/home/rmilhoud/SPECT_self_sup_denoising-main/multinoise/sino_visu/RuNet_UNPURE_multinoise_g10_50sample_patient0(0).nii.gz")
    save_image(path = save_path, image_torch = sino.squeeze(0).squeeze(0))

