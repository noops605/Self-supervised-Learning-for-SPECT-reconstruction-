import torch
import SimpleITK as sitk 
import h5py
from torch.utils.data import Dataset 
import matplotlib.pyplot as plt 
import numpy as np


def open_image(path):
    image_itk = sitk.ReadImage(path)
    image_np = sitk.GetArrayFromImage(image_itk)
    return torch.from_numpy(image_np)

def save_image(path,image_torch):
    image_np = image_torch.cpu().numpy()
    image_itk = sitk.GetImageFromArray(image_np)
    sitk.WriteImage(image_itk, path)

def load_mha_as_torch(path, device):
    r"""Load a .mha file and return it as a torch tensor on the given device.
    Returns the tensor.
    
    :param str path: path to the .mha file.
    :param torch.device device: device to load the tensor on.
    """
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img)
    tensor = torch.from_numpy(arr).float().to(device)
    return tensor

def split_list(alist, wanted_parts=1):
    length = len(alist)
    return [ alist[i*length // wanted_parts: (i+1)*length // wanted_parts] 
             for i in range(wanted_parts) ]


class HDF5Dataset(Dataset):
    def __init__(self, h5_path, n_patient=None):
        """
        Custom PyTorch dataset for reading HDF5 data.
        Args:
            h5_path (str): Path to the HDF5 file.
        """
        self.h5_path = h5_path
        
        # Get a list of patient groups
        with h5py.File(self.h5_path, "r") as h5_file:
            self.patients = list(h5_file.keys())[:n_patient]  # ['patient0', 'patient1', ...]

    def __len__(self):
        """Returns the number of patients."""
        return len(self.patients)

    def __getitem__(self, idx):
        with h5py.File(self.h5_path, "r") as file:  # Open file per call (worker-safe)
            patient_id = self.patients[idx]
            patient_group = file[patient_id]

            source = torch.tensor(patient_group["source"][:], dtype=torch.float32)
            attmap = torch.tensor(patient_group["attmap"][:], dtype=torch.float32)
            if "proj_no_noise" in patient_group : 
                proj_no_noise = torch.tensor(patient_group["proj_no_noise"][:], dtype=torch.float32)
            proj = torch.tensor(patient_group["proj"][:], dtype=torch.float32)
            Rm = torch.tensor(patient_group["RM"][:], dtype=torch.float32)

            name_liste = []
            masks_list = []
            if "segmentation" in patient_group:
                name_liste = list(patient_group["segmentation"].keys())
                masks_list = []
                for mask_name in name_liste:
                    mask = torch.tensor(patient_group["segmentation"][mask_name][:], dtype=torch.float32)
                    masks_list.append(mask)
        if "proj_no_noise" in patient_group: 
            
            return {"source": source, "attmap": attmap, "proj": proj, "proj_no_noise": proj_no_noise, "id": patient_id, "RM": Rm, "masks_name":name_liste, "masks": masks_list}
        
        return {"source": source, "attmap": attmap, "proj": proj, "id": patient_id, "RM": Rm, "masks_name":name_liste, "masks": masks_list}
