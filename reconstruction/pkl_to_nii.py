#!/usr/bin/env python3

import pickle
import torch
import numpy as np
import SimpleITK as sitk
from pathlib import Path
import sys


def extract_array(obj):
    """Trouve un array dans un dict ou retourne None."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy()
    if isinstance(obj, np.ndarray):
        return obj

    if isinstance(obj, dict):
        # on cherche le premier array/tensor dans le dict
        for k, v in obj.items():
            arr = extract_array(v)
            if arr is not None:
                print(f"➡ Extraction depuis la clé : {k}")
                return arr

    return None


def pkl_to_nii(pkl_path):

    pkl_path = Path(pkl_path)

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    # Extraction automatique d’un tableau
    arr = extract_array(data)

    if arr is None:
        raise TypeError("Impossible de trouver un tensor/array dans le .pkl")

    # Nettoyage
    arr = np.squeeze(arr).astype(np.float32)

    # Conversion
    img = sitk.GetImageFromArray(arr)

    # Chemin de sortie
    out_path = pkl_path.with_suffix(".nii.gz")

    sitk.WriteImage(img, str(out_path))

    print(f"✔ Fichier converti : {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage : python pkl_to_nii.py chemin/vers/fichier.pkl")
        sys.exit(1)

    pkl_to_nii(sys.argv[1])

