import torch
import math
import numpy as np
import SimpleITK as sitk
from pathlib import Path
from Metrics_IEC import NRMSE, CNR, RC, CRC, rescale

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

def main():
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    output_path = Path("output_main")

    labels = load_img_as_torch("metrics/labels_4mm.mha", device)
    src = load_img_as_torch("metrics/source_4mm.mha", device)

    images = {}
    iter = 0
    for file in output_path.iterdir():
        images[iter] = file.name
        iter += 1

    choice = None
    
    while choice != 5:
        print("\n=== Menu ===")
        print("1. Compute NRMSE")
        print("2. Compute CNR")
        print("3. Compute RC")
        print("4. Compute CRC")
        print("5. Quit")

        choice = int(input("Choix : "))

        if choice == 1:
            print("Choose a cnn : ")
            for key, value  in images.items():
                print(f"{key} : {value}")
            choix = int(input("Choice : "))
            recon = load_img_as_torch(output_path / images[choix], device)
            
            print(f"NRMSE : {NRMSE(recon, labels, src)}")
        elif choice == 2:
            print("Choose a cnn : ")
            for key, value  in images.items():
                print(f"{key} : {value}")
            choix = int(input("Choice : "))
            recon = load_img_as_torch(output_path / images[choix], device)

            sphere = input("Which sphere : ")
            if sphere == "all":
                for i in range(2, 6):
                    print(f"CNR sphere {i-1} : {CNR(recon, i, labels)}")
            else:
                print(f"CNR sphere {sphere} : {CNR(recon, int(sphere) + 1, labels)}")
        elif choice == 3:
            print("Choose a cnn : ")
            for key, value  in images.items():
                print(f"{key} : {value}")
            choix = int(input("Choice : "))
            recon = load_img_as_torch(output_path / images[choix], device)

            sphere = input("Which sphere : ")
            if sphere == "all":
                for i in range(2, 6):
                    print(f"RC sphere {i-1} : {RC(recon, i, labels, src)}")
            else:
                print(f"RC sphere {sphere} : {RC(recon, int(sphere) + 1, labels, src)}")
        elif choice == 4:
            print("Choose a cnn : ")
            for key, value  in images.items():
                print(f"{key} : {value}")
            choix = int(input("Choice : "))
            recon = load_img_as_torch(output_path / images[choix], device)
            
            sphere = input("Which sphere : ")
            if sphere == "all":
                for i in range(2, 6):
                    print(f"CRC sphere {i-1} : {CRC(recon, i, labels, src)}")
            else:
                print(f"CRC sphere {sphere} : {CRC(recon, int(sphere) + 1, labels, src)}")

    return

if __name__ == "__main__":
    main()