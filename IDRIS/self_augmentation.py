import torch
from pathlib import Path
import numpy as np

class Augmentation:
    r"""Class for handling data augmentation of sinograms."""
    def __init__(self, sino, system_matrix, device):
        r"""Initialize the augmentation class.
        
        :param sino: sinogram to be augmented
        :param system_matrix: system matrix to be used for projection operations
        :param device: device to be used for computation
        """
        self.sino = sino
        self.system_matrix = system_matrix
        self.device = device

    def Strat_1(self):
        r"""First strategy of data augmentation. Consists of multiplying the sinogram by a random scalar and adding Poisson noise.
        Returns the modified sinogram.
        """
        scalar = np.random.random_sample() * 10
        proj = torch.mul(self.sino, scalar)

        noise = torch.poisson(self.sino)

        return torch.add(noise, proj)

    def Strat_2(self):
        r"""Second strategy of data augmentation. Consists of multiplying the sinogram by a random scalar and masking some elements.
        Returns the modified sinogram.
        """
        scalar = np.random.random_sample() * 10
        proj = torch.mul(self.sino, scalar)

        remover = (torch.rand_like(self.sino) > 0.2).to(self.device)

        return proj * remover

    def Strat_3(self):
        r"""Third strategy of data augmentation. Consists of masking some elements, multiplying the sinogram by a random scalar and adding Poisson noise.
        Hence a combination of the first two strategies.
        Returns the modified sinogram.
        """
        remover = (torch.rand_like(self.sino) > 0.2).to(self.device)
        proj = self.sino * remover

        scalar = np.random.random_sample() * 10
        proj = torch.mul(proj, scalar)

        noise = torch.poisson(self.sino)

        return torch.add(noise, proj)
    
    def Sinos(self, size):
        r"""Generate a list of augmented sinograms of a given size. Choose between the three strategies above randomly each time.
        Returns the list of augmented sinograms, i.e the data.
        
        :param int size: number of augmented sinograms to generate
        """
        liste = [self.sino]

        for k in range(size):
            choice = np.random.randint(4)
            
            if choice == 1:
                liste.append(self.Strat_1())
            elif choice == 2:
                liste.append(self.Strat_2())
            else:
                liste.append(self.Strat_3())

        return liste