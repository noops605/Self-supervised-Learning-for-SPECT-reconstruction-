import torch
import torch.nn as nn

class MetaSin(nn.Module):
    r"MetaSin activation function, it takes in input an integer which represent the number of parameters the activation function have to learn"

    def __init__(self,K : int) : 
        super().__init__()
        self.K = K

        c_init = torch.zeros(K + 1, dtype = torch.float32)
        c_init[0] = 1.0
        self.c = nn.Parameter(c_init)

        f_init = torch.arange(K, dtype=torch.float32)
        self.f = nn.Parameter(f_init)

        p_init = torch.rand(K)* torch.pi
        self.p = nn.Parameter(p_init)

    def forward(self, x):
        x_expanded = x.unsqueeze(-1)
        res = torch.sin(self.f * x_expanded + self.p)
        res = (self.c[1:] * res).sum(dim=-1)
        return res + self.c[0] * x.relu()

