import torch
import deepinv
from deepinv.loss import SurePoissonLoss, SureGaussianLoss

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


def Loss_SURE(rec, proj, net, device):
    r"""Compute the SURE loss for self-supervised denoising. The loss parameters tau and sigma
    are by default set to respectively 0.01 and 1.
    Returns the computed loss.
    
    :param torch.Tensor rec: reconstructed image.
    :param torch.Tensor proj: noisy projection.
    :param torch.nn.Module net: denoising network.
    :param torch.device device: device to run computations on.
    """
    omega = torch.randn_like(proj).to(device)

    f_y_tau = net(proj + 0.01 * omega)
    diff = (f_y_tau - proj) / 0.01

    trace = torch.sum(omega * diff)

    loss = torch.sum((rec - proj) ** 2) + 2 * trace - proj.numel()

    return loss

def Loss_PURE(rec, proj, net, device):
    r"""Compute the PURE loss for self-supervised denoising. The loss parameters tau, sigma and gamme
    are by default set to respectively 0.01, 1 and 1.
    Returns the computed loss.

    :param torch.Tensor rec: reconstructed image.
    :param torch.Tensor proj: noisy projection.
    :param torch.nn.Module net: denoising network.
    :param torch.device device: device to run computations on.
    """
    omega = torch.randn_like(proj).to(device)

    f_y_tau = net(proj + 0.01 * omega)
    diff = (f_y_tau - proj) / 0.01

    coeff = proj * omega

    somme = torch.sum(coeff * diff)

    loss = torch.sum((rec - proj) ** 2) + 2 * somme

    return loss

def Loss_GR2R_NLL(rec, proj):
    r"""Compute the negative log-likelihood loss for the generalized Recorrupted-to-Recorrupted one.
    Returns the computed loss.
    
    :param torch.Tensor rec: reconstructed image.
    :param torch.Tensor proj: noisy projection.
    """
    rec = torch.clamp(rec, min = 1e-8)

    loss = torch.sum(rec - proj * torch.log(rec))

    return loss


def Loss_UNSURE(rec, proj, net, device):
    r"""Compute the UNSURE loss for self-supervised denoising. The loss parameters tau and eta
    are by default set to respectively 0.01 and 1.
    Returns the computed loss.
    
    :param torch.Tensor rec: reconstructed image.
    :param torch.Tensor proj: noisy projection.
    :param torch.nn.Module net: denoising network.
    :param torch.device device: device to run computations on.
    """
    b = torch.randn_like(proj).to(device)
    rec_bruit = net(proj + 0.01 * b).to(device)

    diff = (rec_bruit - rec).to(device)
    div = (torch.sum(b * diff) / 0.01).to(device)

    loss = torch.sum((rec - proj) ** 2) + 2 * div

    return loss

def Loss_UNSURE_Poiss(rec, proj, net, device):
    r"""Compute the UNSURE loss for self-supervised denoising, but instead of using Gaussian noise, it uses Poisson noise.
    The loss parameters tau and eta are by default set to respectively 0.01 and 1.
    Returns the computed loss.

    :param torch.Tensor rec: reconstructed image.
    :param torch.Tensor proj: noisy projection.
    :param torch.nn.Module net: denoising network.
    :param torch.device device: device to run computations on.
    """
    # tau = 0.01 ; eta = 1
    b = torch.poisson(proj).to(device)
    rec_bruit = net(proj + 0.001 * b).to(device)

    diff = (rec_bruit - rec).to(device)
    div = (torch.sum(torch.transpose(b, 1, 2) * diff) / 0.001).to(device)

    loss = torch.sum((rec - proj) ** 2) + 2 * div

    return loss

def Loss_PG_UNSURE(rec, proj, cnn, device):
    r"""Compute the PG_UNSURE loss for self-supervised denoising. The loss parameters tau, eta and gamma
    are by default set to respectively 0.01, 1 and 1.
    Returns the computed loss.
    
    :param torch.Tensor rec: reconstructed image.
    :param torch.Tensor proj: noisy projection.
    :param torch.nn.Module net: denoising network.
    :param torch.device device: device to run computations on."""
    # tau = 0.01 ; eta = 1 ; gamma = 1
    poisson = torch.poisson(proj.clamp(min = 1e-5)).to(device)
    b_p = (poisson - proj) / torch.sqrt(proj + 1e-5).to(device)

    b_g = torch.randn_like(proj).to(device)

    b = b_p + b_g

    rec_bruit = cnn(proj + 0.01 * b).to(device)

    diff = (rec_bruit - rec).to(device)
    div = (torch.sum(b * diff) / 0.01).to(device)

    loss = torch.sum((rec - proj) ** 2) + 2 * div

    return loss

def Loss_KL(rec, proj, eps):
    r"""Compute the KL divergence loss.
    Returns the computed loss.

    :param torch.Tensor rec: reconstructed image.
    :param torch.Tensor proj: noisy projection.
    :param float eps: small value to avoid log(0).
    """
    rec = torch.clamp(rec, min=eps)
    proj = torch.clamp(proj, min=eps)

    loss = rec - proj * torch.log(rec) 
    return loss.sum()

class Loss_KL_mean(torch.autograd.Function):
    r"""Class that implements a custom KL divergence loss that adds the mean of the projection to avoid log(0).
    Implements the forward and backward (for the autograd) passes for the custom KL divergence loss as static methods."""
    @staticmethod
    def forward(ctx, rec, proj, eps):
        r"""Forward pass for the custom KL divergence loss.
        Returns the computed loss.
        
        :param torch.Tensor rec: reconstructed image.
        :param torch.Tensor proj: noisy projection.
        :param float eps: small value to avoid log(0).
        """
        ctx.save_for_backward(rec, proj)
        ctx.eps = eps

        rec = torch.clamp(rec, min=eps)
        proj = torch.clamp(proj, min=eps)

        mean = torch.mean(proj) * 1e-3
        tens_mean = torch.full_like(proj, mean)

        loss = rec + tens_mean - proj * torch.log(rec + tens_mean)
        return loss.sum()

    @staticmethod
    def backward(ctx, grad_output):
        r"""Backward pass for the custom KL divergence loss.
        Returns the gradient of the loss.
        
        :param torch.Tensor grad_output: gradient of the output.
        """
        rec, proj = ctx.saved_tensors
        eps = ctx.eps

        rec = torch.clamp(rec, min=eps)
        proj = torch.clamp(proj, min=eps)

        mean = torch.mean(proj) * 1e-3
        tens_mean = torch.full_like(proj, mean)

        grad_rec = grad_output * (1 - proj / (rec + tens_mean))

        return grad_rec, None, None
    

class DeepInvPhysicsWrapper:
    r"""Wrapper for the physics operator, i.e the projection matrix, for the use of deep inverse methods."""
    def __init__(self, system_matrix):
        self.system_matrix = system_matrix

    def A(self, x):
        r"""The forward projection operator.
        Returns the projection of the input image.
        
        :param torch.Tensor x: input image.
        """
        return Projection_CNN.apply(self.system_matrix, x, "forward")

    def A_dagger(self, y):
        r"""The adjoint projection operator, which is actually the backward projection (and not the dagger).
        Returns the projection of the input sinogram.
        
        :param torch.Tensor y: input sinogram.
        """
        return Projection_CNN.apply(self.system_matrix, y, "backward")
    
class DeepInvNETWrapper(torch.nn.Module):
    r"""Wrapper for the FBPNet model, for the use of deep inverse methods."""
    def __init__(self, fbpnet):
        super().__init__()
        self.fbpnet = fbpnet

    def forward(self, y, physics = None):
        r"""Forward pass for the FBPNet wrapper.
        Returns the output of the FBPNet model.
        
        :param torch.Tensor y: input sinogram.
        :param DeepInvPhysicsWrapper physics: physics operator.
        """
        return self.fbpnet(y)
    
class DeepInvPureWrapper(torch.nn.Module):
    r"""Wrapper for the PureLoss function, for the use of deep inverse methods."""
    def __init__(self, system_matrix, gain = 1.0):
        super().__init__()
        self.physics = DeepInvPhysicsWrapper(system_matrix)
        self.loss_fn = SurePoissonLoss(gain = gain)

    def forward(self, y, rec, model):
        r"""Forward pass for the PureLoss wrapper.
        Returns the computed loss.
        
        :param torch.Tensor y: input sinogram.
        :param torch.Tensor rec: network output.
        :param torch.nn.Module model: model used for computing the loss.
        """
        loss = self.loss_fn(
            y = y,
            x_net = rec,
            physics = self.physics,
            model = model
        )
        return loss
    
class DeepInvUnsureWrapper(torch.nn.Module):
    r"""Wrapper for the UnsureLoss function, for the use of deep inverse methods."""
    def __init__(self, system_matrix, sigma = 1.0):
        super().__init__()
        self.physics = DeepInvPhysicsWrapper(system_matrix)
        self.loss_fn = SureGaussianLoss(sigma = sigma, unsure = True)

    def forward(self, y, rec, model):
        r"""Forward pass for the UnsureLoss wrapper.
        Returns the computed loss.
        
        :param torch.Tensor y: input sinogram.
        :param torch.Tensor rec: network output.
        :param torch.nn.Module model: model used for computing the loss.
        """
        loss = self.loss_fn(
            y = y,
            x_net = rec,
            physics = self.physics,
            model = model
        )
        return loss
    
class DeepInvSureWrapper(torch.nn.Module):
    r"""Wrapper for the SureLoss function, for the use of deep inverse methods."""
    def __init__(self, system_matrix, sigma = 1.0):
        super().__init__()
        self.physics = DeepInvPhysicsWrapper(system_matrix)
        self.loss_fn = SureGaussianLoss(sigma = sigma)

    def forward(self, y, rec, model):
        r"""Forward pass for the SureLoss wrapper.i
        Returns the computed loss.
        
        :param torch.Tensor y: input sinogram.
        :param torch.Tensor rec: network output.
        :param torch.nn.Module model: model used for computing the loss.
        """
        loss = self.loss_fn(
            y = y,
            x_net = rec,
            physics = self.physics,
            model = model
        )
        return loss