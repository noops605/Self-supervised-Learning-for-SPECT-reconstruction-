import torch
import torch.nn as nn
from IDRIS.activation_fn import MetaSin


def double_conv(input_channel, output_channel):
    r"""Two 3D convolutions, kernel size 3, padding 1, with ReLU activation in between.
    Returns the convolutions.

    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    conv = nn.Sequential(
        nn.Conv3d(input_channel, output_channel, kernel_size = (3, 3, 3), padding = (1, 1, 1)), nn.ReLU(),
        nn.Conv3d(output_channel, output_channel, kernel_size = (3, 3, 3), padding = (1, 1, 1))
    )
    return conv

def big_double_conv(input_channel, output_channel):
    r"""Two 3D convolutions, kernel size 3, padding 1, with ReLU activation in between.
    Returns the convolutions.

    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    conv = nn.Sequential(
        nn.Conv3d(input_channel, output_channel, kernel_size = (7, 7, 7), padding = 'same'), nn.ReLU(),
        nn.Conv3d(output_channel, output_channel, kernel_size = (7, 7, 7), padding = 'same')
    )
    return conv


def double_conv_133(input_channel, output_channel):
    r"""Two 3D convolutions, kernel size 1x3x3, padding 0x1x1, with ReLU activation in between.
    Returns the convolutions.

    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    conv = nn.Sequential(
        nn.Conv3d(input_channel, output_channel, kernel_size = (1, 3, 3), padding = (0, 1, 1)), nn.ReLU(),
        nn.Conv3d(output_channel, output_channel, kernel_size = (1, 3, 3), padding = (0, 1, 1))
    )
    return conv

def big_double_conv_133(input_channel, output_channel):
    r"""Two 3D convolutions, kernel size 1x3x3, padding 0x1x1, with ReLU activation in between.
    Returns the convolutions.

    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    conv = nn.Sequential(
        nn.Conv3d(input_channel, output_channel, kernel_size = (1, 7, 7), padding = (0, 3, 3)), nn.ReLU(),
        nn.Conv3d(output_channel, output_channel, kernel_size = (1, 7, 7), padding = (0, 3, 3))
    )
    return conv


def double_conv_U(input_channel, output_channel):
    r"""Two 3D convolutions, kernel size 3, padding 1, each followed by BatchNorm and LeakyReLU activation. Used for UNet type architectures.
    Returns the convolutions.
    
    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    conv = nn.Sequential(
        nn.Conv3d(input_channel, output_channel, kernel_size = (3, 3, 3), padding = (1, 1, 1)), nn.BatchNorm3d(output_channel), nn.LeakyReLU(),
        nn.Conv3d(output_channel, output_channel, kernel_size = (3, 3, 3), padding = (1, 1, 1)), nn.BatchNorm3d(output_channel), nn.LeakyReLU()
    )
    return conv

def double_conv_U_solobatch(input_channel, output_channel):
    r"""Two 3D convolutions, kernel size 3, padding 1, each followed by InstanceNorm and LeakyReLU activation. Used for UNet type architectures.
    Returns the convolutions.
    
    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    conv = nn.Sequential(
        nn.Conv3d(input_channel, output_channel, kernel_size = (3, 3, 3), padding = (1, 1, 1)), nn.InstanceNorm3d(output_channel), nn.LeakyReLU(),
        nn.Conv3d(output_channel, output_channel, kernel_size = (3, 3, 3), padding = (1, 1, 1)), nn.InstanceNorm3d(output_channel), nn.LeakyReLU()
    )
    return conv

def simple_conv_RU(input_channel, output_channel):
    r"""Simple 3D convolution, kernel size 3, padding 1, followed by BatchNorm and LeakyReLU activation. Used for RUNet.
    Returns the convolution.

    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    conv = nn.Sequential(
        nn.Conv3d(input_channel, output_channel, kernel_size = (3, 3, 3), padding = (1, 1, 1)), nn.BatchNorm3d(output_channel), nn.LeakyReLU()
    )
    return conv

def simple_conv_RU_solobatch(input_channel, output_channel):
    r"""Simple 3D convolution, kernel size 3, padding 1, followed by InstanceNorm and LeakyReLU activation. Used for RUNet.
    Returns the convolution.

    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    conv = nn.Sequential(
        nn.Conv3d(input_channel, output_channel, kernel_size = (3, 3, 3), padding = (1, 1, 1)), nn.InstanceNorm3d(output_channel), nn.LeakyReLU()
    )
    return conv

def conv_down(input_channel):
    r"""Downsample 3D convolution with kernel size 3, stride 2, padding 1.
    Returns the convolution.

    :param int input_channel: number of input channels.
    """
    conv = nn.Conv3d(input_channel, input_channel, kernel_size = (4, 4, 4), stride = (2, 2, 2), padding = (1, 1, 1)) # to be coherent with conv_up
    return conv

def conv_up(input_channel, output_channel):
    r"""Transpose convolution for upsampling, kernel size 3, stride 2, padding 1, output padding 1. Used for UNet type architectures.
    Returns the transpose convolution.

    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    conv = nn.ConvTranspose3d(input_channel, output_channel, kernel_size = (4, 4, 4), stride = (2, 2, 2), padding = (1, 1, 1)) # using kernel_size divided by stride to avoid checkerboard effect
    return conv

def channel_down(input_channel, output_channel):
    r"""Transpose convolution for upsampling, kernel size 3, stride 2, padding 1, output padding 1. Used for UNet type architectures.
    Returns the transpose convolution.

    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    conv = nn.ConvTranspose3d(input_channel, output_channel, kernel_size = (1, 1, 1), stride = (1, 1, 1), padding = (0, 0, 0)) 
    return conv

def up_sample(x, size):
    r"""Interpolation for upsampling, using trilinear interpolation. Used for UNet type architectures.
    Returns the interpolation.

    :param torch.Tensor x: input tensor to be upsampled.
    :param tuple size: target size for upsampling.
    """
    up = nn.functional.interpolate(x, size = size, mode = "trilinear")
    return up

def up_sample_lanczos(x, size):
    r"""Interpolation for upsampling, using trilinear interpolation. Used for UNet type architectures.
    Returns the interpolation.

    :param torch.Tensor x: input tensor to be upsampled.
    :param tuple size: target size for upsampling.
    """
    up = nn.functional.interpolate(x, size = size, mode = "lanczos")
    return up

def up_sample_nearest(x, size):
    r"""Interpolation for upsampling, using nearest neighbor interpolation. It is largely lower in term of computation. Used for UNet type architectures.
    Returns the interpolation.

    :param torch.Tensor x: input tensor to be upsampled.
    :param tuple size: target size for upsampling.
    """
    up = nn.functional.interpolate(x, size = size, mode = "nearest")
    return up

def final_conv(input_channel, output_channel):
    r"""One 3D convolutions, kernel size 3, padding 1, followed by a final convolution with kernel size 1, padding 0 and ReLU activation.
    Returns the convolutions.

    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    final = nn.Sequential(
        nn.Conv3d(input_channel, output_channel, kernel_size = (3, 3, 3), padding = (1, 1, 1)),  
        nn.Conv3d(output_channel, output_channel, kernel_size = (1, 1, 1)), nn.ReLU()
    )
    return final

def final_conv_DRU(input_channel, output_channel):
    r"""One 3D convolutions, kernel size 3, padding 1, followed by a final convolution with kernel size 1, padding 0.
    Returns the convolutions.

    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    final = nn.Sequential(
        nn.Conv3d(input_channel, output_channel, kernel_size = (3, 3, 3), padding = (1, 1, 1)),  
        nn.Conv3d(output_channel, output_channel, kernel_size = (1, 1, 1))
    )
    return final

class Residual_block(nn.Module):
    r"""Residual block with two 3D convolutions, kernel size 3, padding 1, and ReLU activation. Used for ResNet type architectures.

    :param int input_channel: number of input channels.
    """
    def __init__(self, input_channel):
        super(Residual_block, self).__init__()
        self.block = double_conv(input_channel, input_channel)
        self.relu = nn.ReLU()

    def forward(self, x):
        r"""Forward method for the residual block, adding the input to the output of the convolutional block and applying ReLU activation.
        Returns the output tensor after the residual block.

        :param torch.Tensor x: input tensor to be processed by the residual block.
        """
        output = self.relu(self.block(x) + x)
        return output
    

class Big_Residual_block(nn.Module):
    r"""Residual block with two 3D convolutions, kernel size 3, padding 1, and ReLU activation. Used for ResNet type architectures.

    :param int input_channel: number of input channels.
    """
    def __init__(self, input_channel):
        super(Big_Residual_block, self).__init__()
        self.block = big_double_conv(input_channel, input_channel)
        self.relu = nn.ReLU()

    def forward(self, x):
        r"""Forward method for the residual block, adding the input to the output of the convolutional block and applying ReLU activation.
        Returns the output tensor after the residual block.

        :param torch.Tensor x: input tensor to be processed by the residual block.
        """
        output = self.relu(self.block(x) + x)
        return output
    

class Residual_block_133(nn.Module):
    r"""Residual block with two 3D convolutions, kernel size 1x33, padding 0x1x1, and ReLU activation. Used for ResNet type architectures.

    :param int input_channel: number of input channels.
    """
    def __init__(self, input_channel):
        super(Residual_block_133, self).__init__()
        self.block = double_conv_133(input_channel, input_channel)
        self.relu = nn.ReLU()

    def forward(self, x):
        r"""Forward method for the residual block, adding the input to the output of the convolutional block and applying ReLU activation.
        Returns the output tensor after the residual block.

        :param torch.Tensor x: input tensor to be processed by the residual block.
        """
        output = self.relu(self.block(x) + x)
        return output
    

class Big_Residual_block_133(nn.Module):
    r"""Residual block with two 3D convolutions, kernel size 1x33, padding 0x1x1, and ReLU activation. Used for ResNet type architectures.

    :param int input_channel: number of input channels.
    """
    def __init__(self, input_channel):
        super(Big_Residual_block_133, self).__init__()
        self.block = big_double_conv_133(input_channel, input_channel)
        self.relu = nn.ReLU()

    def forward(self, x):
        r"""Forward method for the residual block, adding the input to the output of the convolutional block and applying ReLU activation.
        Returns the output tensor after the residual block.

        :param torch.Tensor x: input tensor to be processed by the residual block.
        """
        output = self.relu(self.block(x) + x)
        return output
    

class Residual_block_133_metasin(nn.Module):
    r"""Residual block with two 3D convolutions, kernel size 1x33, padding 0x1x1, and ReLU activation. Used for ResNet type architectures.

    :param int input_channel: number of input channels.
    """
    def __init__(self, input_channel):
        super(Residual_block_133_metasin, self).__init__()
        self.block = double_conv_133(input_channel, input_channel)
        self.metasin = MetaSin(5) 

    def forward(self, x):
        r"""Forward method for the residual block, adding the input to the output of the convolutional block and applying ReLU activation.
        Returns the output tensor after the residual block.

        :param torch.Tensor x: input tensor to be processed by the residual block.
        """
        output = self.metasin(self.block(x) + x)
        return output
    
class CNN(nn.Module):
    r"""Simple CNN architecture with 6 convolutional layers, kernel size 3, padding 1, and PReLU activation.

    :param int num_channels: number of channels for the convolutional layers in the CNN.
    """
    def __init__(self, num_channels):
        super(CNN, self).__init__()
        self.CNN = nn.Sequential(
            nn.Conv3d(1, num_channels, kernel_size = (3, 3, 3), stride = 1, padding = (1, 1, 1)), nn.PReLU(),
            nn.Conv3d(num_channels, num_channels, kernel_size=(3, 3, 3), stride=1, padding=(1, 1, 1)), nn.PReLU(),
            nn.Conv3d(num_channels, num_channels, kernel_size=(3, 3, 3), stride=1, padding=(1, 1, 1)), nn.PReLU(),
            nn.Conv3d(num_channels, num_channels, kernel_size=(3, 3, 3), stride=1, padding=(1, 1, 1)), nn.PReLU(),
            nn.Conv3d(num_channels, num_channels, kernel_size=(3, 3, 3), stride=1, padding=(1, 1, 1)), nn.PReLU(),
            nn.Conv3d(num_channels, 1, kernel_size=(3, 3, 3), stride=1, padding=(1, 1, 1)), nn.PReLU()
        )
    def forward(self, x):
        r"""Forward method for the CNN, applying the sequential convolutional layers to the input tensor.
        Returns the output tensor after the convolutions.

        :param torch.Tensor x: input tensor to be processed by the CNN.
        """
        output = self.CNN(x.unsqueeze(0).unsqueeze(0))
        return output.squeeze(0).squeeze(0)

class UNet(nn.Module):
    r"""UNet architecture with 4 levels of encoding and decoding, using double convolutional blocks with BatchNorm and LeakyReLU activation, 
    and skip connections between the encoding and decoding paths. 
    Hence going from 16 channels in the first level to 128 channels in the bottleneck, and back to 16 channels in the final output.
    """
    def __init__(self):
        super(UNet, self).__init__()

        self.conv_1 = double_conv_U(1, 16)
        self.down_1 = conv_down(16)

        self.conv_2 = double_conv_U(16, 32)
        self.down_2 = conv_down(32)

        self.conv_3 = double_conv_U(32, 64)
        self.down_3 = conv_down(64)

        self.conv_4 = double_conv_U(64, 128)
        self.up_1 = conv_up(128, 64)
        
        self.conv_5 = double_conv_U(64, 64)
        self.up_2 = conv_up(64, 32)

        self.conv_6 = double_conv_U(32, 32)
        self.up_3 = conv_up(32, 16)
        
        self.conv_7 = double_conv_U(16, 16)
        self.final = final_conv(16, 1)

    def forward(self, x):
        r"""Forward method for the UNet, applying the encoding and decoding paths with skip connections to the input tensor.
        Returns the output tensor after the UNet.

        :param torch.Tensor x: Input tensor to be processed by the UNet.
        """
        step_1 = self.conv_1(x.unsqueeze(0).unsqueeze(0))
        step_2 = self.down_1(step_1)

        step_3 = self.conv_2(step_2)
        step_4 = self.down_2(step_3)

        step_5 = self.conv_3(step_4)
        step_6 = self.down_3(step_5)

        step_7 = self.conv_4(step_6)
        step_8 = self.up_1(step_7)
        step_9 = up_sample(step_8, step_5.shape[2:]) + step_5

        step_10 = self.conv_5(step_9)
        step_11 = self.up_2(step_10)
        step_12 = up_sample(step_11, step_3.shape[2:]) + step_3

        step_13 = self.conv_6(step_12)
        step_14 = self.up_3(step_13)
        step_15 = up_sample(step_14, step_1.shape[2:]) + step_1

        step_16 = self.conv_7(step_15)

        output = self.final(step_16)

        return output.squeeze(0).squeeze(0)

class Flat_UNet(nn.Module):
    r"""Flat UNet architecture with 4 levels of encoding and decoding, using double convolutional blocks with ReLU activation,
    and skip connections between the encoding and decoding paths. The flat comes from the fact the number of channels is kept constant 
    and in this case at 32 for all the convolutional layers.
    """
    def __init__(self):
        super(Flat_UNet, self).__init__()

        self.conv_1 = double_conv_U(1, 32)
        self.down_1 = conv_down(32)

        self.conv_2 = double_conv(32, 32)
        self.down_2 = conv_down(32)

        self.conv_3 = double_conv(32, 32)
        self.down_3 = conv_down(32)

        self.conv_4 = double_conv(32, 32)
        self.up_1 = conv_up(32, 32)
        self.up_sample_1 = up_sample((32, 32, 32))
        
        self.conv_5 = double_conv(32, 32)
        self.up_2 = conv_up(32, 32)
        self.up_sample_2 = up_sample((64, 64, 64))

        self.conv_6 = double_conv(32, 32)
        self.up_3 = conv_up(32, 32)
        self.up_sample_3 = up_sample((128, 128, 128))
        
        self.conv_7 = double_conv(32, 1)
        self.final = final_conv()

    def forward(self, x):
        r"""Forward method for the Flat UNet, applying the encoding and decoding paths with skip connections to the input tensor.
        Returns the output tensor after the flat UNet.

        :param torch.Tensor x: Input tensor to be processed by the Flat_UNet.
        """
        step_1 = self.conv_1(x.unsqueeze(0).unsqueeze(0))
        step_2 = self.down_1(step_1)

        step_3 = self.conv_2(step_2)
        step_4 = self.down_2(step_3)

        step_5 = self.conv_3(step_4)
        step_6 = self.down_3(step_5)

        step_7 = self.conv_4(step_6)
        step_8 = self.up_1(step_7)
        step_9 = self.up_sample_1(step_8) + step_5

        step_10 = self.conv_5(step_9)
        step_11 = self.up_2(step_10)
        step_12 = self.up_sample_2(step_11) + step_3

        step_13 = self.conv_6(step_12)
        step_14 = self.up_3(step_13)
        step_15 = self.up_sample_3(step_14) + step_1

        step_16 = self.conv_7(step_15)

        output = self.final(step_16)

        return output.squeeze(0).squeeze(0)

class ResNet(nn.Module):
    r"""Residual network architecture with 9 residual blocks, each containing two 3D convolutions with kernel size 3, padding 1, and ReLU activation.
    The number of channels is kept constant at 32 for all the convolutional layers.
    """
    def __init__(self, input_canals = 1, batch_size = 1):
        super(ResNet, self).__init__()
        self.input_canals = input_canals
        self.batch_size = batch_size
        self.relu = nn.ReLU()

        self.conv_1 = nn.Conv3d(self.input_canals, 32, kernel_size = (3, 3, 3), padding = (1, 1, 1))
        self.res_1 = Residual_block(32)
        self.res_2 = Residual_block(32)
        self.res_3 = Residual_block(32)
        self.res_4 = Residual_block(32)
        self.res_5 = Residual_block(32)
        self.res_6 = Residual_block(32)
        self.res_7 = Residual_block(32)
        self.res_8 = Residual_block(32)
        self.res_9 = Residual_block(32)
        self.conv_10 = nn.Conv3d(32, 1, kernel_size = (3, 3, 3), padding = (1, 1, 1))

    def forward(self, x):
        r"""Forward method for the ResNet, applying the initial convolutional layer followed by the 9 residual blocks and a final convolutional layer.
        Returns the output tensor after the ResNet.

        :param torch.Tensor x: Input tensor to be processed by the ResNet.
        """
        x = self.conv_1(x)
        
        x = self.res_1(x)
        x = self.res_2(x)
        x = self.res_3(x)
        x = self.res_4(x)
        x = self.res_5(x)
        x = self.res_6(x)
        x = self.res_7(x)
        x = self.res_8(x)
        x = self.res_9(x)
        output = self.conv_10(x)


        return output

class ResNet_scaled(nn.Module):
    r"""Residual network architecture with 9 residual blocks, each containing two 3D convolutions with kernel size 3, padding 1, and ReLU activation.
    The number of channels is kept constant at 32 for all the convolutional layers. This ResNet has ~2M parameters, 
    this is for scaling with the RuNet that I use whoch have 2.8M parameters
    """
    def __init__(self, input_canals = 1, batch_size = 1):
        super(ResNet_scaled, self).__init__()
        self.input_canals = input_canals
        self.batch_size = batch_size
        self.relu = nn.ReLU()

        self.conv_1 = nn.Conv3d(self.input_canals, 64, kernel_size = (3, 3, 3), padding = (1, 1, 1))
        self.res_1 = Residual_block(64)
        self.res_2 = Residual_block(64)
        self.res_3 = Residual_block(64)
        self.res_4 = Residual_block(64)
        self.res_5 = Residual_block(64)
        self.res_6 = Residual_block(64)
        self.res_7 = Residual_block(64)
        self.res_8 = Residual_block(64)
        self.res_9 = Residual_block(64)
        self.conv_10 = nn.Conv3d(64, 1, kernel_size = (3, 3, 3), padding = (1, 1, 1))

    def forward(self, x):
        r"""Forward method for the ResNet, applying the initial convolutional layer followed by the 9 residual blocks and a final convolutional layer.
        Returns the output tensor after the ResNet.

        :param torch.Tensor x: Input tensor to be processed by the ResNet.
        """
        x = self.conv_1(x)
        
        x = self.res_1(x)
        x = self.res_2(x)
        x = self.res_3(x)
        x = self.res_4(x)
        x = self.res_5(x)
        x = self.res_6(x)
        x = self.res_7(x)
        x = self.res_8(x)
        x = self.res_9(x)
        output = self.conv_10(x)


        return output
    
class Big_ResNet(nn.Module):
    r"""Residual network architecture with 9 residual blocks, each containing two 3D convolutions with kernel size 3, padding 1, and ReLU activation.
    The number of channels is kept constant at 32 for all the convolutional layers.
    """
    def __init__(self, input_canals = 1, batch_size = 1):
        super(Big_ResNet, self).__init__()
        self.input_canals = input_canals
        self.batch_size = batch_size
        self.relu = nn.ReLU()

        self.conv_1 = nn.Conv3d(self.input_canals, 32, kernel_size = (3, 3, 3), padding = (1, 1, 1))
        self.res_1 = Big_Residual_block(32)
        self.res_2 = Big_Residual_block(32)
        self.res_3 = Big_Residual_block(32)
        self.res_4 = Big_Residual_block(32)
        self.res_5 = Big_Residual_block(32)
        self.res_6 = Big_Residual_block(32)
        self.res_7 = Big_Residual_block(32)
        self.res_8 = Big_Residual_block(32)
        self.res_9 = Big_Residual_block(32)
        self.conv_10 = nn.Conv3d(32, 1, kernel_size = (3, 3, 3), padding = (1, 1, 1))

    def forward(self, x):
        r"""Forward method for the ResNet, applying the initial convolutional layer followed by the 9 residual blocks and a final convolutional layer.
        Returns the output tensor after the ResNet.

        :param torch.Tensor x: Input tensor to be processed by the ResNet.
        """

        x = self.conv_1(x)
        
        x = self.res_1(x)
        x = self.res_2(x)
        x = self.res_3(x)
        x = self.res_4(x)
        x = self.res_5(x)
        x = self.res_6(x)
        x = self.res_7(x)
        x = self.res_8(x)
        x = self.res_9(x)
        output = self.conv_10(x)

        return output
    

class ResNet_133(nn.Module):
    r"""Residual network architecture with 9 residual blocks, each containing two 3D convolutions with kernel size 1x3x3, padding 0x1x1, and ReLU activation.
    The number of channels is kept constant at 32 for all the convolutional layers.
    """
    def __init__(self, input_canals = 1, batch_size = 1):
        super(ResNet_133, self).__init__()
        self.input_canals = input_canals
        self.batch_size = batch_size
        self.relu = nn.ReLU()

        self.conv_1 = nn.Conv3d(self.input_canals, 32, kernel_size = (3, 3, 3), padding = (1, 1, 1))
        self.res_1 = Residual_block_133(32)
        self.res_2 = Residual_block_133(32)
        self.res_3 = Residual_block_133(32)
        self.res_4 = Residual_block_133(32)
        self.res_5 = Residual_block_133(32)
        self.res_6 = Residual_block_133(32)
        self.res_7 = Residual_block_133(32)
        self.res_8 = Residual_block_133(32)
        self.res_9 = Residual_block_133(32)
        self.conv_10 = nn.Conv3d(32, 1, kernel_size = (3, 3, 3), padding = (1, 1, 1))

    def forward(self, x):
        r"""Forward method for the ResNet, applying the initial convolutional layer followed by the 9 residual blocks and a final convolutional layer.
        Returns the output tensor after the ResNet.

        :param torch.Tensor x: Input tensor to be processed by the ResNet.
        """

        x = self.conv_1(x)
        
        x = self.res_1(x)
        x = self.res_2(x)
        x = self.res_3(x)
        x = self.res_4(x)
        x = self.res_5(x)
        x = self.res_6(x)
        x = self.res_7(x)
        x = self.res_8(x)
        x = self.res_9(x)
        output = self.conv_10(x)

        return output
    
class ResNet_133_scaled(nn.Module):
    r"""Residual network architecture with 9 residual blocks, each containing two 3D convolutions with kernel size 1x3x3, padding 0x1x1, and ReLU activation.
    The number of channels is kept constant at 128 for all the convolutional layers. The number of parameters is ~ 2.6 Millions, this is the scale of parameters
    from the RuNet that I use.
    """
    def __init__(self, input_canals = 1, batch_size = 1):
        super(ResNet_133_scaled, self).__init__()
        self.input_canals = input_canals
        self.batch_size = batch_size
        self.relu = nn.ReLU()

        self.conv_1 = nn.Conv3d(self.input_canals, 128, kernel_size = (3, 3, 3), padding = (1, 1, 1))
        self.res_1 = Residual_block_133(128)
        self.res_2 = Residual_block_133(128)
        self.res_3 = Residual_block_133(128)
        self.res_4 = Residual_block_133(128)
        self.res_5 = Residual_block_133(128)
        self.res_6 = Residual_block_133(128)
        self.res_7 = Residual_block_133(128)
        self.res_8 = Residual_block_133(128)
        self.res_9 = Residual_block_133(128)
        self.conv_10 = nn.Conv3d(128, 1, kernel_size = (3, 3, 3), padding = (1, 1, 1))

    def forward(self, x):
        r"""Forward method for the ResNet, applying the initial convolutional layer followed by the 9 residual blocks and a final convolutional layer.
        Returns the output tensor after the ResNet.

        :param torch.Tensor x: Input tensor to be processed by the ResNet.
        """

        x = self.conv_1(x)
        
        x = self.res_1(x)
        x = self.res_2(x)
        x = self.res_3(x)
        x = self.res_4(x)
        x = self.res_5(x)
        x = self.res_6(x)
        x = self.res_7(x)
        x = self.res_8(x)
        x = self.res_9(x)
        output = self.conv_10(x)

        return output

class Big_ResNet_133(nn.Module):
    r"""Residual network architecture with 9 residual blocks, each containing two 3D convolutions with kernel size 1x3x3, padding 0x1x1, and ReLU activation.
    The number of channels is kept constant at 32 for all the convolutional layers.
    """
    def __init__(self):
        super(Big_ResNet_133, self).__init__()

        self.relu = nn.ReLU()

        self.conv_1 = nn.Conv3d(self.input_canals, 32, kernel_size = (3, 3, 3), padding = (1, 1, 1))
        self.res_1 = Big_Residual_block_133(32)
        self.res_2 = Big_Residual_block_133(32)
        self.res_3 = Big_Residual_block_133(32)
        self.res_4 = Big_Residual_block_133(32)
        self.res_5 = Big_Residual_block_133(32)
        self.res_6 = Big_Residual_block_133(32)
        self.res_7 = Big_Residual_block_133(32)
        self.res_8 = Big_Residual_block_133(32)
        self.res_9 = Big_Residual_block_133(32)
        self.conv_10 = nn.Conv3d(32, 1, kernel_size = (3, 3, 3), padding = (1, 1, 1))

    def forward(self, x):
        r"""Forward method for the ResNet, applying the initial convolutional layer followed by the 9 residual blocks and a final convolutional layer.
        Returns the output tensor after the ResNet.

        :param torch.Tensor x: Input tensor to be processed by the ResNet.
        """

        x = self.conv_1(x)
        
        x = self.res_1(x)
        x = self.res_2(x)
        x = self.res_3(x)
        x = self.res_4(x)
        x = self.res_5(x)
        x = self.res_6(x)
        x = self.res_7(x)
        x = self.res_8(x)
        x = self.res_9(x)
        output = self.conv_10(x)

        return output
    

class Encode_block_RU(nn.Module):
    r"""Encoding block for the RUNet architecture, consisting of a simple convolutional block followed by two residual blocks 
    and another convolutional block, with a downsampling convolution at the end.

    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    def __init__(self, input_channel, output_channel):
        super(Encode_block_RU, self).__init__()
        self.conv_1 = simple_conv_RU_solobatch(input_channel, output_channel)
        self.res_1 = Residual_block(output_channel)
        self.res_2 = Residual_block(output_channel)
        self.conv_2 = simple_conv_RU_solobatch(output_channel, output_channel)
        self.down = conv_down(output_channel)

    def forward(self, x):
        r"""Forward method for the encoding block, applying the convolutional and residual blocks to the input tensor,
        and returning the output along with the skip connection.
        Returns the output tensor after the encoding block and the skip connection associated to the encoding block.

        :param torch.Tensor x: Input tensor to be processed by the Encode_block_RU.
        """
        x = self.conv_1(x)
        x = self.res_1(x)
        x = self.res_2(x)
        x = self.conv_2(x)
        skip = x
        x = self.down(x)

        return x, skip

class Decode_block_RU(nn.Module):
    r"""Decoding block for the RUNet architecture, consisting of an upsampling convolution followed by a convolutional block, 
    two residual blocks, and another convolutional block.

    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    def __init__(self, input_channel, output_channel):
        super(Decode_block_RU, self).__init__()
        self.up = conv_up(input_channel, output_channel)
        self.conv_0 = simple_conv_RU_solobatch(input_channel, output_channel)
        self.conv_1 = simple_conv_RU_solobatch(output_channel, output_channel)
        self.res_1 = Residual_block(output_channel)
        self.res_2 = Residual_block(output_channel)
        self.conv_2 = simple_conv_RU_solobatch(output_channel, output_channel)

    def forward(self, x, skip):
        r"""Forward method for the decoding block, applying the upsampling convolution and convolutional blocks to the input tensor,
        and adding the skip connection from the encoding path.
        Returns the output tensor after the decoding block.

        :param torch.Tensor x: Input tensor to be processed by the Decode_block_RU.
        :param torch.Tensor skip: Skip connection tensor from the encoding path to be added to the output of the upsampling convolution.
        """
        x = self.conv_0(x)

        x = up_sample_nearest(x, skip.shape[2:]) + skip

        x = self.conv_1(x)
        x = self.res_1(x)
        x = self.res_2(x)
        x = self.conv_2(x)

        return x

class Bottleneck_RU(nn.Module):
    r"""Bottleneck block for the RUNet architecture, consisting of a simple convolutional block followed by two residual blocks 
    and another convolutional block.

    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    def __init__(self, input_channel, output_channel):
        super(Bottleneck_RU, self).__init__()
        self.conv_1 = simple_conv_RU_solobatch(input_channel, output_channel)
        self.res_1 = Residual_block(output_channel)
        self.res_2 = Residual_block(output_channel)
        self.conv_2 = simple_conv_RU_solobatch(output_channel, output_channel)

    def forward(self, x):
        r"""Forward method for the bottleneck block, applying the convolutional and residual blocks to the input tensor.
        Returns the output tensor after the bottleneck.

        :param torch.Tensor x: Input tensor to be processed by the Bottleneck_RU.
        """
        x = self.conv_1(x)
        x = self.res_1(x)
        x = self.res_2(x)
        x = self.conv_2(x)

        return x

class RUNet(nn.Module):
    r"""RUNet architecture with 4 levels of encoding and decoding. The number of channels goes from 16 in the first level to 128 in the bottleneck.
    """
    def __init__(self):
        super(RUNet, self).__init__()

        self.enc1 = Encode_block_RU(1, 16)
        self.enc2 = Encode_block_RU(16, 32)
        self.enc3 = Encode_block_RU(32, 64)

        self.bottleneck = Bottleneck_RU(64, 128)

        self.dec3 = Decode_block_RU(128, 64)
        self.dec2 = Decode_block_RU(64, 32)
        self.dec1 = Decode_block_RU(32, 16)

        self.final = final_conv(16, 1)
        

    def forward(self, x):
        r"""Forward method for the RUNet, applying the encoding and decoding paths with skip connections to the input tensor.
        Returns the output tensor after the RUNet.

        :param torch.Tensor x: Input tensor to be processed by the RUNet.
        """

        x, skip1 = self.enc1(x)

        x, skip2 = self.enc2(x)
        x, skip3 = self.enc3(x)

        x = self.bottleneck(x)

        x = self.dec3(x, skip3)
        x = self.dec2(x, skip2)
        x = self.dec1(x, skip1)

        output = self.final(x)

        return output
    
class Encode_block_RU2(nn.Module):
    r"""Encoding block for the RUNet architecture, consisting of a simple convolutional block followed by three residual blocks 
    and another convolutional block, with a downsampling convolution at the end.
    
    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    def __init__(self, input_channel, output_channel):
        super(Encode_block_RU2, self).__init__()
        self.conv_1 = simple_conv_RU(input_channel, output_channel)
        self.res_1 = Residual_block(output_channel)
        self.res_2 = Residual_block(output_channel)
        self.res_3 = Residual_block(output_channel)
        self.conv_2 = simple_conv_RU(output_channel, output_channel)
        self.down = conv_down(output_channel)

    def forward(self, x):
        r"""Forward method for the encoding block, applying the convolutional and residual blocks to the input tensor,
        and returning the output along with the skip connection.
        Returns the output tensor after the encoding block and the skip connection associated with the encoding block.

        :param torch.Tensor x: Input tensor to be processed by the Encode_block_RU2.
        """
        x = self.conv_1(x)
        x = self.res_1(x)
        x = self.res_2(x)
        x = self.res_3(x)
        x = self.conv_2(x)
        skip = x
        x = self.down(x)

        return x, skip
    
class Decode_block_RU2(nn.Module):
    r"""Decoding block for the RUNet architecture, consisting of an upsampling convolution followed by a convolutional block, 
    three residual blocks, and another convolutional block.

    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    def __init__(self, input_channel, output_channel):
        super(Decode_block_RU2, self).__init__()
        self.up = conv_up(input_channel, output_channel)
        self.conv_1 = simple_conv_RU(output_channel, output_channel)
        self.res_1 = Residual_block(output_channel)
        self.res_2 = Residual_block(output_channel)
        self.res_3 = Residual_block(output_channel)
        self.conv_2 = simple_conv_RU(output_channel, output_channel)

    def forward(self, x, skip):
        r"""Forward method for the decoding block, applying the upsampling convolution and convolutional blocks to the input tensor,
        and adding the skip connection from the encoding path.        
        Returns the output tensor after the decoding block.

        :param torch.Tensor x: Input tensor to be processed by the Decode_block_RU2.
        :param torch.Tensor skip: Skip connection tensor from the encoding path to be added to the output of the upsampling convolution.
        """
        x = self.up(x)
        x = up_sample(x, skip.shape[2:]) + skip
        x = self.conv_1(x)
        x = self.res_1(x)
        x = self.res_2(x)
        x = self.res_3(x)
        x = self.conv_2(x)

        return x
    
class Bottleneck_RU2(nn.Module):
    r"""Bottleneck block for the RUNet architecture, consisting of a simple convolutional block followed by three residual blocks 
    and another convolutional block.

    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    def __init__(self, input_channel, output_channel):
        super(Bottleneck_RU2, self).__init__()
        self.conv_1 = simple_conv_RU(input_channel, output_channel)
        self.res_1 = Residual_block(output_channel)
        self.res_2 = Residual_block(output_channel)
        self.res_3 = Residual_block(output_channel)
        self.conv_2 = simple_conv_RU(output_channel, output_channel)

    def forward(self, x):
        r"""Forward method for the bottleneck block, applying the convolutional and residual blocks to the input tensor.
        Returns the output tensor after the bottleneck.

        :param torch.Tensor x: Input tensor to be processed by the Bottleneck_RU2.
        """
        x = self.conv_1(x)
        x = self.res_1(x)
        x = self.res_2(x)
        x = self.res_3(x)
        x = self.conv_2(x)

        return x

class RUNet2(nn.Module):
    r"""RUNet architecture with 4 levels of encoding and decoding. The number of channels goes from 16 in the first level to 128 in the bottleneck.
    """
    def __init__(self):
        super(RUNet2, self).__init__()

        self.enc1 = Encode_block_RU2(1, 16)
        self.enc2 = Encode_block_RU2(16, 32)
        self.enc3 = Encode_block_RU2(32, 64)

        self.bottleneck = Bottleneck_RU2(64, 128)

        self.dec3 = Decode_block_RU2(128, 64)
        self.dec2 = Decode_block_RU2(64, 32)
        self.dec1 = Decode_block_RU2(32, 16)

        self.final = final_conv(16, 1)
        

    def forward(self, x):
        r"""Forward method for the RUNet, applying the encoding and decoding paths with skip connections to the input tensor.
        Returns the output tensor after the RUNet.

        :param torch.Tensor x: Input tensor to be processed by the RUNet.
        """
        x, skip1 = self.enc1(x.unsqueeze(0).unsqueeze(0))
        x, skip2 = self.enc2(x)
        x, skip3 = self.enc3(x)

        x = self.bottleneck(x)

        x = self.dec3(x, skip3)
        x = self.dec2(x, skip2)
        x = self.dec1(x, skip1)

        output = self.final(x)

        return output.squeeze(0).squeeze(0)
    
class DRUNet(nn.Module):
    r"""DRUNet architecture with 4 levels of encoding and decoding. The number of channels goes from 16 in the first level to 128 in the bottleneck.
    """
    def __init__(self):
        super(DRUNet, self).__init__()

        self.enc1 = Encode_block_RU(2, 16)
        self.enc2 = Encode_block_RU(16, 32)
        self.enc3 = Encode_block_RU(32, 64)

        self.bottleneck = Bottleneck_RU(64, 128)

        self.dec3 = Decode_block_RU(128, 64)
        self.dec2 = Decode_block_RU(64, 32)
        self.dec1 = Decode_block_RU(32, 16)

        self.final = final_conv_DRU(16, 1)
        

    def forward(self, x):
        r"""Forward method for the DRUNet, applying the encoding and decoding paths with skip connections to the input tensor.
        Returns the output tensor after the DRUNet.

        :param torch.Tensor x: Input tensor to be processed by the DRUNet.
        """
        x, skip1 = self.enc1(x)
        x, skip2 = self.enc2(x)
        x, skip3 = self.enc3(x)

        x = self.bottleneck(x)

        x = self.dec3(x, skip3)
        x = self.dec2(x, skip2)
        x = self.dec1(x, skip1)

        output = self.final(x)

        return output.squeeze(0).squeeze(0)


class Decode_block_RU_deep(nn.Module):
    r"""Decoding block for the RUNet architecture, using deep supervision, consisting of an upsampling convolution followed by a convolutional block, 
    two residual blocks, and another convolutional block.

    :param int input_channel: number of input channels.
    :param int output_channel: number of output channels.
    """
    def __init__(self, input_channel, output_channel):
        super(Decode_block_RU_deep, self).__init__()
        self.up = conv_up(input_channel, output_channel)
        self.interm = final_conv_DRU(output_channel, 1)
        self.conv_1 = simple_conv_RU(output_channel, output_channel)
        self.res_1 = Residual_block(output_channel)
        self.res_2 = Residual_block(output_channel)
        self.conv_2 = simple_conv_RU(output_channel, output_channel)

    def forward(self, x, skip):
        r"""Forward method for the decoding block, applying the upsampling convolution and convolutional blocks to the input tensor,
        and adding the skip connection from the encoding path.
        Returns the output tensor after the decoding block, and the intermediate output for deep supervision.

        :param torch.Tensor x: Input tensor to be processed by the Decode_block_RU.
        :param torch.Tensor skip: Skip connection tensor from the encoding path to be added to the output of the upsampling convolution.
        """
        x = self.up(x)
        x = up_sample(x, skip.shape[2:]) + skip
        sino_int = self.interm(up_sample(x, [128, 128, 128]))
        x = self.conv_1(x)
        x = self.res_1(x)
        x = self.res_2(x)
        x = self.conv_2(x)

        return x, sino_int

class RUNet_deep(nn.Module):
    r"""RUNet architecture with 4 levels of encoding and decoding, and deep supervision.
    """
    def __init__(self):
        super(RUNet_deep, self).__init__()

        self.enc1 = Encode_block_RU(1, 16)
        self.enc2 = Encode_block_RU(16, 32)
        self.enc3 = Encode_block_RU(32, 64)

        self.bottleneck = Bottleneck_RU(64, 128)

        self.dec3 = Decode_block_RU_deep(128, 64)
        self.dec2 = Decode_block_RU_deep(64, 32)
        self.dec1 = Decode_block_RU_deep(32, 16)

        self.final = final_conv_DRU(16, 1)
        

    def forward(self, x):
        r"""Forward method for the RUNet_deep, applying the encoding and decoding paths with skip connections to the input tensor.
        Returns the output tensor after the RUNet_deep.

        :param torch.Tensor x: Input tensor to be processed by the RUNet_deep.
        """
        x, skip1 = self.enc1(x.unsqueeze(0).unsqueeze(0))
        x, skip2 = self.enc2(x)
        x, skip3 = self.enc3(x)

        x = self.bottleneck(x)

        x, sino_int_3 = self.dec3(x, skip3)
        x, sino_int_2 = self.dec2(x, skip2)
        x, _ = self.dec1(x, skip1)

        output = self.final(x)

        return output.squeeze(0).squeeze(0), sino_int_2.squeeze(0).squeeze(0), sino_int_3.squeeze(0).squeeze(0)
    

class DRUNet_deep(nn.Module):
    r"""RUNet architecture with 4 levels of encoding and decoding, and deep supervision.
    """
    def __init__(self):
        super(DRUNet_deep, self).__init__()

        self.enc1 = Encode_block_RU(2, 16)
        self.enc2 = Encode_block_RU(16, 32)
        self.enc3 = Encode_block_RU(32, 64)

        self.bottleneck = Bottleneck_RU(64, 128)

        self.dec3 = Decode_block_RU_deep(128, 64)
        self.dec2 = Decode_block_RU_deep(64, 32)
        self.dec1 = Decode_block_RU_deep(32, 16)

        self.final = final_conv_DRU(16, 1)
        

    def forward(self, x):
        r"""Forward method for the RUNet_deep, applying the encoding and decoding paths with skip connections to the input tensor.
        Returns the output tensor after the RUNet_deep.

        :param torch.Tensor x: Input tensor to be processed by the RUNet_deep.
        """
        x, skip1 = self.enc1(x)
        x, skip2 = self.enc2(x)
        x, skip3 = self.enc3(x)

        x = self.bottleneck(x)

        x, sino_int_3 = self.dec3(x, skip3)
        x, sino_int_2 = self.dec2(x, skip2)
        x, _ = self.dec1(x, skip1)

        output = self.final(x)

        return output.squeeze(0).squeeze(0), sino_int_2.squeeze(0).squeeze(0), sino_int_3.squeeze(0).squeeze(0)