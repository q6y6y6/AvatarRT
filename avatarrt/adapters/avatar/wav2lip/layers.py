"""Convolution layers matching the names stored in the Wav2Lip256 checkpoint."""
from torch import nn
from torch.nn.utils import fuse_conv_bn_eval


class Conv2d(nn.Module):
    def __init__(self, cin, cout, kernel_size, stride, padding, residual=False):
        super().__init__()
        self.conv_block = nn.Sequential(nn.Conv2d(cin, cout, kernel_size, stride, padding), nn.BatchNorm2d(cout))
        self.act = nn.ReLU()
        self.residual = residual

    def forward(self, inputs):
        output = self.conv_block(inputs)
        if self.residual:
            output += inputs
        return self.act(output)


class Conv2dTranspose(nn.Module):
    def __init__(self, cin, cout, kernel_size, stride, padding, output_padding=0):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.ConvTranspose2d(cin, cout, kernel_size, stride, padding, output_padding),
            nn.BatchNorm2d(cout),
        )
        self.act = nn.ReLU()

    def forward(self, inputs):
        return self.act(self.conv_block(inputs))


def fuse_batch_norm(model):
    """Fold trained batch statistics into Wav2Lip256 convolutions for inference."""
    for layer in model.modules():
        if isinstance(layer, (Conv2d, Conv2dTranspose)):
            conv, norm = layer.conv_block
            layer.conv_block = fuse_conv_bn_eval(conv, norm, transpose=isinstance(layer, Conv2dTranspose))
