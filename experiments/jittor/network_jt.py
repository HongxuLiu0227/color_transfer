import jittor as jt
import jittor.nn as nn
import os

class ConvBlock(nn.Module):
    def __init__(self, input_channel, output_channel, activation='relu'):
        super(ConvBlock, self).__init__()
        self.model = nn.Sequential(
            nn.Conv(input_channel, output_channel, 3, stride=1, padding=1),
            nn.BatchNorm(output_channel)
        )
        self.activ = self.get_activation(activation)
    
    def get_activation(self, activation):
        if activation == 'relu':
            return nn.ReLU()
        elif activation == 'sigmoid':
            return nn.Sigmoid()
        elif activation == 'tanh':
            return nn.Tanh()
        return None
    
    def execute(self, x):
        x = self.model(x)
        if self.activ:
            x = self.activ(x)
        return x

class ResBlock(nn.Module):
    def __init__(self, input_channel, output_channel):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv(input_channel, output_channel, 3, stride=1, padding=1)
        self.norm1 = nn.BatchNorm(output_channel)
        self.activ = nn.ReLU()

        self.conv2 = nn.Conv(output_channel, output_channel, 3, stride=1, padding=1)
        self.norm2 = nn.BatchNorm(output_channel)
        self.activ2 = nn.ReLU()
    
    def execute(self, x):
        h = self.conv1(x)
        h = self.norm1(h)
        h = self.activ(h)

        h = self.conv2(h)
        h = self.norm2(h)
        h = self.activ2(h)
        return x + h

class DownSampleConv(nn.Module):
    def __init__(self, input_channel, output_channel, activation='relu'):
        super(DownSampleConv, self).__init__()
        self.model = nn.Sequential(
            nn.Conv(input_channel, output_channel, 3, stride=2, padding=1),
            nn.BatchNorm(output_channel)
        )
        self.activ = nn.ReLU() if activation == 'relu' else nn.Sigmoid()
    
    def execute(self, x):
        x = self.model(x)
        x = self.activ(x)
        return x

class UpSamplingConv(nn.Module):
    def __init__(self, input_channel, output_channel):
        super(UpSamplingConv, self).__init__()
        self.model = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear'),
            nn.Conv(input_channel, output_channel, 3, stride=1, padding=1),
            nn.BatchNorm(output_channel),
            nn.ReLU()
        )
    
    def execute(self, x, skip):
        x = jt.contrib.concat([x, skip], dim=1)
        return self.model(x)

class LinearBlock(nn.Module):
    def __init__(self, input_dim, output_dim, norm='none', activation='relu'):
        super(LinearBlock, self).__init__()
        self.fc = nn.Linear(input_dim, output_dim, bias=True)
        self.norm = nn.BatchNorm(output_dim) if norm == 'bn' else None
        self.activation = self.get_activation(activation)
    
    def get_activation(self, activation):
        if activation == 'relu':
            return nn.ReLU()
        elif activation == 'sigmoid':
            return nn.Sigmoid()
        elif activation == 'tanh':
            return nn.Tanh()
        return None
    
    def execute(self, x):
        out = self.fc(x)
        if self.norm:
            out = self.norm(out)
        if self.activation:
            out = self.activation(out)
        return out

class AutoEncoder(nn.Module):
    def __init__(self, hyperparameters):
        super(AutoEncoder, self).__init__()
        self.conv1 = ConvBlock(3, 16)

        self.downBlock1 = nn.Sequential(ResBlock(16, 16), DownSampleConv(16, 32))
        self.downBlock2 = nn.Sequential(ResBlock(32, 32), DownSampleConv(32, 64))
        self.downBlock3 = nn.Sequential(ResBlock(64, 64), DownSampleConv(64, 128))
        self.downBlock4 = nn.Sequential(ResBlock(128, 128), DownSampleConv(128, 256))
        self.downBlock5 = nn.Sequential(ResBlock(256, 256), DownSampleConv(256, 512))
        self.downBlock6 = nn.Sequential(ResBlock(512, 512), DownSampleConv(512, 1024))

        self.middle = ResBlock(1024, 1024)

        self.upSampleBlock1 = UpSamplingConv(2048, 512)
        self.upRes1 = ResBlock(512, 512)
        self.upSampleBlock2 = UpSamplingConv(1024, 256)
        self.upRes2 = ResBlock(256, 256)
        self.upSampleBlock3 = UpSamplingConv(512, 128)
        self.upRes3 = ResBlock(128, 128)
        self.upSampleBlock4 = UpSamplingConv(256, 64)
        self.upRes4 = ResBlock(64, 64)
        self.upSampleBlock5 = UpSamplingConv(128, 32)
        self.upRes5 = ResBlock(32, 32)
        self.upSampleBlock6 = UpSamplingConv(64, 16)
        self.upRes6 = ResBlock(16, 16)

        self.convOut = ConvBlock(16, 1, 'sigmoid')

        self.linearModel = nn.Sequential(
            LinearBlock(16384, 512, norm='bn', activation='relu'),
            LinearBlock(512, 512, norm='bn', activation='relu'),
            LinearBlock(512, 512, norm='bn', activation='relu'),
            LinearBlock(512, 512, norm='bn', activation='relu'),
            LinearBlock(512, 512, norm='bn', activation='relu'),
            LinearBlock(512, 30, norm='bn', activation='sigmoid')
        )
    
    def execute(self, x):
        x0 = self.conv1(x)
        x1 = self.downBlock1(x0)
        x2 = self.downBlock2(x1)
        x3 = self.downBlock3(x2)
        x4 = self.downBlock4(x3)
        x5 = self.downBlock5(x4)
        x6 = self.downBlock6(x5)
        xmiddle = self.middle(x6)

        xlinear = xmiddle.reshape(xmiddle.shape[0], -1)
        xcolor = self.linearModel(xlinear).reshape(xlinear.shape[0], 3, -1)
        return x0, xcolor
