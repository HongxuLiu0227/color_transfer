import torch
import torch.nn as nn
# from torchvision import utils as vutils
import os
# from utils import saveImage


class ConvBlock(nn.Module):
    def __init__(self,input_channel,output_channel,activation='relu'):
        super(ConvBlock,self).__init__()
        self.model=[]
        self.model+=[nn.Conv2d(in_channels=input_channel,out_channels=output_channel,kernel_size=3,stride=1,padding=1)]  #
        self.model+=[nn.BatchNorm2d(output_channel)]
        if activation == 'relu':
            self.activ=nn.ReLU(inplace=True)
        elif activation=='sigmoid':
            self.activ=nn.Sigmoid()
        elif activation=='tanh':
            self.activ=nn.Tanh()
        self.model = nn.Sequential(*self.model)
    def forward(self,x):
        x=self.model(x)
        x=self.activ(x)
        return x

class ResBlock(nn.Module):
    def __init__(self,input_channel,output_channel):
        super(ResBlock,self).__init__()
        
        
        self.conv1=nn.Conv2d(in_channels=input_channel,out_channels=output_channel,kernel_size=3,stride=1,padding=1)
        self.norm1=nn.BatchNorm2d(output_channel)
        self.activ=nn.ReLU(inplace=True)

        self.conv2=nn.Conv2d(in_channels=input_channel,out_channels=output_channel,kernel_size=3,stride=1,padding=1)
        self.norm2=nn.BatchNorm2d(output_channel)
        self.activ2=nn.ReLU(inplace=True)
        
    def forward(self,x):
        h=x
       
        #h=h*torch.sigmoid(h)
        h=self.conv1(h)
        h=self.norm1(h)
        h=self.activ(h) #stabel diffusion没有设置激活函数

        h=self.conv2(h)
        h=self.norm2(h)
        h=self.activ2(h) #stabel diffusion没有设置激活函数
        return x+h
    
class UpResBlock(nn.Module):
    def __init__(self,input_channel,output_channel):
        super(UpResBlock,self).__init__()
        
        
        self.conv1=nn.Conv2d(in_channels=input_channel,out_channels=output_channel,kernel_size=3,stride=1,padding=1)
        self.norm1=nn.BatchNorm2d(output_channel)
        #self.norm2=nn.BatchNorm2d(output_channel)
        #self.conv2=nn.Conv2d(in_channels=output_channel,out_channels=output_channel,kernel_size=3,stride=1,padding=1)
        self.activ1=nn.ReLU(inplace=True)

        self.conv2=nn.Conv2d(in_channels=output_channel,out_channels=output_channel,kernel_size=3,stride=1,padding=1)
        self.norm2=nn.BatchNorm2d(output_channel)
        self.activ2=nn.ReLU(inplace=True)
        
    def forward(self,x):
        #print("UpResBlock:"+str(x.size()))
        x1=self.conv1(x)
        x1=self.norm1(x1)
        x1=self.activ1(x1) #stabel diffusion没有设置激活函数

        x2=self.conv2(x1)
        x2=self.norm2(x2)
        x2=self.activ2(x2) #stabel diffusion没有设置激活函数

        return x1+x2
    
class ResBlockSkip(nn.Module):
    def __init__(self,input_channel,output_channel):
        super(ResBlockSkip,self).__init__()
        
        
        self.conv1=nn.Conv2d(in_channels=input_channel,out_channels=output_channel,kernel_size=3,stride=1,padding=1)
        self.norm1=nn.BatchNorm2d(output_channel)
        #self.norm2=nn.BatchNorm2d(output_channel)
        #self.conv2=nn.Conv2d(in_channels=output_channel,out_channels=output_channel,kernel_size=3,stride=1,padding=1)
        self.activ=nn.ReLU(inplace=True)
        
    def forward(self,x,skip):
        x_in=x
        x=torch.cat([x,skip],dim=1)
        #h=h*torch.sigmoid(h)
        x=self.conv1(x)
        x=self.norm1(x)
        x=self.activ(x) #stabel diffusion没有设置激活函数
        return x_in+x

#下采样，分辨率[b,c,h,w]->[b,c*2,h/2,w/2]
class DownSampleConv(nn.Module):
    def __init__(self,input_channel,output_channel,activation='relu'):
        super(DownSampleConv,self).__init__()
        self.model=[]
        self.model+=[nn.Conv2d(in_channels=input_channel,out_channels=output_channel,kernel_size=3,stride=2,padding=1)]  #步长为2，分辨率下降一半
        self.model+=[nn.BatchNorm2d(output_channel)]
        if activation == 'relu':
            self.activ=nn.ReLU(inplace=True)
        else:
            self.activ=nn.Sigmoid()
        self.model = nn.Sequential(*self.model)
    def forward(self,x):
        x=self.model(x)
        x=self.activ(x)
        return x


#先上采样后卷积
class UpSamplingConv(nn.Module):
    def __init__(self,input_channel,output_channel):
        super(UpSamplingConv,self).__init__()
        
        self.conup=nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)  #上采样
        self.model=[]
        self.model+=[nn.Conv2d(in_channels=input_channel,out_channels=output_channel,kernel_size=3,stride=1,padding=1)]  #
        self.model+=[nn.BatchNorm2d(output_channel)]
        self.model+=[nn.ReLU(inplace=True)]
        self.model = nn.Sequential(*self.model)
    def forward(self,x,skip):
        #print("x-size:"+str(x.size()))
        #print("skip-size:"+str(skip.size()))
        
        #print("xup-size:"+str(xup.size()))
        ''' xsize=x.size()
        skipsize=skip.size() '''
          
        x=torch.cat([x,skip],dim=1)
        xup=self.conup(x)
        x=self.model(xup)
        #print(""+str())
        return x

class LinearBlock(nn.Module):
    def __init__(self, input_dim, output_dim, norm='none', activation='relu'):
        super(LinearBlock, self).__init__()
        # initialize fully connected layer
        
        self.fc = nn.Linear(input_dim, output_dim, bias=True)

        # initialize normalization
        norm_dim = output_dim
        if norm == 'bn':
            self.norm = nn.BatchNorm1d(norm_dim)
        elif norm == 'in':
            self.norm = nn.InstanceNorm1d(norm_dim)
        elif norm == 'none' or norm == 'sn':
            self.norm = None
        else:
            assert 0, "Unsupported normalization: {}".format(norm)

        # initialize activation
        if activation == 'relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation == 'lrelu':
            self.activation = nn.LeakyReLU(0.2, inplace=True)
        elif activation == 'prelu':
            self.activation = nn.PReLU()
        elif activation == 'selu':
            self.activation = nn.SELU(inplace=True)
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif activation == 'none':
            self.activation = None
        else:
            assert 0, "Unsupported activation: {}".format(activation)

    def forward(self, x):
        
        out = self.fc(x)
        #print("out-size:"+str(out.size()))
        if self.norm:
            out = self.norm(out)
        if self.activation:
            out = self.activation(out)
        return out

class AntoEncoder(nn.Module):
    def __init__(self,hyperparameters):
        super(AntoEncoder,self).__init__()
        
        self.conv1=ConvBlock(3,16)

        
        self.downBlock1=nn.Sequential(ResBlock(16,16),DownSampleConv(16,32))
       
        self.downBlock2=nn.Sequential(ResBlock(32,32),DownSampleConv(32,64))
        
        self.downBlock3=nn.Sequential(ResBlock(64,64),DownSampleConv(64,128))
       
        self.downBlock4=nn.Sequential(ResBlock(128,128),DownSampleConv(128,256))
       
        self.downBlock5=nn.Sequential(ResBlock(256,256),DownSampleConv(256,512))
        
        self.downBlock6=nn.Sequential(ResBlock(512,512),DownSampleConv(512,1024))  #[1,1024,4,4]

        self.middle=ResBlock(1024,1024)  #[1,1024,4,4]

        self.upSampleBlock1=UpSamplingConv(2048,512)
        self.upRes1=ResBlock(512,512)
        self.upSampleBlock2=UpSamplingConv(1024,256)
        self.upRes2=ResBlock(256,256)
        self.upSampleBlock3=UpSamplingConv(512,128)
        self.upRes3=ResBlock(128,128)
        self.upSampleBlock4=UpSamplingConv(256,64)
        self.upRes4=ResBlock(64,64)
        self.upSampleBlock5=UpSamplingConv(128,32)
        self.upRes5=ResBlock(32,32)
        self.upSampleBlock6=UpSamplingConv(64,16)
        self.upRes6=ResBlock(16,16)

        self.ResOutPut=ResBlockSkip(32,16)
        self.convOut=ConvBlock(16,1,'sigmoid')  #tanh,sigmoid，之前这个是tanh激活函数

        
        self.linearModel=[]
        self.outputChanel=30  #384
        self.linearModel+=[LinearBlock(input_dim=16384, output_dim=512, norm='bn', activation='relu')]   #81,195
        self.linearModel+=[LinearBlock(input_dim=512, output_dim=512, norm='bn', activation='relu')]
        self.linearModel+=[LinearBlock(input_dim=512, output_dim=512, norm='bn', activation='relu')]
        self.linearModel+=[LinearBlock(input_dim=512, output_dim=512, norm='bn', activation='relu')]
        self.linearModel+=[LinearBlock(input_dim=512, output_dim=512, norm='bn', activation='relu')]
        self.linearModel+=[LinearBlock(input_dim=512, output_dim=self.outputChanel, norm='bn', activation='sigmoid')]  #sigmoid,tanh+
        self.linearModel = nn.Sequential(*self.linearModel)
        
        
        self.outputPath=hyperparameters['output_path']
        self.saveIter=hyperparameters['save_iter']
        
    def forward(self,x):
        #x=self.bn(x)
        
        x0=self.conv1(x)
        
        x1=self.downBlock1(x0)   #x1:[1,16,256,256]
        x2=self.downBlock2(x1)  #x2:[1,32,128,128]
        x3=self.downBlock3(x2)  #x3:[1,64,64,64]
        x4=self.downBlock4(x3)  #x4:[1,128,32,32]
        x5=self.downBlock5(x4)  #x5:[1,256,16,16]
        x6=self.downBlock6(x5)  #x6:[1,512,8,8]
        xmiddle=self.middle(x6)  #x7:[1,1024,4,4]
        
        #print("x6:",x6.size())
        #print("xmiddle:",xmiddle.size())
        xup1=self.upSampleBlock1(xmiddle,x6)  #xup1:[1,512,8,8]
        #print("xup1:",xup1.size())

        xup1=self.upRes1(xup1)

        xup2=self.upSampleBlock2(xup1,x5)  #xup2:[1,256,16,16]
        xup2=self.upRes2(xup2)

        xup3=self.upSampleBlock3(xup2,x4)  #xup3:[1,128,32,32]
        xup3=self.upRes3(xup3)

        xup4=self.upSampleBlock4(xup3,x3)  #xup4:[1,64,64,64]
        xup4=self.upRes4(xup4)

        xup5=self.upSampleBlock5(xup4,x2)     #xup5:[1,32,128,128]
        xup5=self.upRes5(xup5)

        xup6=self.upSampleBlock6(xup5,x1)     #xup6:[1,16,256,256]
        xup6=self.upRes6(xup6)

        xup7=self.ResOutPut(xup6,x0)     #xup7:[1,32,128,128]
        xGray=self.convOut(xup7)     #xup8:[1,16,256,256]
        
        xlinear=torch.flatten(xmiddle,1)
        #print("xlinear-size:",xlinear.size())  #[batchsize,16384]
        
        xcolor=self.linearModel(xlinear)
        xcolor=xcolor.view(xcolor.size(0),3,-1)#27,65
        return xGray,xcolor
    
    def saveModel(self,modelPath,iterations):
        Path=os.path.join(modelPath,'AutoEncoder_%08d.pt' % iterations)
        torch.save({'e':self.encoder.state_dict(),'d':self.decoder.state_dict()},Path)
    
        
        

        
        
