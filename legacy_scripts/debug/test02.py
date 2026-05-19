from tokenize import Double
from matplotlib import transforms
from network import AntoEncoder
import torch
from utils import get_config
from PIL import Image
from utils import saveImage,ColorOrderLoss
from torchvision import transforms
import os.path
from cmath import inf
import numpy as np
import torch.nn as nn
from skimage.metrics import structural_similarity
from skimage.metrics import peak_signal_noise_ratio
import torch.backends.cudnn as cudnn
from torchvision.utils import save_image


def gen_image(colormap, grayimage):
    # geneColormap[:,:,(icurve*ctrColorNum):endIndex]=curCurveColorPoints
            
    #print("geneColormap:"+str(geneColormap[0,0,:]))
    h=grayimage.size(2)
    w=grayimage.size(3)
    grayimage=grayimage.view(1,h*w)
    maxvalue=torch.max(grayimage,dim=2).values
    minvalue=torch.min(grayimage,dim=2).values
    maxvalue=maxvalue.view(1,1,1)
    minvalue=minvalue.view(1,1,1)
    grayimage=grayimage.view(1,h,w)
    grayimage=(grayimage-minvalue)/(maxvalue-minvalue)
    #print(predict_data_image)

    

    recon_image=torch.ones(3,1,grayimage.size(2)*grayimage.size(3)).cuda()
    recon_index=grayimage*255
    recon_index=torch.round(recon_index).type(torch.int32)
    recon_index=recon_index.view(1,1,-1).type(torch.int64)
    recon_image[:,0,:]=colormap[:,recon_index[0,0,:]]
    
    # for ib in range(batch_size):
    #     recon_image[ib,:,0,:]=geneColormap[ib,:,recon_index[ib,0,0,:]]
    recon_image=recon_image.view(3,256,256)


gray_image_filenames = os.listdir('./dataset/test/grayimagedata/')
colormap_filenames = os.listdir('./dataset/test/colormaps/')
for gray_image_filename in gray_image_filenames:
    for colormap_filename in colormap_filenames:
        gray_image = Image.open('./dataset/test/grayimagedata/' + gray_image_filename).convert('RGB')
        colormap = Image.open('./dataset/test/colormaps/' + colormap_filename).convert('RGB')
        print(gray_image.shape)
        gray_image=gray_image.resize((3, 256,256),Image.BILINEAR)
        gray_image=np.float64(gray_image)  #数值范围是0到255
        exit()
        
        
        
        # inputFiles.append(gray_image_filename.split('.')[0] + '_' + colormap_filename.split('.')[0] + '.png')