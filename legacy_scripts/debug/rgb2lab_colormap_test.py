from utils import get_config, load_data, saveImage,transformImage,rgb2Lab,lab2rgb,ColorOrderLoss,rgb_to_lab,rgb_to_lab_colormap,lab_to_rgb
from network import AntoEncoder
import sys
import torch.nn as nn
import torch
import torch.backends.cudnn as cudnn
# from torchvision import utils as vutils
import os.path
import numpy as np
# from torch.autograd import Variable
from skimage import color
# import scipy.interpolate as interpolate
import cv2
config = get_config("config.yaml") 

max_iter=config['max_iter']
batch_size=config['batch_size']
data_path=config['data_path']
outputPath=config['output_path']
save_iter=config['save_iter']
model_path=config['model_path']

save_Model=config['save_model']

beta1=config['beta1']
beta2=config['beta2']


cudnn.benchmark = True
torch.cuda.set_device(0)
autoencoder=AntoEncoder(config)
autoencoder.cuda()
train_data=load_data(data_path,batch_size) #获取训练图片

#print('train_loader.size: ',str(train_data.size())) 
iterations=0
data_step_size=config['data_step_size']
color_step_size=config['color_step_size']
recon_step_size=config['recon_step_size']
cal_loss = nn.MSELoss()  #损失函数
#cal_loss=nn.BCELoss()
colorOrderLoss=ColorOrderLoss()

# dataOptimizer = torch.optim.Adam(autoencoder.parameters(), lr = 1e-3,betas=(beta1, beta2))  #Adam优化
# colorOptimizer = torch.optim.Adam(autoencoder.parameters(), lr = 1e-3,betas=(beta1, beta2)) 
# data_scheduler = torch.optim.lr_scheduler.StepLR(dataOptimizer, data_step_size, gamma=0.1, last_epoch=-1)
# color_scheduler = torch.optim.lr_scheduler.StepLR(colorOptimizer, color_step_size, gamma=0.1, last_epoch=-1)
Optimizer = torch.optim.Adam(autoencoder.parameters(), lr = 1e-3,betas=(beta1, beta2))
scheduler = torch.optim.lr_scheduler.StepLR(Optimizer, recon_step_size, gamma=0.1, last_epoch=-1)

colorTrainnum=0
datalossValue=[]
colorlossValue=[]
reconlossValue=[]
totallossValue=[]
for it,(image,txtdata,colormaps,imagepath) in enumerate(train_data):
    iterations=iterations+1
    img = torch.zeros(1,3,image.size(2),image.size(3))
    colormap = torch.zeros(1,3,colormaps.size(2))
    img[0,:,:,:] = image[0,:,:,:]
    colormap[0,:,:] = colormaps[0,:,:]

    lab_img = rgb_to_lab(img)
    lab_colormap = rgb_to_lab_colormap(colormap)
    lab_img = lab_img[0,:,:,:]
    lab_colormap = lab_colormap[0,:,:]
    lab_colormap_img = torch.zeros(3,30,lab_colormap.size(1))
    for i in range(30):
        lab_colormap_img[:,i,:] = lab_colormap
    rgb_img = lab_to_rgb(lab_img)
    rgb_colormap = lab_to_rgb(lab_colormap_img)
    #保存对应的图片，or，lab，rgb
    saveImage(img[0],'./output_new/'+"or_img.png")                                       
    saveImage(lab_img,'./output_new/'+"lab_img.png")
    saveImage(lab_colormap_img,'./output_new/'+"lab_colormap.png")
    saveImage(rgb_img,'./output_new/'+"rgb_img.png")
    saveImage(rgb_colormap,'./output_new/'+"rgb_colormap.png")
    print("finish")
    # image=image.cuda().detach()#rgb图片tensor
    # txtdata=txtdata.cuda().detach()#原灰度图tensor
    # colormaps=colormaps.cuda().detach()#原colormap_tensor