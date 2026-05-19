from utils import get_config, load_data, saveImage,transformImage,rgb2Lab,lab2rgb,ColorOrderLoss,rgb_to_lab,rgb_to_lab_colormap,plot_losses,cubic_spline_interpolate,cubic_spline_on_colormap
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
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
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
Optimizer = torch.optim.Adam(autoencoder.parameters(), lr = 1e-4,betas=(beta1, beta2))
scheduler = torch.optim.lr_scheduler.StepLR(Optimizer, recon_step_size, gamma=0.1, last_epoch=-1)

colorTrainnum=0
datalossValue=[]
colorlossValue=[]
reconlossValue=[]
totallossValue=[]
# plt.ion()
while True:
    for it,(image,txtdata,colormaps,imagepath) in enumerate(train_data):
        iterations=iterations+1

        # input_lab = rgb_to_lab(image)
        # input_colormap_lab = rgb_to_lab_colormap(colormaps)

        image=image.cuda().detach()#rgb图片tensor
        txtdata=txtdata.cuda().detach()#原灰度图tensor
        colormaps=colormaps.cuda().detach()#原colormap_tensor
        #print('image的形状和类型',image.shape,type(image))#[64, 3, 256, 256]
        #print(colormaps)
        #print('graydata的形状和类型',txtdata.shape,type(txtdata))#[64, 1, 256, 256]
        #print('colormap的形状和类型',colormaps.shape,type(colormaps))#[64, 3, 256]

        # input_lab = input_lab.cuda().detach()
        # input_colormap_lab = input_colormap_lab.cuda().detach()
        #print("----------------------",input_colormap_lab)
        image_data,image_color=autoencoder(image)#（64,3，10）
        #print("image_color:控制点的形状为",image_color.shape)
        #print(image_color.shape)
        colormapLength=colormaps.size(2)
        geneColormap=torch.zeros(batch_size,3,colormapLength).cuda()
        # for b_id in range(batch_size):
        #     #print("控制点的信息",image_color[b_id,:,:])
        #     x_id = 0
        #     x = torch.tensor([0,28,56,84,112,140,168,196,224,255],dtype=torch.float32)
        #     control_point_colormap = image_color[b_id,:,:]
        #     for index in range(256):
        #         if index<251:
        #             if index//28 >x_id:
        #                 x_id = x_id+1
        #         geneColormap[b_id,0,index] = control_point_colormap[0,x_id] + (control_point_colormap[0,x_id+1]-control_point_colormap[0,x_id])*((index-x[x_id])/(x[x_id+1]-x[x_id]))
        #         geneColormap[b_id,1,index] = control_point_colormap[1,x_id] + (control_point_colormap[1,x_id+1]-control_point_colormap[1,x_id])*((index-x[x_id])/(x[x_id+1]-x[x_id]))
        #         geneColormap[b_id,2,index] = control_point_colormap[2,x_id] + (control_point_colormap[2,x_id+1]-control_point_colormap[2,x_id])*((index-x[x_id])/(x[x_id+1]-x[x_id]))
        x = torch.tensor([0, 28, 56, 84, 112, 140, 168, 196, 224, 255], dtype=torch.float32).cuda()
        x_diff = x[1:] - x[:-1]  # (9,)

        # 像素点索引和对应的区间
        pixel_indices = torch.arange(colormapLength, dtype=torch.float32).cuda()  # (256,)
        x_id = torch.clamp_min((pixel_indices // 28).long(), 0)  # 每个像素的区间索引 (256,)
        x_id = torch.clamp(x_id, max=8)  # 确保 x_id + 1 不越界

        # 计算 alpha：每个像素点在区间内的插值系数
        alpha = (pixel_indices - x[x_id]) / x_diff[x_id]  # (256,)

        # 扩展维度以适应批次和通道：对所有批次和通道一次性计算
        alpha = alpha.unsqueeze(0).unsqueeze(0)  # (1, 1, 256)
        x_id = x_id.unsqueeze(0).unsqueeze(0).expand(batch_size, 3, -1)  # (batch_size, 3, 256)

        # 获取控制点的颜色值
        control_points_start = torch.gather(image_color, 2, x_id)  # (batch_size, 3, 256)
        control_points_end = torch.gather(image_color, 2, x_id + 1)  # (batch_size, 3, 256)

        # 线性插值
        geneColormap = control_points_start + alpha * (control_points_end - control_points_start)  # (batch_size, 3, 256)
            #print("-------",geneColormap.grad)
            #print("genecolormap",geneColormap[b_id,0,:])
        #geneColormap.requires_grad_()        
        #颜色有序性损失
        colororder_loss=colorOrderLoss(geneColormap)

        graydatah=image_data.size(2)
        graydataw=image_data.size(3)
        bs=image_data.size(0)
        image_data=image_data.view(bs,1,graydatah*graydatah)
        maxvalue=torch.max(image_data,dim=2).values  
        minvalue=torch.min(image_data,dim=2).values
        
        maxvalue=maxvalue.view(bs,1,1,1)
        minvalue=minvalue.view(bs,1,1,1)
        image_data=image_data.view(bs,1,graydatah,graydataw)
        image_data=(image_data-minvalue)/(maxvalue-minvalue)  

        dataloss=cal_loss(image_data,txtdata)
        colorloss=cal_loss(geneColormap,colormaps)
        # colorloss=cal_loss(geneColormap,input_colormap_lab)
        datalossValue.append(dataloss.item())
        colorlossValue.append(colorloss.item())
        
        recon_image=torch.ones(batch_size,3,1,image_data.size(2)*image_data.size(3)).cuda()
        recon_index=image_data*255
        recon_index=torch.round(recon_index).type(torch.int64)
        recon_index=recon_index.view(batch_size,1,1,-1)

        #recon_image[:,:,0,:]=geneColormap[:,:,recon_index[:,0,0,:]]
        for i in range(batch_size):
            recon_image[i,:,0,:]=geneColormap[i,:,recon_index[i,0,0,:]]
        recon_image=recon_image.view(batch_size,3,image_data.size(2),image_data.size(3))
        #print("recon_image:"+str(recon_image.size()))
        #print("image:"+str(image))
        
        recon_loss=cal_loss(recon_image,image)
        reconlossValue.append(recon_loss.item())
        totalloss=recon_loss+dataloss+colorloss+colororder_loss
        totallossValue.append(totalloss.item())
        print("迭代次数:"+str(iterations)+"   总的损失:"+str(totalloss.item())+"  数据损失:"+str(dataloss.item())+"   颜色损失:"+str(colorloss.item())+"   重建损失:"+str(recon_loss.item()))
        Optimizer.zero_grad()
        totalloss.backward()
        Optimizer.step()
        scheduler.step()
        #print(scheduler.get_lr()[0])
        # if iterations%1000 == 0:
        #     plt.clf()
        #     plot_losses(datalossValue, colorlossValue, reconlossValue, totallossValue)
        #     plt.pause(0.1)
        if iterations%save_iter==0:
            #print(image_data.size())
            image_color=geneColormap.view(geneColormap.size(0),3,-1)
            image_color=image_color.unsqueeze(2)
            image_color=image_color.repeat(1,1,30,1)
            #print(image_color.size())
            saveImage(image_data,outputPath+"data_image-"+str(iterations)+".png")
            saveImage(image_color,outputPath+"cololr_image-"+str(iterations)+".png")
            saveImage(recon_image,outputPath+"recon_image-"+str(iterations)+".png")
        
        if iterations%save_Model==0:
            save_model_path=os.path.join(model_path,'AutoEncoder_%08d.pt' % iterations)
            torch.save(autoencoder.state_dict(),save_model_path)
            #autoencoder.saveModel(model_path,iterations)
        
        if iterations%1000==0:
            np.savetxt("./output/reconloss.txt",reconlossValue,fmt='%f',delimiter=',')
            np.savetxt("./output/dataloss.txt",datalossValue,fmt='%f',delimiter=',')
            np.savetxt("./output/colorloss.txt",colorlossValue,fmt='%f',delimiter=',')
            np.savetxt("./output/totalloss.txt",totallossValue,fmt='%f',delimiter=',')
        
        if iterations >= max_iter:
             #autoencoder.saveModel(model_path,iterations)
             sys.exit('Finish training')
    # plt.ioff()
    # plt.show()
        
    
    
    
    
    