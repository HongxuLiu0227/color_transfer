from utils import get_config, load_data, saveImage,transformImage,rgb2Lab,lab2rgb,ColorOrderLoss,rgb_to_lab,rgb_to_lab_colormap,plot_losses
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
Optimizer = torch.optim.Adam(autoencoder.parameters(), lr = 1e-3,betas=(beta1, beta2))
scheduler = torch.optim.lr_scheduler.StepLR(Optimizer, recon_step_size, gamma=0.1, last_epoch=-1)

colorTrainnum=0
datalossValue=[]
colorlossValue=[]
reconlossValue=[]
totallossValue=[]
while True:
    for it,(image,txtdata,colormaps,imagepath) in enumerate(train_data):
        iterations=iterations+1

        input_lab = rgb_to_lab(image)
        input_colormap_lab = rgb_to_lab_colormap(colormaps)

        image=image.cuda().detach()#rgb图片tensor,shape([64, 3, 256, 256])
        txtdata=txtdata.cuda().detach()#原灰度图tensor,shape(64, 1, 256, 256)
        colormaps=colormaps.cuda().detach()#原colormap_tensor,shape(64,3,256)

        input_lab = input_lab.cuda().detach()
        input_colormap_lab = input_colormap_lab.cuda().detach()

        image_data,image_color=autoencoder(input_lab)#image_color-shape(batch_size,3,10)


            # 初始化一些参数
        colormapLength = colormaps.size(2)  # 256
        curveNumber = 7  # 曲线段数量
        ctrColorNum = colormapLength / curveNumber  # 每段曲线控制多少颜色点
        curveNumber = int(curveNumber)
        ctrColorNum = int(ctrColorNum + 1)
        geneColormap = torch.zeros(batch_size, 3, colormapLength).cuda()

        # 计算每段颜色曲线的控制点
        PMatrix = torch.zeros(batch_size, 4, 3 * curveNumber)  # 每一列生成一段曲线
        for icurve in range(curveNumber):
            P0 = image_color[:, :, icurve]  # size:[batchsize, 3]
            P1 = image_color[:, :, icurve + 1]
            P2 = image_color[:, :, icurve + 2]
            P3 = image_color[:, :, icurve + 3]
            PMatrix[:, 0, (3 * icurve):(3 * icurve + 3)] = P0[:, :]
            PMatrix[:, 1, (3 * icurve):(3 * icurve + 3)] = P1[:, :]
            PMatrix[:, 2, (3 * icurve):(3 * icurve + 3)] = P2[:, :]
            PMatrix[:, 3, (3 * icurve):(3 * icurve + 3)] = P3[:, :]

# 确保 ctrColorNum 的值在所有情况下都一致
# 你可以重新检查 ctrColorNum 的计算方法，确保它适应所有情况
        for icurve in range(curveNumber):
            segmenticontrolpoints = PMatrix[:, :, (3 * icurve):(3 * icurve + 3)]  # [batch, 4, 3]
            segmenticontrolpoints = segmenticontrolpoints.permute(0, 2, 1)  # [batch, 3, 4]
            segmenticontrolpoints = segmenticontrolpoints.squeeze()  # [batch, 3 * 4]

            # 为每个样本执行三次样条插值
            for b in range(batch_size):
                # 对每个颜色通道分别执行三次样条插值
                for c in range(3):  # 3个颜色通道
                    # 获取当前颜色通道的控制点
                    y = segmenticontrolpoints[b, c, :].detach().cpu().numpy()  # 获取当前颜色通道的4个控制点
                    # 使用scipy的CubicSpline进行插值
                    spline = CubicSpline([0, 1, 2, 3], y)
                    
                    # 计算当前段的插值点数
                    if icurve == (curveNumber - 1):  # 最后一段
                        corresColorNum = colormapLength - ctrColorNum * (curveNumber - 1)  # 剩余的颜色点数
                    else:  # 其他段
                        corresColorNum = ctrColorNum
                    
                    # 生成与对应插值点数匹配的插值点
                    t = np.linspace(0, 1, corresColorNum)
                    interpolated_points = spline(t)

                    # 打印调试信息，检查插值点数量
                    #print(f"icurve: {icurve}, ctrColorNum: {ctrColorNum}, interpolated_points size: {len(interpolated_points)}")

                    # 如果插值点数量和目标不一致，进行调整
                    if len(interpolated_points) != corresColorNum:
                        #print(f"Adjusting interpolated points length. Current length: {len(interpolated_points)}, expected length: {corresColorNum}")
                        if len(interpolated_points) < corresColorNum:
                            interpolated_points = np.pad(interpolated_points, (0, corresColorNum - len(interpolated_points)), 'edge')
                        else:
                            interpolated_points = interpolated_points[:corresColorNum]

                    # 打印调试信息，检查目标张量的索引范围
                    target_start_index = icurve * ctrColorNum
                    target_end_index = (icurve + 1) * ctrColorNum
                    if icurve == (curveNumber - 1):  # 如果是最后一段，调整最后一段的范围
                        target_end_index = colormapLength  # 最后一段填充到colormapLength

                    #print(f"target_start_index: {target_start_index}, target_end_index: {target_end_index}")

                    # 确保插值结果的尺寸与目标尺寸匹配
                    try:
                        geneColormap[b, c, target_start_index:target_end_index] = torch.tensor(interpolated_points).cuda()
                    except Exception as e:
                        print(f"Error in assignment: {e}")
                        print(f"geneColormap shape: {geneColormap.shape}")
                        print(f"interpolated_points shape: {len(interpolated_points)}")



        #颜色有序性损失
        colororder_loss=colorOrderLoss(geneColormap)

        graydatah=image_data.size(2)
        graydataw=image_data.size(3)
        bs=image_data.size(0)
        image_data=image_data.view(bs,1,graydatah*graydatah)
        maxvalue=torch.max(image_data,dim=2).values  #[batchsize,1]
        minvalue=torch.min(image_data,dim=2).values
        
        maxvalue=maxvalue.view(bs,1,1,1)
        minvalue=minvalue.view(bs,1,1,1)
        image_data=image_data.view(bs,1,graydatah,graydataw)
        image_data=(image_data-minvalue)/(maxvalue-minvalue)  #归一化后的灰度图

        dataloss=cal_loss(image_data,txtdata)
        #colorloss=cal_loss(geneColormap,colormaps)
        colorloss=cal_loss(geneColormap,input_colormap_lab)
        datalossValue.append(dataloss.item())
        colorlossValue.append(colorloss.item())
        
        recon_image=torch.ones(batch_size,3,1,image_data.size(2)*image_data.size(3)).cuda()
        recon_index=image_data*255
        recon_index=torch.round(recon_index).type(torch.int64)
        recon_index=recon_index.view(batch_size,1,1,-1)

        for i in range(batch_size):
            recon_image[i,:,0,:]=geneColormap[i,:,recon_index[i,0,0,:]]
        recon_image=recon_image.view(batch_size,3,image_data.size(2),image_data.size(3))
                
        recon_loss=cal_loss(recon_image,input_lab)
        reconlossValue.append(recon_loss.item())
        totalloss=recon_loss+dataloss+colorloss+colororder_loss
        totallossValue.append(totalloss.item())
        print("迭代次数:"+str(iterations)+"   总的损失:"+str(totalloss.item())+"  数据损失:"+str(dataloss.item())+"   颜色损失:"+str(colorloss.item())+"   重建损失:"+str(recon_loss.item()))
        #0.09115856885910034  数据损失:0.04378967359662056   颜色损失:0.025100350379943848   重建损失:0.022269411012530327
        Optimizer.zero_grad()
        totalloss.backward()
        Optimizer.step()
        scheduler.step()
        #print(scheduler.get_lr()[0])
        # if iterations%1000 == 0:
        #     plot_losses(datalossValue, colorlossValue, reconlossValue, totallossValue)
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
        
        
    
    
    
    
    