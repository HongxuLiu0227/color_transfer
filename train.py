import time
from utils import get_config, load_data, saveImage,transformImage,rgb2Lab,lab2rgb,ColorOrderLoss,rgb_to_lab,rgb_to_lab_colormap
from network import AntoEncoder
import sys
import torch.nn as nn
import torch
import torch.backends.cudnn as cudnn
import matplotlib.pyplot as plt
# from torchvision import utils as vutils
import os.path
import numpy as np
# from torch.autograd import Variable
#from skimage import color
# import scipy.interpolate as interpolate
#import cv2
#import matplotlib.pyplot as plt
#from scipy.interpolate import CubicSpline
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
orderlossValue=[]
print("Training started at:", time.strftime("%Y-%m-%d %H:%M:%S"))
if torch.cuda.is_available():
    print("Using GPU:", torch.cuda.get_device_name(0))
else:
    print("CUDA not available. Using CPU.")    
while True:

    for it,(image,txtdata,colormaps,imagepath) in enumerate(train_data):
        iterations=iterations+1

        #input_lab = rgb_to_lab(image)
        #input_colormap_lab = rgb_to_lab_colormap(colormaps)

        image=image.cuda().detach()#rgb图片tensor,shape([64, 3, 256, 256])
        txtdata=txtdata.cuda().detach()#原灰度图tensor,shape(64, 1, 256, 256)
        colormaps=colormaps.cuda().detach()#原colormap_tensor,shape(64,3,256)

        #input_lab = input_lab.cuda().detach()
        #input_colormap_lab = input_colormap_lab.cuda().detach()

        #image_data,image_color=autoencoder(input_lab)#image_color-shape(batch_size,3,10)
        image_data,image_color=autoencoder(image)
        colormapLength=colormaps.size(2) #256
        curveNumber=7   #曲线段数量
        ctrColorNum=colormapLength/curveNumber   #计算每段曲线控制多少颜色点
        curveNumber=int(curveNumber)  #
        ctrColorNum=int(ctrColorNum+1)
        geneColormap=torch.zeros(batch_size,3,colormapLength).cuda()
        
        M=torch.tensor([[1,4,1,0],[-3,0,3,0],[3,-6,3,0],[-1,3,-3,1]])
        M=M.type(torch.float32)
        M=M/6
        M=nn.Parameter(M, requires_grad=False)

        PMatrix=torch.zeros(batch_size,4,3*curveNumber)  #每一列生成一段曲线
        for icurve in range(curveNumber):  #0-8，包括8
            #print("icurve:"+str(icurve))
            P0=image_color[:,:,icurve]  #size:[batchsize,3]
            P1=image_color[:,:,icurve+1]
            P2=image_color[:,:,icurve+2]
            P3=image_color[:,:,icurve+3]
            #print(P0.size())
            PMatrix[:,0,(3*icurve):(3*icurve+3)]=P0[:,:]
            PMatrix[:,1,(3*icurve):(3*icurve+3)]=P1[:,:]
            PMatrix[:,2,(3*icurve):(3*icurve+3)]=P2[:,:]
            PMatrix[:,3,(3*icurve):(3*icurve+3)]=P3[:,:]
            #print(3*icurve,3*icurve+3)
        
        for icurve in range(curveNumber):
            segmenticontrolpoints=PMatrix[:,:,(3*icurve):(3*icurve+3)]  #[batch,4,3]
            #print(segmenticontrolpoints)
            segmenticontrolpoints=segmenticontrolpoints.permute(0,2,1)
            segmenticontrolpoints=segmenticontrolpoints.reshape(1,-1,4)
            segmenticontrolpoints=segmenticontrolpoints.permute(0,2,1)
            segmenticontrolpoints=segmenticontrolpoints.squeeze()
            #print(segmenticontrolpoints)
            #print(segmenticontrolpoints.size()) #[4,3*batchsize]
            corresColorNum=ctrColorNum
            endIndex=(icurve+1)*(ctrColorNum)
            endnumber=1
            tstepdivide=corresColorNum
            if icurve==(curveNumber-1):
                corresColorNum=colormapLength-ctrColorNum*icurve
                endIndex=colormapLength
                endnumber=1.01
                tstepdivide=corresColorNum-1
            #print(corresColorNum)
            
            tstep=1/(tstepdivide)
            tarray=torch.arange(0,endnumber,tstep)
            #print(tarray)  #20，16
            tMatrix=torch.zeros(corresColorNum,4)
            tMatrix[:,0]=1
            tMatrix[:,1]=tarray
            tMatrix[:,2]=tarray*tarray
            tMatrix[:,3]=tarray*tarray*tarray
            tMatrix=nn.Parameter(tMatrix, requires_grad=False) #[30,4]
            
            curCurveColorPoints=torch.mm(M,segmenticontrolpoints)
            curCurveColorPoints=torch.mm(tMatrix,curCurveColorPoints) #【30,3*batchsize】
            #print(curCurveColorPoints)
            curCurveColorPoints=curCurveColorPoints.permute(1,0)  #[3*batchsize,30]
            curCurveColorPoints=curCurveColorPoints.unsqueeze(0)
            curCurveColorPoints=curCurveColorPoints.reshape(batch_size,3,-1)
            
            geneColormap[:,:,(icurve*ctrColorNum):(endIndex)]=curCurveColorPoints        
        #颜色有序性损失
        colororder_loss=colorOrderLoss(geneColormap)
        orderlossValue.append(colororder_loss.item())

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
        colorloss=cal_loss(geneColormap,colormaps)
        #colorloss=cal_loss(geneColormap,input_colormap_lab)
        datalossValue.append(dataloss.item())
        colorlossValue.append(colorloss.item())
        
        recon_image=torch.ones(batch_size,3,1,image_data.size(2)*image_data.size(3)).cuda()
        recon_index=image_data*255
        recon_index=torch.round(recon_index).type(torch.int64)
        recon_index=recon_index.view(batch_size,1,1,-1)

        for i in range(batch_size):
            recon_image[i,:,0,:]=geneColormap[i,:,recon_index[i,0,0,:]]
        recon_image=recon_image.view(batch_size,3,image_data.size(2),image_data.size(3))
                
        #recon_loss=cal_loss(recon_image,input_lab)
        recon_loss=cal_loss(recon_image,image)
        reconlossValue.append(recon_loss.item())
        totalloss=recon_loss+dataloss+colorloss+colororder_loss
        totallossValue.append(totalloss.item())
        print("迭代次数:"+str(iterations)+"   总的损失:"+str(totalloss.item())+"  数据损失:"+str(dataloss.item())+"   颜色损失:"+str(colorloss.item())+"   重建损失:"+str(recon_loss.item())+"    顺序损失:"+str(colororder_loss.item()))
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
            np.savetxt("./output1/reconloss.txt",reconlossValue,fmt='%f',delimiter=',')
            np.savetxt("./output1/dataloss.txt",datalossValue,fmt='%f',delimiter=',')
            np.savetxt("./output1/colorloss.txt",colorlossValue,fmt='%f',delimiter=',')
            np.savetxt("./output1/totalloss.txt",totallossValue,fmt='%f',delimiter=',')
            np.savetxt("./output1/orderloss1.txt",orderlossValue,fmt='%f',delimiter=',')
        if iterations >= max_iter:
             #autoencoder.saveModel(model_path,iterations)
             sys.exit('Finish training')
                # 画出损失曲线
        # if iterations % 1000 == 0 or iterations == max_iter:
        #     plt.figure(figsize=(10, 6))
        #     plt.plot(datalossValue, label="Data Loss", color='blue')
        #     plt.plot(colorlossValue, label="Color Loss", color='red')
        #     plt.plot(reconlossValue, label="Reconstruction Loss", color='green')
        #     plt.plot(totallossValue, label="Total Loss", color='black', linewidth=2)
        #     plt.xlabel("Iterations")
        #     plt.ylabel("Loss")
        #     plt.title("Training Loss Curve")
        #     plt.legend()
        #     plt.grid()
        #     plt.savefig(f"{outputPath}/loss_curve_{iterations}.png")
        #     plt.show()
        
        # if iterations >= max_iter:
        #     sys.exit('Finish training')

print("Training finished at:", time.strftime("%Y-%m-%d %H:%M:%S"))
if torch.cuda.is_available():
    print("Using GPU:", torch.cuda.get_device_name(0))
else:
    print("CUDA not available. Using CPU.")    
    
    
    
    
    