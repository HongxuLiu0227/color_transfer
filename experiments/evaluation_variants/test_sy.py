from tokenize import Double
from matplotlib import transforms
from network import AntoEncoder
import torch
from utils import get_config,rgb2lab_fourdim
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
# from torchvision.utils import save_image

config = get_config("config.yaml") 

outputPath=config['output_path']



metricFile=open("metricCal.txt", "w") 

torch.cuda.set_device(0)
#trainer.decoder.eval()

#trainer.cuda()
#trainer.eval()

    

#PSNR 最小值为 0，PSNR 越大，两张图像差异越小,输入的图片格式iamgea=Image.open("./input/p1.png").convert('RGB')
def psnr(img1,img2,maxvalue):
    #img1,img2要转化为numpy数组
    img1=np.float64(img1)
    img2=np.float64(img2)
    mse=np.mean(np.square(img1-img2))  #700.6086146666667
    print("mse:"+str(mse))
    psnr=0
    if mse==0:
        psnr=inf
    else:
        psnr=10*np.log10(maxvalue*maxvalue/mse)
    #psnr2=peak_signal_noise_ratio(img1,img2,data_range=255)#和自己计算的结果一样
    print("psnr:"+str(psnr))

    metricFile.write("mse:"+str(mse)+'\n')
    metricFile.write("psnr:"+str(psnr)+'\n')
    return mse,psnr
    #print("psnr2:"+str(psnr2))
def ssim(img1,img2):
    #img1,img2要转化为numpy数组
    img1=np.float64(img1)
    img2=np.float64(img2)
    SSIMValue = structural_similarity(img1, img2, multichannel=True)
    print("ssim:"+str(SSIMValue))
    metricFile.write("ssim:"+str(SSIMValue)+'\n')
    return SSIMValue

transform_list = [transforms.ToTensor()]  #,transforms.Normalize((0.5, 0.5, 0.5),(0.5, 0.5, 0.5))
transform_list = [transforms.Resize([256,256])]+transform_list
transform = transforms.Compose(transform_list)

# inputFiles = []

# gray_image_filenames = os.listdir('./dataset/test/grayimagedata/')
# colormap_filenames = os.listdir('./dataset/test/colormaps/')
# for gray_image_filename in gray_image_filenames:
#     for colormap_filename in colormap_filenames:
#         inputFiles.append(gray_image_filename.split('.')[0] + '_' + colormap_filename.split('.')[0] + '.png')




inputFiles=os.listdir("./input/")
fileNumber=len(inputFiles)

print("文件数量：",fileNumber)
def finetuneTestImage():
    input_image_num=0
    totalgraymse=0
    totalgraypsnr=0
    totalgrayssim=0

    totalcolormapmse=0
    totalcolormappsnr=0
    totalcolormapssim=0

    totalreconmse=0
    totalreconpsnr=0
    totalreconssim=0
    for i in inputFiles:
        input_image_num=input_image_num+1
        #if input_image_num>300:
        #    break
        print("第",input_image_num,"个文件")
        trainer=AntoEncoder(config)
        autoEncoderModel=torch.load("./model_best/AutoEncoder_00050000.pt", map_location={'cuda:5': 'cuda:0'})#AutoEncoder_00060000,AutoEncoder_00100000
        trainer.load_state_dict(autoEncoderModel)
        trainer.eval()
        cudnn.benchmark = True
        
        trainer.cuda()
        cal_loss = nn.MSELoss()  #损失函数
        cal_colorOrderLoss=ColorOrderLoss()
        train_params=filter(lambda p: p.requires_grad,trainer.parameters())
        Optimizer = torch.optim.Adam(train_params, lr = 1e-4,betas=(0.5, 0.999))
        scheduler = torch.optim.lr_scheduler.StepLR(Optimizer, 1000, gamma=0.1, last_epoch=-1)

        print("./input/"+i)
        iterations=0
        imagename=i.split('/')
        imagename=imagename[0].split('.')
        #print(imagename[0])
        inputImage=Image.open("./input/"+i).convert('RGB')
        inputImage=transform(inputImage).unsqueeze(0) 
        ######################################################################
        '''
        modelinputImage_rgb=torch.ones(1,3,inputImage.size(2),inputImage.size(3))
        modelinputImage_rgb[0,:,:,:]=inputImage
        modelinputImage_rgb=modelinputImage_rgb.cuda().detach()
        
        # 读取RGB图像并转换为LAB颜色空间
        labImage = rgb2lab_fourdim(inputImage)
        # 准备模型输入张量
        modelinputImage = torch.ones(1, 3, labImage.size(2), labImage.size(3))
        modelinputImage[0,:,:,:] = labImage
        '''
        ###############################################################################
        #print(inputImage.size())
        #print(modelinputImage.size())
        #inputImage=inputImage.cuda().detach()
        modelinputImage=torch.ones(1,3,inputImage.size(2),inputImage.size(3))#源代码部分
        modelinputImage[0,:,:,:]=inputImage#源代码部分
        modelinputImage=modelinputImage.cuda().detach()
        
        iterNumber=1000
        batch_size=1
        for epoch in range(iterNumber):
            iterations=iterations+1
            predict_data_image,predict_colormap_image=trainer(modelinputImage)
            # print(predict_colormap_image.size())#[2,3,255]
            # if epoch == 999:
            #     torch.save(predict_colormap_image, 'controlpoint.pt')
            # print("predict_data_image-size:"+str(predict_data_image.size()))
            # print("predict_data_image:"+str(predict_data_image))
            
            colormapLength=256 #255
            curveNumber=7   #用多少段曲线
            ctrColorNum=colormapLength/curveNumber   #计算每段曲线控制多少颜色点
            curveNumber=int(curveNumber)  #
            ctrColorNum=int(ctrColorNum+1)
            #print(curveNumber)
            controlpointNum=curveNumber+3  #控制点的数目67
            
            geneColormap=torch.zeros(batch_size,3,colormapLength).cuda()
        
        
            M=torch.tensor([[1,4,1,0],[-3,0,3,0],[3,-6,3,0],[-1,3,-3,1]])
            M=M.type(torch.float32)
            M=M/6
            M=nn.Parameter(M, requires_grad=False)
        
            # ttttt=torch.tensor([0,1,2,3,4,5,6,7,8,9])
            # print(ttttt[1:5]) #输出1,2,3,4
            #print(tMatrix)
            PMatrix=torch.zeros(batch_size,4,3*curveNumber)  #每一列生成一段曲线
            for icurve in range(curveNumber):  #0-8，包括8
                P0=predict_colormap_image[:,:,icurve]  #size:[batchsize,3]
                P1=predict_colormap_image[:,:,icurve+1]
                P2=predict_colormap_image[:,:,icurve+2]
                P3=predict_colormap_image[:,:,icurve+3]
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
                # print(segmenticontrolpoints.size()) #[4,3*batchsize]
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
                #print(tarray)
                tMatrix=torch.zeros(corresColorNum,4)
                tMatrix[:,0]=1
                tMatrix[:,1]=tarray
                tMatrix[:,2]=tarray*tarray
                tMatrix[:,3]=tarray*tarray*tarray
                tMatrix=nn.Parameter(tMatrix, requires_grad=False) #[30,4]
            
                curCurveColorPoints=torch.mm(M,segmenticontrolpoints)  # [1,3]
                curCurveColorPoints=torch.mm(tMatrix,curCurveColorPoints) #【30,3*batchsize】
                #print(curCurveColorPoints)
                curCurveColorPoints=curCurveColorPoints.permute(1,0)  #[3*batchsize,30]
                curCurveColorPoints=curCurveColorPoints.unsqueeze(0)
                curCurveColorPoints=curCurveColorPoints.reshape(batch_size,3,-1)
                # print(curCurveColorPoints.size()) #[batch,3,30]
                # print(curCurveColorPoints)
                #curCurveColorPoints=curCurveColorPoints.permute(0,2,1)
                #print(curCurveColorPoints)  #[batchsize,30,3]
                #print(icurve*ctrColorNum,endIndex)
                geneColormap[:,:,(icurve*ctrColorNum):endIndex]=curCurveColorPoints
                # print(endIndex)  #[batchsize,30,3]
                
                # curCurveColorPoints=curCurveColorPoints.permute(0,2,1)
                # print(curCurveColorPoints.shape)  #[batchsize,37,3]
                
                # print(curCurveColorPoints)  #[batchsize,30,3]
                # exit()
            #print("geneColormap:"+str(geneColormap[0,0,:]))
            h=predict_data_image.size(2)
            w=predict_data_image.size(3)
            predict_data_image=predict_data_image.view(batch_size,1,h*w)
            maxvalue=torch.max(predict_data_image,dim=2).values
            minvalue=torch.min(predict_data_image,dim=2).values
            maxvalue=maxvalue.view(batch_size,1,1,1)
            minvalue=minvalue.view(batch_size,1,1,1)
            predict_data_image=predict_data_image.view(batch_size,1,h,w)
            predict_data_image=(predict_data_image-minvalue)/(maxvalue-minvalue)
            #print(predict_data_image)
        
            

            recon_image=torch.ones(batch_size,3,1,predict_data_image.size(2)*predict_data_image.size(3)).cuda()
            recon_index=predict_data_image*255
            recon_index=torch.round(recon_index).type(torch.int32)
            recon_index=recon_index.view(batch_size,1,1,-1).type(torch.int64)
            for ib in range(batch_size):
                recon_image[ib,:,0,:]=geneColormap[ib,:,recon_index[ib,0,0,:]]
            recon_image=recon_image.view(batch_size,3,256,256)
            recon_loss=cal_loss(recon_image,modelinputImage)#与rgb做loss，train里也是和rgbtesor做los
            #recon_loss=cal_loss(recon_image,modelinputImage)#源代码部分
            
            #颜色有序性损失
            colororder_loss=cal_colorOrderLoss(geneColormap)

            totalLoss=recon_loss+colororder_loss
            if iterations%10 == 0:
                print("迭代次数:"+str(iterations)+"     重建损失:"+str(totalLoss.item())+"     颜色有序性损失:"+str(colororder_loss.item()))  #+"     颜色有序性损失:"+str(colororder_loss.item())
            Optimizer.zero_grad()
            totalLoss.backward()
            Optimizer.step()
            scheduler.step()
            if epoch==iterNumber-1:
            # if epoch%200 == 0 or epoch==iterNumber-1:
                print(i)
                metricFile.write("FileName:"+i+'\n')
                imageEntireName=i.split('.')[0]
                splitnames=imageEntireName.split('_')
                data_name=splitnames[0]+".png"
                color_name=splitnames[1]+".png"
                # print(data_name)
                # print(color_name)
                # data_image=Image.open("./dataset/test/grayimagedata/"+data_name).convert('RGB')
                # data_image=data_image.resize((256,256),Image.BILINEAR)
                # data_image=np.float64(data_image)  #数值范围是0到255
                # data_image=data_image/255
                # data_image=data_image[:,:,0]
                #print("data_image-size:"+str(data_image.shape))# (256,256)
                # colormappng=Image.open("./dataset/test/colormaps/"+color_name).convert('RGB')
                # colormappng=np.array(colormappng)
                
                # colormappng=colormappng[0,:,:]  #[256,3]
                # colormappng=torch.from_numpy(colormappng).float()
                # #colortensor=torch.t(colormappng)  #(3,255)
                # color_numpy=colormappng.numpy()
                # color_numpy=color_numpy/255
                
                #print("color_numpy-size:"+str(color_numpy.shape))  #[3,256]
                #print(colortensor)
    
                image_color=geneColormap
                image_color=image_color.unsqueeze(2)
                image_color=image_color.repeat(1,1,30,1)
                #print(image_color.size())
                predict_data_image=predict_data_image[0,:,:,:]
                geneColormap=geneColormap[0,:,:]
                image_color=image_color[0,:,:,:]
                recon_image=recon_image[0,:,:,:]
                saveImage(predict_data_image,outputPath+"test-dataImage-"+imagename[0]+".png")
                saveImage(image_color,outputPath+"test-colorimage-"+imagename[0]+str(epoch)+".png")
                saveImage(recon_image,outputPath+"test-reconimage-"+imagename[0]+".png")
                print("图片生成成功")
                
                compare_imput_image=torch.squeeze(inputImage)
                compare_recon_image=torch.squeeze(recon_image)
                numpy_inputImage=compare_imput_image.detach().numpy()
                numpy_recon_image=compare_recon_image.cpu().detach().numpy()
                #原来[c,h,w]中c的位置为0，h为1，w为2,transpose(1,2,0)为将原来在1的h放在0的位置
                numpy_inputImage=numpy_inputImage.transpose(1,2,0)
                numpy_recon_image=numpy_recon_image.transpose(1,2,0)
               
    
                predict_data_image=torch.squeeze(predict_data_image)
                predict_data_image=predict_data_image.cpu().detach().numpy()
                #print(predict_data_image.shape)  #(256,256)
    
                compare_colormap_image=torch.squeeze(geneColormap)
                #compare_colormap_image=compare_colormap_image.repeat(3,1)  #[9,255]
                compare_colormap_image=torch.t(compare_colormap_image)
                #print("compare_colormap_image-size:"+str(compare_colormap_image.shape))
                numpy_pred_color=compare_colormap_image.cpu().detach().numpy()
                
                #print("numpy_pred_color-size:"+str(numpy_pred_color.shape))  #(3,256)

                #print(numpy_recon_image)

                # metricFile.write("灰度图像:"+'\n')
                # print("灰度图像-mse-psnr-ssim:")
                # graymse,graypsnr=psnr(predict_data_image,data_image,1)
                # grayssim=ssim(predict_data_image,data_image)
                #print(graymse,graypsnr,grayssim)
                # totalgraymse=totalgraymse+graymse
                # totalgraypsnr=totalgraypsnr+graypsnr
                # totalgrayssim=totalgrayssim+grayssim

                # print("颜色表-mse-psnr-ssim:")
                # metricFile.write("颜色表:"+'\n')
                # colormapmse,colormappsnr=psnr(numpy_pred_color,color_numpy,1)
                # colormapssim=ssim(numpy_pred_color,color_numpy)
                #print(colormapmse,colormappsnr,colormapssim)
                # totalcolormapmse=totalcolormapmse+colormapmse
                # totalcolormappsnr=totalcolormappsnr+colormappsnr
                # totalcolormapssim=totalcolormapssim+colormapssim

                print("重建图像-mse-psnr-ssim:")
                metricFile.write("重建图像:"+'\n')
                reconmse,reconpsnr=psnr(numpy_inputImage,numpy_recon_image,1)
                # reconssim=ssim(numpy_inputImage,numpy_recon_image)
                #print(reconmse,reconpsnr,reconssim)
                totalreconmse=totalreconmse+reconmse
                totalreconpsnr=totalreconpsnr+reconpsnr
                # totalreconssim=totalreconssim+reconssim
                metricFile.write('\n')

    print("平均灰度mse:",totalgraymse/fileNumber)      
    print("平均灰度psnr:",totalgraypsnr/fileNumber) 
    # print("平均灰度ssim:",totalgrayssim/fileNumber)       

    print("平均颜色表mse:",totalcolormapmse/fileNumber)      
    print("平均颜色表psnr:",totalcolormappsnr/fileNumber) 
    # print("平均颜色表ssim:",totalcolormapssim/fileNumber)   

    print("平均重建mse:",totalreconmse/fileNumber)      
    print("平均重建psnr:",totalreconpsnr/fileNumber) 
    # print("平均重建ssim:",totalreconssim/fileNumber)          
       
finetuneTestImage()

def finetuneModelOther():
    
    #cal_loss = nn.BCELoss()
    
    
    #冻结神经网络的Encoder部分
    #print(trainer.linearModel)
    #print("训练前的参数")
    # frozen_layers=[trainer.down1,trainer.down2,trainer.down3,trainer.down4,trainer.down5,trainer.down6,trainer.down7]
    # frozen_layers=[trainer.ConvUp1,trainer.ConvUp2,trainer.ConvUp3,trainer.ConvUp4,trainer.ConvUp5,trainer.ConvUp6,trainer.ConvUp7,trainer.ConvUp8,trainer.linearModel]
    # for layer in frozen_layers:
    #     for name,value in layer.named_parameters():
    #         value.requires_grad=False
            
    
    
    
    
    for i in inputFiles:
        
        trainer=AntoEncoder(config)
        autoEncoderModel=torch.load("./models/AutoEncoder_00050000.pt", map_location={'cuda:5': 'cuda:0'})#AutoEncoder_00060000,AutoEncoder_00100000
        trainer.load_state_dict(autoEncoderModel)
        trainer.eval()
        cudnn.benchmark = True
        trainer.cuda()
        cal_loss = nn.MSELoss()  #损失函数
        cal_colorOrderLoss=ColorOrderLoss()
        train_params=filter(lambda p: p.requires_grad,trainer.parameters())
        Optimizer = torch.optim.Adam(train_params, lr = 1e-4,betas=(0.5, 0.999))
        scheduler = torch.optim.lr_scheduler.StepLR(Optimizer, 1000, gamma=0.1, last_epoch=-1)

        

        

        print("./input/"+i)
        iterations=0
        imagename=i.split('/')
        imagename=imagename[0].split('.')

        inputImage=Image.open("./input/"+i).convert('RGB')
        inputImage=transform(inputImage).unsqueeze(0) 
        modelinputImage=torch.ones(1,3,inputImage.size(2),inputImage.size(3))
        modelinputImage[0,:,:,:]=inputImage
        
        #print(inputImage.size())
        #print(modelinputImage.size())
        #inputImage=inputImage.cuda().detach()
        modelinputImage=modelinputImage.cuda().detach()
        
        iterNumber=1000
        batch_size=1
        for epoch in range(iterNumber):
            iterations=iterations+1
            predict_data_image,predict_colormap_image=trainer(modelinputImage)
            #print(predict_colormap_image.size())#[2,3,255]
            # print("predict_data_image-size:"+str(predict_data_image.size()))
            # print("predict_data_image:"+str(predict_data_image))

            
            #predict_data_image=predict_data_image.squeeze()
            #predict_data_image=predict_data_image.unsqueeze(1)

            # print("predict_data_image:",predict_data_image.size())
            # save_image(predict_data_image,"output/middlelayer.png",nrow=1)
            # print("保存中间隐藏图片成功")


            colormapLength=256 #255
            curveNumber=7   #用多少段曲线
            ctrColorNum=colormapLength/curveNumber   #计算每段曲线控制多少颜色点
            curveNumber=int(curveNumber)  #
            ctrColorNum=int(ctrColorNum+1)
            #print(curveNumber)
            controlpointNum=curveNumber+3+10  #控制点的数目67
            
            geneColormap=torch.zeros(batch_size,3,colormapLength).cuda()
        
        
            M=torch.tensor([[1,4,1,0],[-3,0,3,0],[3,-6,3,0],[-1,3,-3,1]])
            M=M.type(torch.float32)
            M=M/6
            M=nn.Parameter(M, requires_grad=False)
        
            # ttttt=torch.tensor([0,1,2,3,4,5,6,7,8,9])
            # print(ttttt[1:5]) #输出1,2,3,4
            #print(tMatrix)
            PMatrix=torch.zeros(batch_size,4,3*curveNumber)  #每一列生成一段曲线
            for icurve in range(curveNumber):  #0-8，包括8
                P0=predict_colormap_image[:,:,icurve]  #size:[batchsize,3]
                P1=predict_colormap_image[:,:,icurve+1]
                P2=predict_colormap_image[:,:,icurve+2]
                P3=predict_colormap_image[:,:,icurve+3]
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
                #print(tarray)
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
                #print(curCurveColorPoints.size()) #[batch,3,30]
                #curCurveColorPoints=curCurveColorPoints.permute(0,2,1)
                #print(curCurveColorPoints)  #[batchsize,30,3]
                #print(icurve*ctrColorNum,endIndex)
                geneColormap[:,:,(icurve*ctrColorNum):endIndex]=curCurveColorPoints
            
            

            graydatah=predict_data_image.size(2)
            graydataw=predict_data_image.size(3)
            bs=predict_data_image.size(0)
            predict_data_image=predict_data_image.view(bs,1,graydatah*graydatah)
            maxvalue=torch.max(predict_data_image,dim=2).values  #[batchsize,1]
            minvalue=torch.min(predict_data_image,dim=2).values
            #print("maxvalue-size:",maxvalue.size())

            maxvalue=maxvalue.view(bs,1,1,1)
            minvalue=minvalue.view(bs,1,1,1)
            predict_data_image=predict_data_image.view(bs,1,graydatah,graydataw)
            predict_data_image=(predict_data_image-minvalue)/(maxvalue-minvalue)

        
            recon_image=torch.ones(batch_size,3,1,predict_data_image.size(2)*predict_data_image.size(3)).cuda()
            recon_index=predict_data_image*255
            recon_index=torch.round(recon_index).type(torch.int32)
            recon_index=recon_index.view(batch_size,1,1,-1).type(torch.int64)
            for ib in range(batch_size):
                recon_image[ib,:,0,:]=geneColormap[ib,:,recon_index[ib,0,0,:]]
            recon_image=recon_image.view(batch_size,3,256,256)
        
            recon_loss=cal_loss(recon_image,modelinputImage)

            #颜色有序性损失
            colororder_loss=cal_colorOrderLoss(geneColormap)

            totalLoss=recon_loss+colororder_loss
            print("迭代次数:"+str(iterations)+"     重建损失:"+str(totalLoss.item())+"     颜色有序性损失:"+str(colororder_loss.item()))  #+"     颜色有序性损失:"+str(colororder_loss.item())
            Optimizer.zero_grad()
            totalLoss.backward()
            Optimizer.step()
            scheduler.step()
            if epoch==iterNumber-1:
                
    
                image_color=geneColormap
                image_color=image_color.unsqueeze(2)
                image_color=image_color.repeat(1,1,30,1)
                #print(image_color.size())
                predict_data_image=predict_data_image[0,:,:,:]
                geneColormap=geneColormap[0,:,:]
                image_color=image_color[0,:,:,:]
                recon_image=recon_image[0,:,:,:]
                saveImage(predict_data_image,outputPath+"test-dataImage-"+imagename[0]+".png")
                saveImage(image_color,outputPath+"test-colorimage-"+imagename[0]+".png")
                saveImage(recon_image,outputPath+"test-reconimage-"+imagename[0]+".png")
                print("图片生成成功")
                
                
                
        #break

def predictresult(imagepath):
    trainer=AntoEncoder(config)
    autoEncoderModel=torch.load("./models/AutoEncoder_00050000.pt", map_location={'cuda:5': 'cuda:0'})#AutoEncoder_00060000,AutoEncoder_00100000
    trainer.load_state_dict(autoEncoderModel)
    trainer.eval()
    cudnn.benchmark = True
    trainer.cuda()
    cal_loss = nn.MSELoss()  #损失函数
    cal_colorOrderLoss=ColorOrderLoss()
    train_params=filter(lambda p: p.requires_grad,trainer.parameters())
    Optimizer = torch.optim.Adam(train_params, lr = 1e-4,betas=(0.5, 0.999))
    scheduler = torch.optim.lr_scheduler.StepLR(Optimizer, 1000, gamma=0.1, last_epoch=-1)


        
        
    inputImage=Image.open(imagepath).convert('RGB')
    inputImage=transform(inputImage).unsqueeze(0) 
    modelinputImage=torch.ones(1,3,inputImage.size(2),inputImage.size(3))
    modelinputImage[0,:,:,:]=inputImage
        
        
    modelinputImage=modelinputImage.cuda().detach()
        
    iterNumber=10
    batch_size=1
    iterations=0
    for epoch in range(iterNumber):
        iterations=iterations+1
        predict_data_image,predict_colormap_image=trainer(modelinputImage)
           

        colormapLength=256 #255
        curveNumber=7   #用多少段曲线
        ctrColorNum=colormapLength/curveNumber   #计算每段曲线控制多少颜色点
        curveNumber=int(curveNumber)  #
        ctrColorNum=int(ctrColorNum+1)
        #print(curveNumber)
        controlpointNum=curveNumber+3  #控制点的数目67
            
        geneColormap=torch.zeros(batch_size,3,colormapLength).cuda()
        
        
        M=torch.tensor([[1,4,1,0],[-3,0,3,0],[3,-6,3,0],[-1,3,-3,1]])
        M=M.type(torch.float32)
        M=M/6
        M=nn.Parameter(M, requires_grad=False)
        
        # ttttt=torch.tensor([0,1,2,3,4,5,6,7,8,9])
        # print(ttttt[1:5]) #输出1,2,3,4
        #print(tMatrix)
        PMatrix=torch.zeros(batch_size,4,3*curveNumber)  #每一列生成一段曲线
        for icurve in range(curveNumber):  #0-8，包括8
            P0=predict_colormap_image[:,:,icurve]  #size:[batchsize,3]
            P1=predict_colormap_image[:,:,icurve+1]
            P2=predict_colormap_image[:,:,icurve+2]
            P3=predict_colormap_image[:,:,icurve+3]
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
            #print(tarray)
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
        
            geneColormap[:,:,(icurve*ctrColorNum):endIndex]=curCurveColorPoints
            
            

        graydatah=predict_data_image.size(2)
        graydataw=predict_data_image.size(3)
        bs=predict_data_image.size(0)
        predict_data_image=predict_data_image.view(bs,1,graydatah*graydatah)
        maxvalue=torch.max(predict_data_image,dim=2).values  #[batchsize,1]
        minvalue=torch.min(predict_data_image,dim=2).values
        #print("maxvalue-size:",maxvalue.size())

        maxvalue=maxvalue.view(bs,1,1,1)
        minvalue=minvalue.view(bs,1,1,1)
        predict_data_image=predict_data_image.view(bs,1,graydatah,graydataw)
        predict_data_image=(predict_data_image-minvalue)/(maxvalue-minvalue)

        
        recon_image=torch.ones(batch_size,3,1,predict_data_image.size(2)*predict_data_image.size(3)).cuda()
        recon_index=predict_data_image*255
        recon_index=torch.round(recon_index).type(torch.int32)
        recon_index=recon_index.view(batch_size,1,1,-1).type(torch.int64)
        for ib in range(batch_size):
            recon_image[ib,:,0,:]=geneColormap[ib,:,recon_index[ib,0,0,:]]
        recon_image=recon_image.view(batch_size,3,256,256)
        
        recon_loss=cal_loss(recon_image,modelinputImage)

        #颜色有序性损失
        colororder_loss=cal_colorOrderLoss(geneColormap)

        totalLoss=recon_loss+colororder_loss
        print("迭代次数:"+str(iterations)+"     重建损失:"+str(totalLoss.item())+"     颜色有序性损失:"+str(colororder_loss.item()))  #+"     颜色有序性损失:"+str(colororder_loss.item())
        Optimizer.zero_grad()
        totalLoss.backward()
        Optimizer.step()
        scheduler.step()
        if epoch==iterNumber-1:
                
    
            image_color=geneColormap
            image_color=image_color.unsqueeze(2)
            image_color=image_color.repeat(1,1,30,1)
            #print(image_color.size())
            predict_data_image=predict_data_image[0,:,:,:]
            geneColormap=geneColormap[0,:,:]
            image_color=image_color[0,:,:,:]
            recon_image=recon_image[0,:,:,:]
            saveImage(predict_data_image,outputPath+"test-dataImage.png")
            saveImage(image_color,outputPath+"test-colorimage.png")
            saveImage(recon_image,outputPath+"test-reconimage.png")
            print("图片生成成功")

#finetuneModelOther()
#finetuneTestImage()

# predictresult("input/C3.png")
