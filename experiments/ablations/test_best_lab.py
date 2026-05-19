from tokenize import Double
from matplotlib import transforms
from network import AntoEncoder
import torch
from utils import get_config
from PIL import Image
from utils import saveImage,ColorOrderLoss,rgb_to_lab,rgb_to_lab_colormap,lab_to_rgb
from torchvision import transforms
import os.path
from cmath import inf
import numpy as np
import torch.nn as nn
from skimage.metrics import structural_similarity
from skimage.metrics import peak_signal_noise_ratio
import torch.backends.cudnn as cudnn
from skimage import color
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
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

transform_list = [transforms.ToTensor()]  #,transforms.Normalize((0.5, 0.5, 0.5),(0.5, 0.5, 0.5))#创建转换列表，初始化只包含一个totensor()转化，totensor()将PIL或Numpy数组转化为torch.FloatTensor类型,并将像素值归一化
transform_list = [transforms.Resize([256,256])]+transform_list#将resize()转化加入到转化列表的开始位置,先进行resize()再进行Totensor()，再进行归一化
transform = transforms.Compose(transform_list)#将转换操作组合成一个新的转化操作transform

input_file_name = './input_sy/'

inputFiles=os.listdir(input_file_name)#获取输入图片名列表
fileNumber=len(inputFiles)#获取图片名列表长度
print("文件数量：",fileNumber)#打印图片数量
def finetuneTestImage():
    
    totalgraymse=0
    totalgraypsnr=0
    totalgrayssim=0

    totalcolormapmse=0
    totalcolormappsnr=0
    totalcolormapssim=0

    totalreconmse=0
    totalreconpsnr=0
    totalreconssim=0

    for i in inputFiles:#开始处理每个图片
        trainer=AntoEncoder(config)
        autoEncoderModel=torch.load("./models/AutoEncoder_00050000-lab-bspline.pt", map_location={'cuda:5': 'cuda:0'})#AutoEncoder_00060000,AutoEncoder_00100000#加载模型
        trainer.load_state_dict(autoEncoderModel)
        
        trainer.cuda()
        if 1 == 1:
            print("1")
            # print("网络结构：")
            # print(trainer)

            # for param in trainer.conv1.model[0].parameters():
            #     param.requires_grad = False
            # for param in trainer.conv1.model[1].parameters():
            #     param.requires_grad = False

            # for param in trainer.downBlock1[0].conv1.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock1[0].norm1.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock1[0].conv2.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock1[0].norm2.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock1[1].model[0].parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock1[1].model[1].parameters():
            #     param.requires_grad = False

            # for param in trainer.downBlock2[0].conv1.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock2[0].norm1.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock2[0].conv2.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock2[0].norm2.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock2[1].model[0].parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock2[1].model[1].parameters():
            #     param.requires_grad = False
            
            # for param in trainer.downBlock3[0].conv1.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock3[0].norm1.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock3[0].conv2.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock3[0].norm2.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock3[1].model[0].parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock3[1].model[1].parameters():
            #     param.requires_grad = False
            
            # for param in trainer.downBlock4[0].conv1.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock4[0].norm1.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock4[0].conv2.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock4[0].norm2.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock4[1].model[0].parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock4[1].model[1].parameters():
            #     param.requires_grad = False

            # for param in trainer.downBlock5[0].conv1.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock5[0].norm1.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock5[0].conv2.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock5[0].norm2.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock5[1].model[0].parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock5[1].model[1].parameters():
            #     param.requires_grad = False
            
            # for param in trainer.downBlock6[0].conv1.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock6[0].norm1.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock6[0].conv2.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock6[0].norm2.parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock6[1].model[0].parameters():
            #     param.requires_grad = False
            # for param in trainer.downBlock6[1].model[1].parameters():
            #     param.requires_grad = False
            
            # for param in trainer.middle.conv1.parameters():
            #     param.requires_grad = False
            # for param in trainer.middle.norm1.parameters():
            #     param.requires_grad = False
            # for param in trainer.middle.conv2.parameters():
            #     param.requires_grad = False
            # for param in trainer.middle.norm2.parameters():
            #     param.requires_grad = False
            # for param in trainer.upSampleBlock1.conup.parameters():
            #     param.requires_grad = False
            # for param in trainer.upSampleBlock1.model[0].parameters():
            #     param.requires_grad = False
            # for param in trainer.upSampleBlock1.model[1].parameters():
            #     param.requires_grad = False

            # for param in trainer.upRes1.conv1.parameters():
            #     param.requires_grad = False
            # for param in trainer.upRes1.norm1.parameters():
            #     param.requires_grad = False
            # for param in trainer.upRes1.conv2.parameters():
            #     param.requires_grad = False
            # for param in trainer.upRes1.norm2.parameters():
            #     param.requires_grad = False
            
            # for param in trainer.upSampleBlock2.conup.parameters():
            #     param.requires_grad = False
            # for param in trainer.upSampleBlock2.model[0].parameters():
            #     param.requires_grad = False
            # for param in trainer.upSampleBlock2.model[1].parameters():
            #     param.requires_grad = False

            # for param in trainer.upRes2.conv1.parameters():
            #     param.requires_grad = False
            # for param in trainer.upRes2.norm1.parameters():
            #     param.requires_grad = False
            # for param in trainer.upRes2.conv2.parameters():
            #     param.requires_grad = False
            # for param in trainer.upRes2.norm2.parameters():
            #     param.requires_grad = False
            
            # for param in trainer.upSampleBlock3.conup.parameters():
            #     param.requires_grad = False
            # for param in trainer.upSampleBlock3.model[0].parameters():
            #     param.requires_grad = False
            # for param in trainer.upSampleBlock3.model[1].parameters():
            #     param.requires_grad = False

            # for param in trainer.upRes3.conv1.parameters():
            #     param.requires_grad = False
            # for param in trainer.upRes3.norm1.parameters():
            #     param.requires_grad = False
            # for param in trainer.upRes3.conv2.parameters():
            #     param.requires_grad = False
            # for param in trainer.upRes3.norm2.parameters():
            #     param.requires_grad = False

            # for param in trainer.upSampleBlock4.conup.parameters():
            #     param.requires_grad = False
            # for param in trainer.upSampleBlock4.model[0].parameters():
            #     param.requires_grad = False
            # for param in trainer.upSampleBlock4.model[1].parameters():
            #     param.requires_grad = False

            # for param in trainer.upRes4.conv1.parameters():
            #     param.requires_grad = False
            # for param in trainer.upRes4.norm1.parameters():
            #     param.requires_grad = False
            # for param in trainer.upRes4.conv2.parameters():
            #     param.requires_grad = False
            # for param in trainer.upRes4.norm2.parameters():
            #     param.requires_grad = False
            
            # for param in trainer.upSampleBlock5.conup.parameters():
            #     param.requires_grad = False
            # for param in trainer.upSampleBlock5.model[0].parameters():
            #     param.requires_grad = False
            # for param in trainer.upSampleBlock5.model[1].parameters():
            #     param.requires_grad = False

            # for param in trainer.upRes5.conv1.parameters():
            #     param.requires_grad = False
            # for param in trainer.upRes5.norm1.parameters():
            #     param.requires_grad = False
            # for param in trainer.upRes5.conv2.parameters():
            #     param.requires_grad = False
            # for param in trainer.upRes5.norm2.parameters():
            #     param.requires_grad = False
            
            # for param in trainer.upSampleBlock6.conup.parameters():
            #     param.requires_grad = False
            # for param in trainer.upSampleBlock6.model[0].parameters():
            #     param.requires_grad = False
            # for param in trainer.upSampleBlock6.model[1].parameters():
            #     param.requires_grad = False

            # for param in trainer.upRes6.conv1.parameters():
            #     param.requires_grad = False
            # for param in trainer.upRes6.norm1.parameters():
            #     param.requires_grad = False
            # for param in trainer.upRes6.conv2.parameters():
            #     param.requires_grad = False
            # for param in trainer.upRes6.norm2.parameters():
            #     param.requires_grad = False
            
            # for param in trainer.ResOutPut.conv1.parameters():
            #     param.requires_grad = False
            # for param in trainer.ResOutPut.norm1.parameters():
            #     param.requires_grad = False
            # for param in trainer.convOut.model[0].parameters():
            #     param.requires_grad = False
            # for param in trainer.convOut.model[1].parameters():
            #     param.requires_grad = False
            
        trainer.eval()
        cudnn.benchmark = True
        cal_loss = nn.MSELoss()  #损失函数
        cal_colorOrderLoss=ColorOrderLoss()
        train_params=filter(lambda p: p.requires_grad,trainer.parameters())
        Optimizer = torch.optim.Adam(train_params, lr = 1e-4,betas=(0.5, 0.999))
        scheduler = torch.optim.lr_scheduler.StepLR(Optimizer, 1000, gamma=0.1, last_epoch=-1)

        print(input_file_name+i)
        iterations=0
        imagename=i.split('/')
        imagename=imagename[0].split('.')
        #print(imagename[0])
        inputImage=Image.open(input_file_name+i).convert('RGB')#打开图片shape（RGB,h,w）
        inputImage=transform(inputImage).unsqueeze(0)#给图片张量增加一个维度shape(new,rgb,h,w) 

        modelinputImage=torch.ones(1,3,inputImage.size(2),inputImage.size(3))#创建一个跟输入大小相同的全1张量
        modelinputImage[0,:,:,:]=inputImage#将图片张量赋值给新创建的张量
        #modelinputImage[0,:,:,:]=input_lab
        #print('inputimage的形状',inputImage.shape)
        modelinputImage = rgb_to_lab(modelinputImage)
        modelinputImage=modelinputImage.cuda().detach()#将模型输入张量放到cuda上
        first_data = torch.ones(1,1,256,256)
        first_colormap = torch.ones(1,3,256)
        iterNumber=1000#迭代次数
        batch_size=1#批次大小
        for epoch in range(iterNumber):#开始迭代处理
            iterations=iterations+1
            predict_data_image,predict_colormap_image=trainer(modelinputImage)#获取模型输出的灰度图和colormap


            # print('模型输出的灰度图data_image的形状为',predict_data_image.shape)
            # print('模型输出的colormapimage形状为',predict_colormap_image.shape)
            control_point_colormap = predict_colormap_image[0,:,:]#shape(3,10)

            # cpcolormap = torch.ones(3,256)
            # cpnum = 0
            # for cpindex in range(256):
            #     cpnum = cpindex//26
            #     cpcolormap[:,cpindex] = control_point_colormap[:,cpnum]
            # cpcolormap_30 = torch.zeros(3,30,cpcolormap.size(1))
            # for ii in range(30):
            #     cpcolormap_30[:,ii,:] = cpcolormap
            # cp_output = lab_to_rgb(cpcolormap_30)
            # if epoch==iterNumber-1:
            #     saveImage(cp_output, './111/'+"cpcpcp.png")
            #     print("控制点的颜色为",control_point_colormap)#shape(3,10)


            colormapLength=256 #255
            curveNumber=7   #用多少段曲线，控制点个数为curveNumber+3
            ctrColorNum=colormapLength/curveNumber   #计算每段曲线控制多少颜色点
            curveNumber=int(curveNumber)  #曲线段个数取整数
            ctrColorNum=int(ctrColorNum+1)#颜色点个数取整数
            #print(curveNumber)
            #controlpointNum=curveNumber+3  #控制点的数目67
            control_P_Colormap=torch.zeros(3,colormapLength).cuda()#创建新的colormap张量，用于存储生成的colormap
            #print("控制点颜色条形状为",control_P_Colormap.shape)#shape(3,256)
            geneColormap=torch.zeros(batch_size,3,colormapLength).cuda()#创建新的colormap张量，用于存储生成的colormap
            #到这里完成三次样条插值
            
            #三次b样条拟合
            M=torch.tensor([[1,4,1,0],[-3,0,3,0],[3,-6,3,0],[-1,3,-3,1]])
            M=M.type(torch.float32)
            M=M/6
            M=nn.Parameter(M, requires_grad=False)#创建M矩阵，不可优化shape(1，4，4)
        
            #print(tMatrix)
            PMatrix=torch.zeros(batch_size,4,3*curveNumber)  #每一列生成一段曲线创建P矩阵shape(1,4,21)
            for icurve in range(curveNumber):  #7
                P0=predict_colormap_image[:,:,icurve]  #p0为一维向量，存取模型输出colormap的数据
                P1=predict_colormap_image[:,:,icurve+1]
                P2=predict_colormap_image[:,:,icurve+2]
                P3=predict_colormap_image[:,:,icurve+3]
                ###print(P0.size())
                PMatrix[:,0,(3*icurve):(3*icurve+3)]=P0[:,:]
                PMatrix[:,1,(3*icurve):(3*icurve+3)]=P1[:,:]
                PMatrix[:,2,(3*icurve):(3*icurve+3)]=P2[:,:]
                PMatrix[:,3,(3*icurve):(3*icurve+3)]=P3[:,:]
                #print(3*icurve,3*icurve+3)
            #到这里完成PMatric矩阵，包含10个控制点的信息。
            for icurve in range(curveNumber):
                segmenticontrolpoints=PMatrix[:,:,(3*icurve):(3*icurve+3)]  #[batch,4,3]
                #print(segmenticontrolpoints)
                segmenticontrolpoints=segmenticontrolpoints.permute(0,2,1)#[b,3,4]，将原scp转置了
                segmenticontrolpoints=segmenticontrolpoints.reshape(1,-1,4)
                segmenticontrolpoints=segmenticontrolpoints.permute(0,2,1)#[b,4,3],转置回来
                segmenticontrolpoints=segmenticontrolpoints.squeeze()#消除大小为1的维度
                corresColorNum=ctrColorNum#每个曲线段的颜色点的个数
                endIndex=(icurve+1)*(ctrColorNum)#这段曲线在colormap结束的索引位置
                endnumber=1
                tstepdivide=corresColorNum
                if icurve==(curveNumber-1):
                    corresColorNum=colormapLength-ctrColorNum*icurve
                    endIndex=colormapLength
                    endnumber=1.01
                    tstepdivide=corresColorNum-1
                #print(corresColorNum)
                tstep=1/(tstepdivide)
                tarray=torch.arange(0,endnumber,tstep)#生成tarray一维向量
                #print(tarray)
                tMatrix=torch.zeros(corresColorNum,4)
                ###print('tMatric矩阵的形状是',tMatrix.shape)
                tMatrix[:,0]=1
                tMatrix[:,1]=tarray
                tMatrix[:,2]=tarray*tarray
                tMatrix[:,3]=tarray*tarray*tarray
                tMatrix=nn.Parameter(tMatrix, requires_grad=False) #[30,4]
                #生成tMatric矩阵
                curCurveColorPoints=torch.mm(M,segmenticontrolpoints)  # [1,3]
                curCurveColorPoints=torch.mm(tMatrix,curCurveColorPoints) #curCurveColorPoints = tMatrix * M * segmenticontrolpoint
                #print(curCurveColorPoints)
                curCurveColorPoints=curCurveColorPoints.permute(1,0)  #[3*batchsize,30]
                curCurveColorPoints=curCurveColorPoints.unsqueeze(0)
                curCurveColorPoints=curCurveColorPoints.reshape(batch_size,3,-1)
                geneColormap[:,:,(icurve*ctrColorNum):endIndex]=curCurveColorPoints
                #到这里完成geneColormap的恢复

            # geneColormap = cubic_genecolormap##
            # geneColormap.requires_grad_()
            h=predict_data_image.size(2)
            w=predict_data_image.size(3)
            predict_data_image=predict_data_image.view(batch_size,1,h*w)
            maxvalue=torch.max(predict_data_image,dim=2).values
            minvalue=torch.min(predict_data_image,dim=2).values
            maxvalue=maxvalue.view(batch_size,1,1,1)
            ###print('maxvalue的形状是',maxvalue.shape)


            minvalue=minvalue.view(batch_size,1,1,1)
            predict_data_image=predict_data_image.view(batch_size,1,h,w)
            predict_data_image=(predict_data_image-minvalue)/(maxvalue-minvalue)

            if epoch == 0:
                first_colormap = geneColormap
                first_colormap = first_colormap.cuda().detach()  
                first_data = predict_data_image
                first_data = first_data.cuda().detach()
            
            recon_image=torch.ones(batch_size,3,1,predict_data_image.size(2)*predict_data_image.size(3)).cuda()#创建recon_image张量矩阵,保存创建图片
            recon_index=predict_data_image*255
            recon_index=torch.round(recon_index).type(torch.int32)#将数据值四舍五入，并转为整型
            recon_index=recon_index.view(batch_size,1,1,-1).type(torch.int64)
            ###print("recon_image的形状为",recon_image.shape)#shape(1,3,1,65536)
            ###print("recon_index的形状为",recon_index.shape)
            for ib in range(batch_size):
                recon_image[ib,:,0,:]=geneColormap[ib,:,recon_index[ib,0,0,:]]
            recon_image=recon_image.view(batch_size,3,256,256)
            
            #recon_loss=cal_loss(recon_image,modelinputImage_rgb)#与rgb做loss，train里也是和rgbtesor做los
            recon_loss=cal_loss(recon_image,modelinputImage)#源代码部分
            
            #颜色有序性损失
            colororder_loss=cal_colorOrderLoss(geneColormap)
            if epoch != 0:
                color_loss = cal_loss(geneColormap,first_colormap)
                data_loss = cal_loss(predict_data_image,first_data)
                totalLoss=recon_loss+colororder_loss+color_loss+data_loss 
                #print(epoch+"     "+"颜色损失:"+str(color_loss)+"     数据损失:"+str(data_loss))
            else:
                totalLoss=recon_loss+colororder_loss                       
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
    
                image_color=geneColormap
                image_color=image_color.unsqueeze(2)
                image_color=image_color.repeat(1,1,30,1)
                #print(image_color.size())
                predict_data_image=predict_data_image[0,:,:,:]
                geneColormap=geneColormap[0,:,:]
                #fin_colormap = image_color.detach()
                #fin_rec = recon_image.detach()
                # image_color = lab_to_rgb(fin_colormap)
                # recon_image = lab_to_rgb(fin_rec)
                image_color=image_color[0,:,:,:]#shape(3,30,256)
                recon_image=recon_image[0,:,:,:]#shape(3,256,256)
                image_color = lab_to_rgb(image_color)
                recon_image = lab_to_rgb(recon_image)
                #print("colormap的属性",image_color.shape,type(image_color))
                #print("重构图片的属性",recon_image.shape,type(recon_image))
                #print(image_color)
                #print(recon_image)
                saveImage(predict_data_image,'./lab_1/test-dataimage-'+imagename[0]+".png")
                saveImage(image_color,'./lab_1/test-colorimage-'+imagename[0]+str(epoch)+".png")
                saveImage(recon_image,'./lab_1/test-reconimage-'+imagename[0]+".png")
                # print("图片生成成功")
                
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

                print("重建图像-mse-psnr-ssim:")
                metricFile.write("重建图像:"+'\n')
                reconmse,reconpsnr=psnr(numpy_inputImage,numpy_recon_image,1)
                # reconssim=ssim(numpy_inputImage,numpy_recon_image)
                #print(reconmse,reconpsnr,reconssim)
                totalreconmse=totalreconmse+reconmse
                totalreconpsnr=totalreconpsnr+reconpsnr
                # totalreconssim=totalreconssim+reconssim
                metricFile.write('\n')

        
       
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
