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
from skimage import color
from utils import saveImage,ColorOrderLoss,rgb_to_lab,rgb_to_lab_colormap,lab_to_rgb
import numpy as np
transform_list = [transforms.ToTensor()]  #,transforms.Normalize((0.5, 0.5, 0.5),(0.5, 0.5, 0.5))
transform_list = [transforms.Resize([30,256])]+transform_list
transform = transforms.Compose(transform_list)

# # 创建一个三维数组
# array = np.array([[[1,2],[3,4]],[[5,6],[7,8]],[[9,10],[11,12]]])
# array_2 = np.array([[[1,2,3],[4,5,6]],[[7,8,9],[10,11,12]]])
# #array = color.rgb2lab(array)
# array_2= torch.from_numpy(array_2)
# array_2 = array_2.permute(2,0,1)
# # 打印数组
# print("Three Dimensional Array:", array_2.shape)
# print(array_2)
input_file_name = './input_new/'
inputFiles=os.listdir(input_file_name)
print(input_file_name)
for i in inputFiles:
    imagename=i.split('/')
    imagename=imagename[0].split('.')
    #print(imagename[0])
    inputImage=Image.open(input_file_name+i).convert('RGB')
    print(inputImage.size)
    inputImage=transform(inputImage).unsqueeze(0)
    print(inputImage.shape)
    modelinputImage=torch.ones(1,3,inputImage.size(2),inputImage.size(3))#创建一个跟输入大小相同的全1张量
    modelinputImage[0,:,:,:]=inputImage#将图片张量赋值给新创建的张量
    modelinputImage=modelinputImage.cuda().detach()#
    print("原图rgb",modelinputImage)
    modelinputImage = rgb_to_lab(modelinputImage)
    lab_img = modelinputImage[0,:,:,:]

    rgb_img = lab_to_rgb(lab_img)
    print("lab2rgb张量",rgb_img)
    print("lab张量",lab_img)
    saveImage(lab_img,'./output_new/'+"lab"+imagename[0]+".png")
    print("finish1")
    saveImage(rgb_img,'./output_new/'+"rgb"+imagename[0]+".png" )
    print("finish2")
    saveImage(inputImage,'./output_new/'+"or"+imagename[0]+".png" )
    print("finish3")
    