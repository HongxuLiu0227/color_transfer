import yaml
import torch.utils.data as data
import os.path
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
import torch
import torch.nn as nn
from torchvision import utils as vutils
import numpy
import numpy as np
####
from skimage import color
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import numpy as np
import cv2
import matplotlib.pyplot as plt

from scipy.interpolate import CubicSpline
from torch.autograd import Function
def cubic_spline_interpolate(x, y, new_x):
    """
    使用三次样条插值进行插值计算
    :param x: 原始输入数据的 x 值，torch.tensor
    :param y: 原始输入数据的 y 值，torch.tensor
    :param new_x: 要插值的 x 值，torch.tensor
    :return: 插值结果，torch.tensor
    """
    device = torch.device('cuda:0')  # 确保所有计算在 GPU 上
    x, y, new_x = x.to(device), y.to(device), new_x.to(device)  # 将所有输入张量移动到 GPU

    n = len(x) - 1  # 数据点个数减去 1
    h = x[1:] - x[:-1]  # 间隔长度
    alpha = torch.zeros(n, device=device)  # 确保 alpha 张量在相同设备

    # 计算 alpha
    for i in range(1, n):
        alpha[i] = (3 / h[i]) * (y[i+1] - y[i]) - (3 / h[i-1]) * (y[i] - y[i-1])

    # 构造矩阵 A 和向量 b，求解方程 A * M = b
    A = torch.zeros((n, n), device=device)  # 确保 A 在相同设备
    b = torch.zeros(n, device=device)  # 确保 b 在相同设备

    # 设置边界条件
    A[0, 0] = 1
    A[n-1, n-1] = 1

    # 填充 A 矩阵
    for i in range(1, n-1):
        A[i, i-1] = h[i-1]
        A[i, i] = 2 * (h[i-1] + h[i])
        A[i, i+1] = h[i]

    # 计算 b 向量
    for i in range(1, n-1):
        b[i] = alpha[i]

    # 求解方程 A * M = b
    M = torch.linalg.solve(A, b)  # M 是二阶导数矩阵

    # 使用 M 值进行插值
    result = torch.zeros_like(new_x, device=device)  # 确保 result 在相同设备
    for i in range(n-1):  # 修正循环范围，避免 i = n-1 时超出索引
        mask = (new_x >= x[i]) & (new_x <= x[i+1])  # 确保 mask 在相同设备
        if torch.any(mask):
            dx = new_x[mask] - x[i]
            a = (M[i+1] - M[i]) / (6 * h[i])
            b = M[i] / 2
            c = (y[i+1] - y[i]) / h[i] - h[i] * (M[i+1] + 2 * M[i]) / 6
            d = y[i]
            result[mask] = a * dx**3 + b * dx**2 + c * dx + d

    # 处理最后一个区间
    if torch.any(new_x >= x[n-1]):
        mask = new_x >= x[n-1]
        dx = new_x[mask] - x[n-1]
        a = (M[n-1] - M[n-2]) / (6 * h[n-2])
        b = M[n-2] / 2
        c = (y[n-1] - y[n-2]) / h[n-2] - h[n-2] * (M[n-1] + 2 * M[n-2]) / 6
        d = y[n-1]
        result[mask] = a * dx**3 + b * dx**2 + c * dx + d

    return result


def cubic_spline_on_colormap(control_point_colormap, x_vals=256):
    """
    使用三次样条插值生成平滑的颜色映射
    :param control_point_colormap: 颜色映射控制点，shape=(3, 10)，torch.tensor
    :param x_vals: 插值后的分辨率，默认为 256
    :return: 插值后的颜色映射，shape=(3, 256)
    """
    cp_x = torch.tensor([0, 28, 56, 84, 112, 140, 168, 196, 224, 255], dtype=torch.float32)
    
    # 对每个颜色通道进行插值
    cp_r = control_point_colormap[0, :]
    cp_g = control_point_colormap[1, :]
    cp_b = control_point_colormap[2, :]
    
    new_x = torch.linspace(0, 255, x_vals)
    
    # 对三个通道分别进行三次样条插值
    r_interp = cubic_spline_interpolate(cp_x, cp_r, new_x)
    g_interp = cubic_spline_interpolate(cp_x, cp_g, new_x)
    b_interp = cubic_spline_interpolate(cp_x, cp_b, new_x)
    
    cubic_colormap = torch.stack([r_interp, g_interp, b_interp], dim=0)
    
    # 确保颜色值在 [0, 1] 范围内
    cubic_colormap = torch.clamp(cubic_colormap, 0, 1)
    
    return cubic_colormap

def cubic_spline_on_colormap_batch(control_point_colormap, x_vals=256):
    """
    使用三次样条插值生成平滑的颜色映射（批量处理版本）
    :param control_point_colormap: 颜色映射控制点，shape=(batch_size, 3, 10)，torch.tensor
    :param x_vals: 插值后的分辨率，默认为 256
    :return: 插值后的颜色映射，shape=(batch_size, 3, 256)
    """
    batch_size = control_point_colormap.size(0)
    cp_x = torch.tensor([0, 28, 56, 84, 112, 140, 168, 196, 224, 255], dtype=torch.float32, device=control_point_colormap.device)

    # 预先生成插值后的 x 轴
    new_x = torch.linspace(0, 255, x_vals, device=control_point_colormap.device)

    # 初始化一个张量来存放每个通道的插值结果
    cubic_colormap = torch.zeros(batch_size, 3, x_vals, device=control_point_colormap.device)

    # 对每个通道进行三次样条插值
    for channel in range(3):  # R, G, B
        cp_channel = control_point_colormap[:, channel, :]  # shape: (batch_size, 10)
        
        # 为每个样本分别进行三次样条插值
        cubic_colormap[:, channel, :] = cubic_spline_interpolate_batch(cp_x, cp_channel, new_x)
    
    # 确保颜色值在 [0, 1] 范围内
    cubic_colormap = torch.clamp(cubic_colormap, 0, 1)
    
    return cubic_colormap


def cubic_spline_interpolate_batch(x, y, new_x):
    """
    批量处理三次样条插值
    :param x: 原始输入数据的 x 值，shape=(n,), torch.tensor
    :param y: 原始输入数据的 y 值，shape=(batch_size, n), torch.tensor
    :param new_x: 要插值的 x 值，shape=(m,), torch.tensor
    :return: 插值结果，shape=(batch_size, m), torch.tensor
    """
    batch_size = y.size(0)
    n = len(x) - 1  # 数据点个数减去 1
    h = x[1:] - x[:-1]  # 间隔长度
    alpha = torch.zeros(n, device=x.device)  # alpha 用于计算 M

    # 计算 alpha
    for i in range(1, n):
        alpha[i] = (3 / h[i]) * (y[:, i+1] - y[:, i]) - (3 / h[i-1]) * (y[:, i] - y[:, i-1])

    # 构造矩阵 A 和向量 b，求解方程 A * M = b
    A = torch.zeros((n, n), device=x.device)  # A 矩阵
    b = torch.zeros(n, device=x.device)  # b 向量

    # 设置边界条件
    A[0, 0] = 1
    A[n-1, n-1] = 1

    # 填充 A 矩阵
    for i in range(1, n-1):
        A[i, i-1] = h[i-1]
        A[i, i] = 2 * (h[i-1] + h[i])
        A[i, i+1] = h[i]

    # 计算 b 向量
    for i in range(1, n-1):
        b[i] = alpha[i]

    # 求解方程 A * M = b
    M = torch.linalg.solve(A, b)  # M 是二阶导数矩阵

    # 批量插值
    result = torch.zeros(batch_size, new_x.size(0), device=x.device)
    for i in range(n-1):
        mask = (new_x >= x[i]) & (new_x <= x[i+1])  # 计算新的 x 是否在当前区间内
        if torch.any(mask):
            dx = new_x[mask] - x[i]
            a = (M[i+1] - M[i]) / (6 * h[i])
            b = M[i] / 2
            c = (y[:, i+1] - y[:, i]) / h[i] - h[i] * (M[i+1] + 2 * M[i]) / 6
            d = y[:, i]
            result[:, mask] = a.unsqueeze(0) * dx[mask]**3 + b.unsqueeze(0) * dx[mask]**2 + c.unsqueeze(0) * dx[mask] + d.unsqueeze(0)

    return result

def rgb_to_lab(rgb_tensor):#image,输入为四维tensor(b,c,h,w)
    # 获取输入张量的形状
    batch_size, channels, height, width = rgb_tensor.shape
    
    # 创建一个输出张量用于存储LAB空间的图像数据
    lab_tensor = torch.zeros_like(rgb_tensor, dtype=torch.float32)
    
    # 将 RGB Tensor 转换为 NumPy 数组以便于 OpenCV 处理
    # 注意：PyTorch Tensor 在 RGB 通道的顺序是 (C, H, W)，OpenCV 需要 (H, W, C) 格式
    rgb_tensor = rgb_tensor.permute(0, 2, 3, 1).cpu().numpy()  # 转换为 (batch_size, height, width, channels)
    
    # 归一化数据需要乘以255，转换回0-255的范围
    rgb_tensor = (rgb_tensor * 255).astype(np.uint8)
    
    # 遍历batch的每一个图像并转换为LAB色彩空间
    for i in range(batch_size):
        lab_image = cv2.cvtColor(rgb_tensor[i], cv2.COLOR_RGB2LAB)

        lab_image = lab_image.astype(np.float32)
        lab_image = lab_image / 255.0
        # lab_image[:, :, 0] = lab_image[:, :, 0] / 100.0  # L通道归一化到[0, 1]
        # lab_image[:, :, 1] = (lab_image[:, :, 1] + 128) / 255.0  # A通道归一化到[0, 1]
        # lab_image[:, :, 2] = (lab_image[:, :, 2] + 128) / 255.0  # B通道归一化到[0, 1]
        lab_tensor[i] = torch.tensor(lab_image).permute(2, 0, 1)  # 转换回 (C, H, W) 格式
    
    return lab_tensor

def rgb_to_lab_colormap(rgb_tensor):#colormap,输入为三维tensor(b,c,w)
    # 获取输入张量的形状
    #batch_size, channels, pixel_count = rgb_tensor.shape
    batch_size, channels, width = rgb_tensor.shape
    # 假设每张图像是 16x16，或者其它尺寸（根据具体情况调整）
    #height = width = int(np.sqrt(pixel_count))  # 假设每张图像的尺寸是平方的
                        
    # 创建一个输出张量用于存储LAB空间的图像数据
    lab_tensor = torch.zeros(batch_size, 3, width, dtype=torch.float32)
    rgb_tensor = rgb_tensor.detach()
    # 将 RGB Tensor 转换为 NumPy 数组以便于 OpenCV 处理
    rgb_tensor = rgb_tensor.permute(0, 2, 1)#.cup().numpy()  # 转换为 (batch_size, pixel_count, channels)
    rgb_tensor = rgb_tensor.unsqueeze(1).cpu().numpy()
    rgb_tensor = (rgb_tensor * 255).astype(np.uint8)

    # 将每个图像转换为 (height, width, 3) 格式，然后转换到 LAB
    for i in range(batch_size):
        #rgb_image = rgb_tensor[i].reshape((height, width, 3)).astype(np.uint8)
        rgb_image = rgb_tensor[i].astype(np.uint8)
        lab_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
        # 将转换后的 LAB 值重新放入张量中
        #lab_image = lab_image / 255.0
        lab_image = lab_image.astype(np.float32)
        # lab_image[:, :, 0] = lab_image[:, :, 0] / 100.0  # L通道归一化到[0, 1]
        # lab_image[:, :, 1] = (lab_image[:, :, 1] + 128) / 255.0  # A通道归一化到[0, 1]
        # lab_image[:, :, 2] = (lab_image[:, :, 2] + 128) / 255.0  # B通道归一化到[0, 1]
        lab_image = lab_image / 255.0
        colormap_tensor = torch.tensor(lab_image).permute(2, 0, 1)  # 转换回 (C, H, W) 格式
        #colormap_tensor = colormap_tensor.view(3,-1).type(torch.float32)
        h = colormap_tensor.size(1)
        # if h !=1:
        #     raise heightisnotzeroError("高度的维度不为0")
        colormap_tensor = colormap_tensor.squeeze(1)

        lab_tensor[i] = colormap_tensor
    
    return lab_tensor

def lab_to_rgb(lab_tensor):#img,输入为三位tensor(c,h,w)
    # 获取输入张量的形状
    channels, height, width = lab_tensor.shape
    
    # 创建一个输出张量用于存储RGB空间的图像数据
    rgb_tensor = torch.zeros_like(lab_tensor, dtype=torch.float32)
    
    # 将 LAB Tensor 转换为 NumPy 数组以便于 OpenCV 处理
    # 注意：PyTorch Tensor 在 LAB 通道的顺序是 (C, H, W)，OpenCV 需要 (H, W, C) 格式
    #lab_tensor = lab_tensor.permute(1,2,0).cpu().numpy()  # 转换为 (height, width, channels)
    lab_tensor = lab_tensor.permute(1,2,0).cpu().detach().numpy()  # 转换为 (height, width, channels)
    # 遍历batch的每一个图像并转换为RGB色彩空间
    lab_tensor = lab_tensor.astype(np.float32)
    # lab_tensor[:,:,0] = lab_tensor[:,:,0]*100
    # lab_tensor[:,:,1] = lab_tensor[:,:,1]*255 - 128
    # lab_tensor[:,:,2] = lab_tensor[:,:,2]*255 - 128
    lab_tensor = lab_tensor*255
    lab_tensor= lab_tensor.astype(np.uint8)
    # 使用OpenCV将LAB转换为RGB
    rgb_image = cv2.cvtColor(lab_tensor, cv2.COLOR_LAB2RGB)
    rgb_image = rgb_image.astype(np.float32)
    # 将RGB数据范围从0-255缩放回0-1
    rgb_image = rgb_image / 255.0
    # 转换回 (C, H, W) 格式
    rgb_tensor = torch.tensor(rgb_image).permute(2, 0, 1)
    
    return rgb_tensor



def get_config(config):
    with open(config, 'r', encoding='UTF-8') as stream:
        return yaml.safe_load(stream)

Image.MAX_IMAGE_PIXELS=1200000000
IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP',
]
    
def default_loader(path):#输入路径，返回图像类，图像类
    return Image.open(path).convert('RGB')

def is_image_file(filename):#判断文件是否为图片文件，是则返回ture
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)

def make_dataset(dir):#传入路径，返回该路径下的所有图片路径名列表
    images = []
    assert os.path.isdir(dir), '%s is not a valid directory' % dir

    for root, _, fnames in sorted(os.walk(dir)):
        for fname in fnames:
            if is_image_file(fname):
                path = os.path.join(root, fname)
                images.append(path)

    return images#返回所有图片的路径名列表，列表类型

class ImageFolder(data.Dataset):   
    #__init__函数在创建类的实例是自动调用，类似于c++中的构造函数，可以在此函数中初始化实例的属性，如圆的半径值
    #self：python中属于类的函数都要有self,self代表类的实例
    def __init__(self, root, transform=None, return_paths=True,
                 loader=default_loader):
        imgs = make_dataset(root)  #imgs是所有图片的路径和名称，列表类型
        if len(imgs) == 0:
            raise(RuntimeError("Found 0 images in: " + root + "\n"
                               "Supported image extensions are: " +
                               ",".join(IMG_EXTENSIONS)))
        print(root+" has:"+str(len(imgs))+" iamges")
        self.root = root
        self.imgs = imgs
        self.transform = transform
        self.return_paths = return_paths
        self.loader = loader
#类方法第一个参数必须为self
    def __getitem__(self, index):
        path = self.imgs[index]
        img = self.loader(path)
        #print("img-size:"+str(img.shape))
        #img=transformImage(img)
        #print(img)
        if self.transform is not None:
            img = self.transform(img)#新的img是张量
        if self.return_paths:
            return img, path
        else:
            return img

    def __len__(self):
        return len(self.imgs)
    
''' def get_data(data_path,batch_size):
    #transforms.ToTensor()将数据转换到0-1之间
    ##Normalize对像素值进行归一化，从0-1转化为-1到1，使得均值为0，标准差为1，这样可以加快模型收敛
    transform_list = [transforms.ToTensor()]  #,transforms.Normalize((0.5, 0.5, 0.5),(0.5, 0.5, 0.5))
    transform_list = [transforms.Resize([256,256])]+transform_list
    transform = transforms.Compose(transform_list)
    dataset=ImageFolder(data_path, transform=transform)
    loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=False, drop_last=True, num_workers=0)
    return loader '''

#自定义加载数据集
class GetLoader(torch.utils.data.Dataset):
    def __init__(self, image, txtdata,colormap):
        self.image=image
        self.txtdata=txtdata
        self.colormap=colormap
    def __getitem__(self, index):
        image,imagenamepath=self.image[index]
        
        imagepatharr=imagenamepath.split('/')
        imagenames=imagepatharr[4].split('.')
        
        imagenames2=imagenames[0].split('_')
        #print(imagenames2)
        data_key=imagenames2[0]
        colormap_key=  imagenames2[1] 
        #print(data_key)
        #print(colormap_key)
        #print(data_key)
        rtxtdata=self.txtdata[data_key]
        rcolormap=self.colormap[colormap_key]
        #print(rtxtdata)
        #print("txtdata:"+str(rtxtdata.size()))
        #print(rcolormap.size())
        return image,rtxtdata,rcolormap,imagenamepath
    def __len__(self):
        return len(self.image)
    
def load_data(data_path,batch_size):
    #
    #
    datapath=data_path+'train/grayimagedata/'   #灰度图数据#灰度图数据的路径
    txtDatafilenamesList={}#字典类型，用于存储图像数据
    transform_list = [transforms.ToTensor()]  #图像转换操作列表,将图片转为张量操作添加到transforms_list列表
    transform_list = [transforms.Resize([256,256])]+transform_list#将图片转变为256*256的格式，放入操作列表最前面
    transform = transforms.Compose(transform_list)#将操作合并并赋给transform（compose类合并操作1）
    dataset=ImageFolder(datapath, transform=transform)#将灰度图路径和操作列表传入imagefolder类，返回dataset（一个imagefolder类）里面包含了该灰度图路径下所有的图片列表
    dataNumber=len(dataset)#返回图片的个数
    for i in range(dataNumber):
        grayimagedata,datadir=dataset[i]
        
        datapatharrar=datadir.split('/')
        datanemepng=datapatharrar[4]
        datanames=datanemepng.split('.')
        dataname=datanames[0]
        grayimagedata=grayimagedata[0,:,:]
        grayimagedata=grayimagedata.unsqueeze(0)
        #print("grayimagedata-size:"+str(grayimagedata.size()))
        #print(dataname)
        if i == 0:
            print(dataname)
        txtDatafilenamesList[dataname]=grayimagedata#完成图片名到图片张量的映射
    #print(len(dataset))
    
    colormapfiles=os.listdir(data_path+'train/colormaps/')
    colormapList={}
    for i in colormapfiles:
        colormapsfileipath=data_path+'train/colormaps/'+i
        #colormapi=open(colormapsfileipath)
        c=numpy.loadtxt(colormapsfileipath)
        # print(c.shape)
        colornames=i.split('.')
        colornamekey=colornames[0]
        #print(colornamekey)
        colortensor=torch.from_numpy(c).float()
        colortensor=torch.t(colortensor)#生成colormap的张量
        #print(c)
        #print(colortensor)
        #print(colornamekey)
        colormapList[colornamekey]=colortensor#完成颜色名到颜色张量的映射
        # print(colortensor)
    #print(colormapList['summer'])
    imageset=ImageFolder(data_path+'train/colorimages/', transform=transform)#返回所有RGB-image图片列表（imagefolder类）
    # imagenum=len(imageset)
    # dataArr=[]
    # colormapArr=[]
    # for i in range(imagenum):
    #     images,imagepath=imageset[i]
    #     imagepatharr=imagepath.split('/')
    #     imagenames=imagepatharr[4].split('.')
    #     imagenames2=imagenames[0].split('_')
        
    #     data_key=imagenames2[0]+'_'+imagenames2[1]
    #     colormap_key=  imagenames2[2] 
    #     dataArr.append(txtDatafilenamesList[data_key])
    #     colormapArr.append(colormapList[colormap_key])
        
    #print("imageset-size:"+str(dataArr.size()))
    train_data=GetLoader(imageset,txtDatafilenamesList,colormapList)
    #train_data[0]
    loader = DataLoader(dataset=train_data, batch_size=batch_size, shuffle=False, drop_last=True, num_workers=0)
    return loader
    

class ColorOrderLoss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, colormapPoints):
        batch_size=colormapPoints.size(0)
        totalV=torch.zeros(batch_size).cuda()
        controlPointNum=colormapPoints.size(2)
        indexArray=torch.arange(0,controlPointNum,step=1).cuda()
        indexArray=nn.Parameter(indexArray, requires_grad=False)
        for col in range(controlPointNum):
            tmpColormap=colormapPoints[:,:,col]
            tmpColormap=tmpColormap.unsqueeze(2)
            tmpColormap=tmpColormap.repeat(1,1,controlPointNum)
            diffcolormap=tmpColormap-colormapPoints   
            #print("diffcolormap:",diffcolormap.size())
            #print("tmpColormap:",tmpColormap.size())
            #print("image_color:",image_color.size())

            #diffcolormap=torch.sqrt(torch.sum(diffcolormap**2,1))  #欧式距离
            diffcolormap=torch.sum(diffcolormap**2,1)
            #print("diffcolormap-size:",diffcolormap.size())
            #print("diffcolormap:",diffcolormap)
            #以上求出了当前col列与其它列之间的距离的平方

            indexdiff=(col-indexArray)**2
            indexdiff[col]=1
            
            #print("col-indexArray:",col-indexArray)
            #print("indexdiff:",indexdiff)
            diffcolormap=diffcolormap/indexdiff
            #print(diffcolormap)
            diffcolormap[:,col]=torch.max(diffcolormap,1).values
            #print(diffcolormap)
            minV=torch.min(diffcolormap,1).values
            #print("最小值：",minV)
            #break
        #print("最小值：",minV)
        colormapGlobalMin=torch.sum(minV)/batch_size
        #print("colormapGlobalMin:",colormapGlobalMin)
        return -colormapGlobalMin

def saveImage(image,path):#输入为三维张量
    image=image.clone().detach()
    image = image.to(torch.device('cpu'))
    vutils.save_image(image, path)
    
#将图片tensor
def transformImage(image):
    oriiamge=image
    N, C, H, W = image.shape[:4]
    image = image.view(N, C, -1)
    channel_mean = torch.zeros(3)
    channel_std = torch.zeros(3)
    channel_mean=image.mean(2).sum(0)  #计算每个通道的均值
    channel_std=image.std(2).sum(0)
    
    channel_mean=channel_mean/N
    channel_std=channel_std/N
    for i in range(C):
        oriiamge[:,i,:,:]=(oriiamge[:,i,:,:] - channel_mean[i]) / channel_std[i]
    return oriiamge


def calculatefunc(t):
    if (t > 0.008856):
        t=torch.pow(t,1/3.0)
        return t
    else:
        return 7.787 * t + 16 / 116.0;
def gamma(x):
    #x=x.type(torch.float32)
    if x>0.04045:
        x=(x+0.055)/1.055
        x=torch.pow(x,2.4)
        return x
    else:
        return x/12.92

    
def rgb2Lab(rgbColorValue):
    #Conversion Matrix
    # matrix = [[0.412453, 0.357580, 0.180423],
    #         [0.212671, 0.715160, 0.072169],
    #         [0.019334, 0.119193, 0.950227]]
    matrix=torch.Tensor(
        [[0.412453, 0.357580, 0.180423],
        [0.212671, 0.715160, 0.072169],
        [0.019334, 0.119193, 0.950227]]
    ).cuda()
    # RGB values lie between 0 to 1.0
    #rgb = [1.0, 0, 0] # RGB
    
    
    labcolors=torch.ones(rgbColorValue.size(0),rgbColorValue.size(1))
    colnumber=rgbColorValue.size(0)
    for i in range(colnumber):
        rgbColorValue[i,0]=gamma(rgbColorValue[i,0])
        rgbColorValue[i,1]=gamma(rgbColorValue[i,1])
        rgbColorValue[i,2]=gamma(rgbColorValue[i,2])
        singlergb=rgbColorValue[i,:]
        singlergb=singlergb.view(-1,1)
        #print(singlergb.size())
        cie=torch.mm(matrix,singlergb)
        #cie = np.dot(matrix, rgbColorValue);#得到XYZ空间
        cie[0] = cie[0] /0.950456;
        cie[2] = cie[2] /1.088754; 
        
        # Calculate the L
        #L = 116 * np.power(cie[1], 1/3.0) - 16.0 if cie[1] > 0.008856 else 903.3 * cie[1];
        tmpv=torch.pow(cie[1],1/3.0)
        L = 116 * tmpv - 16.0 if cie[1] > 0.008856 else 903.3 * cie[1];
        # L=116.0*calculatefunc(cie[1])-16.0
        # if L<0:
        #     L=0

        # Calculate the a 
        a = 500*(calculatefunc(cie[0]) - calculatefunc(cie[1]));

        # Calculate the b
        b = 200*(calculatefunc(cie[1]) - calculatefunc(cie[2]));

        #  Values lie between -128 < b <= 127, -128 < a <= 127, 0 <= L <= 100 
        labcolors[i,0]=L
        labcolors[i,1]=a
        labcolors[i,2]=b
    
    # print("rgbColorValue:"+str(rgbColorValue.size()))
    # print("matrix:"+str(matrix.size()))
    
    
    return labcolors


def gammalab2rgb(x):
    if x>0.0031308:
        x=1.055*torch.pow(x,1/2.4)-0.055
    else:
        x=x*12.92
    return x
def tmpfunc2(t):
    powt=torch.pow(t,3)
    if powt>0.008856:
        t=powt
    else:
        t=(t-(16/116))/7.787
    return t
def lab2rgb(labcolorvalue):
    matrix=torch.Tensor(
        [[3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252]]
    ).cuda()
    rgbcolors=torch.ones(labcolorvalue.size(0),labcolorvalue.size(1))
    colnumber=labcolorvalue.size(0)
    for i in range(colnumber):
        fy=(labcolorvalue[i,0]+16)/116
        fx=(labcolorvalue[i,1]/500) +fy
        fz=fy-labcolorvalue[i,2]/200
        x=tmpfunc2(fx)
        y=tmpfunc2(fy)
        z=tmpfunc2(fz)
        x=x*(0.950456)  
        z=z*1.088754
        xyzlist=torch.Tensor(
            [x,y,z]
        ).cuda()
        xyzlist=xyzlist.view(-1,1)
        ciergb=torch.mm(matrix,xyzlist)
        ciergb[0]=gammalab2rgb(ciergb[0])
        ciergb[1]=gammalab2rgb(ciergb[1])
        ciergb[2]=gammalab2rgb(ciergb[2])
        
        ciergb[0]=ciergb[0]*255+0.5
        if ciergb[0]>255:
            ciergb[0]=255
        ciergb[1]=ciergb[1]*255+0.5
        if ciergb[1]>255:
            ciergb[1]=255
        ciergb[2]=ciergb[2]*255+0.5
        if ciergb[2]>255:
            ciergb[2]=255
           
        
        rgbcolors[i,0]=ciergb[0]/255
        rgbcolors[i,1]=ciergb[1]/255
        rgbcolors[i,2]=ciergb[2]/255
    return rgbcolors