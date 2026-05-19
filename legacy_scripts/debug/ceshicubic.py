import os
import torch
from PIL import Image
from utils import saveImage,ColorOrderLoss,rgb_to_lab,rgb_to_lab_colormap,lab_to_rgb,cubic_spline_interpolate,cubic_spline_on_colormap
colormap_folder = "gt_colormap"

image_files = [f for f in os.listdir(colormap_folder) if f.endswith(('.png'))]

for image_file in image_files:
    image_path = os.path.join(colormap_folder, image_file)

    image = Image.open(image_path)
    print("image_file",image_file)
    if image.mode != 'RGB':
        image = image.convert('RGB')
    colormap_tensor = torch.tensor(list(image.getdata()),dtype=torch.float64).view(30,256,3).permute(2,0,1)
    print("gt_colormap的信息",type(colormap_tensor),colormap_tensor.shape,colormap_tensor[:,0,255])

    cp = torch.zeros(3,10,dtype=torch.float64)

    for i in range(10):
        index = i*28
        if i == 9:
            index = 255
        cp[:,i] = colormap_tensor[:,0,index]
    cp = cp.to(torch.float64)
    cp = cp/255
    print("cp的信息",type(cp),cp.shape,cp)

    cubic_colormap = cubic_spline_on_colormap(cp)
    print("cubic_colormap的信息",type(cubic_colormap),cubic_colormap.shape)
    # saveImage(cubic_colormap,'./cubic_ceshi/'+image_file)
    recon_colormap = torch.zeros(3,30,256,dtype=torch.float64)
    for ii in range(30):
        recon_colormap[:,ii,:] = cubic_colormap
    saveImage(recon_colormap,'./cubic_ceshi/'+image_file)
    print(image_file,'插值完成')
print("结束")