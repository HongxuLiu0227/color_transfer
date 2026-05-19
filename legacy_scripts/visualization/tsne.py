import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import cv2
import os
from PIL import Image

imagesize=256
def get_data(Input_path,Label): 
    Image_names=os.listdir(Input_path) #获取目录下所有图片名称列表
    data=np.zeros((len(Image_names),imagesize*imagesize*3)) #初始化一个np.array数组用于存数据,自己图片是n维的就把3改成n即可
    label=np.zeros((len(Image_names),1)) #初始化一个np.array数组用于存数据
 
    #为当前文件下所有图片分配自定义标签Label
    for k in range(len(Image_names)):
        label[k][0]=Label
        
    for i in range(len(Image_names)):
        image_path=os.path.join(Input_path,Image_names[i])
        loadimage=Image.open(image_path).convert("RGB").resize((256,256))
        loadimage=np.array(loadimage)
        #print(loadimage.shape)
        img = loadimage.flatten() #(3*size*size,)
        #print(img.shape)
        data[i]=img
    return data, label

data,label=get_data("./dataset/test/grayimagedata",1)
print(data.shape)
#X = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 1]])


Result_embedded = TSNE(n_components=2, init='pca', perplexity=30).fit_transform(data)   #random
print(Result_embedded.shape)
print(Result_embedded)
x=Result_embedded[:,0]
y=Result_embedded[:,1]

#plt.scatter(x, y, c=colors[1], edgecolors='r')
#plt.show()
#plt.savefig('./output/tSNE_radar.jpg')