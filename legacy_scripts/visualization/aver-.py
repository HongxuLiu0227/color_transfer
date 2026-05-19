from PIL import Image
import os 
import numpy as np

filelist = os.listdir('./need_aver/')
output_path = './tmp/'

for filename in filelist:
    # print(filename)
    colormap = Image.open('./need_aver/'+filename).convert('RGB')
    colormap=np.array(colormap)  # 20x512x3
    for i in range(256):
        # print(colormap[:, i, :].shape)  # 20x3
        col = np.mat(colormap[:, i, :])
        aver = np.around(np.mean(col, 0), 0).astype(int)
        # print(np.around(np.mean(col, 0), 0).astype(int))
        for j in range(20):
            colormap[j, i, :] = aver
        # print(colormap[:, i, :])
        
    image = Image.fromarray(colormap)
    image.save(output_path + filename)
    print('saving: '+ filename)
    # exit()
    # colormap=colormap[0,:,:]
    # length = colormap.shape[0]

