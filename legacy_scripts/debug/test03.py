from PIL import Image
import os.path
import numpy as np

def gray2color(gray_array, color_map):
    
    rows, cols = gray_array.shape
    color_array = np.zeros((rows, cols, 3), np.uint8)
 
    for i in range(0, rows):
        for j in range(0, cols):
            color_array[i, j] = color_map[gray_array[i, j]]
 
    return color_array


def test_gray2color(gray_image, jet_map):
 
    gray_array = np.array(gray_image)
    
    color_jet = gray2color(gray_array, jet_map)
 
    return color_jet

gray_image_filenames = os.listdir('./dataset/test/grayimagedata/')
colormap_filenames = os.listdir('./dataset/test/colormaps/')

for gray_image_filename in gray_image_filenames:
    for colormap_filename in colormap_filenames:
        gray_image = Image.open('./dataset/test/grayimagedata/' + gray_image_filename).convert('L')
        colormap = Image.open('./dataset/test/colormaps/' + colormap_filename).convert('RGB')
        
        
        colormap=np.array(colormap)  
        colormap=colormap[0,:,:]  #[256,3]
        rec = test_gray2color(gray_image, colormap)
        im = Image.fromarray(rec, 'RGB')
        
        im.save("./test02-output/"+gray_image_filename.split('.')[0] + '_' + colormap_filename.split('.')[0] + '.png')
        print('saving： ' + "./test02-output/"+gray_image_filename.split('.')[0] + '_' + colormap_filename.split('.')[0] + '.png')
        # exit()