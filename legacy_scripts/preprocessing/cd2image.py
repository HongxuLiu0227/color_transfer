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

gray_image_path = './test/gray01/'
colormap_path = './test/map01/'
output_path = './test/syn01/'
# gray_image = Image.open(gray_image_path).convert('L')
# colormap = Image.open(colormap_path).convert('RGB')


# colormap=np.array(colormap)  
# colormap=colormap[0,:,:]  #[256,3]
# rec = test_gray2color(gray_image, colormap)
# im = Image.fromarray(rec, 'RGB')

# im.save('gutou.png')
# print('saving： ' + gray_image_filename.split('.')[0] + '_' + colormap_filename.split('.')[0] + '.png')



gray_image_filenames = os.listdir(gray_image_path)
colormap_filenames = os.listdir(colormap_path)

for colormap_filename in colormap_filenames:
    for gray_image_filename in gray_image_filenames:
        
        # for colormap_filename in colormap_filenames:
        gray_image = Image.open(gray_image_path + gray_image_filename).convert('L')
        colormap = Image.open(colormap_path + colormap_filename).convert('RGB')
        
        
        colormap=np.array(colormap)  
        colormap=colormap[0,:,:]  #[256,3]
        rec = test_gray2color(gray_image, colormap)
        im = Image.fromarray(rec, 'RGB')
        
        im.save(output_path+gray_image_filename.split('.')[0] + '_' + colormap_filename.split('.')[0] + '.png')
        print('saving： ' + gray_image_filename.split('.')[0] + '_' + colormap_filename.split('.')[0] + '.png')
        # exit()