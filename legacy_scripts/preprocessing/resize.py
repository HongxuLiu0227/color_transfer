from PIL import Image
import os  

filelist = os.listdir('./wensong/ours/rgb-image/')
output = './wensong/ours/rgb-image-resize/'
for filename in filelist:
    colormap = Image.open('./wensong/ours/rgb-image/'+filename).convert('RGB')
    image = colormap.resize((512, 256))
    image.save(output+filename)
    
