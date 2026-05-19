import numpy as np
import os.path
import torch
from torchvision import utils as vutils
from utils import saveImage

colormapfiles=os.listdir('./tmpcolor/')
for i in colormapfiles:
        #print(i)
        colorname=i.split('.')[0]
        print(colorname)
        #colormapi=open(colormapsfileipath)
        #c=np.loadtxt('./tmpcolor/'+i)
        
        f = open("./tmpcolor/"+i)
        colortxtLine=f.readline()
        f.close()
        colortxtLine=colortxtLine.split(" ")
        #print(len(colortxtLine))
        if len(colortxtLine)==1:
                c=np.loadtxt('./tmpcolor/'+i,delimiter = ",")
        else:
                c=np.loadtxt('./tmpcolor/'+i)
        
        colortensor=torch.from_numpy(c).float()
        colortensor=torch.t(colortensor)
        
        colortensor=colortensor.unsqueeze(1)
        colortensor=colortensor.repeat(1,20,1)
        print("颜色表size:"+str(colortensor.size()))  #[3,255]
        saveImage(colortensor,"./gcolors/"+str(colorname)+".png") 
        