import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import interp1d
import numpy as np
import os
from PIL import Image

# sample points
x = [3, 6, 3, 6, 3, 1]
y = [4, 7, 2, 1, 4, 3]
z = [4, 9, 7, 5, 9, 6]

# filename = 'L70520.png'
filename = 'ccc.png'
# filelist = os.listdir('./colormaps/')
num = 1
# for filename in filelist:
# fig = plt.figure()
# ax = fig.add_subplot(projection='3d')
colormap = Image.open(filename).convert('RGB')
colormap=np.array(colormap)  
colormap=colormap[0,:,:]
length = colormap.shape[0]
# print(colormap.shape)  # (512, 3)
with open('./111.txt', 'r') as file:
    lines = file.readlines()
new_lines = []
xx = []
yy = []
zz = []
for i in range(3):
    new_lines.append(lines[i].split(', '))
# for line in lines:
#     line = line.split(' ')
new_lines[0][-1] = new_lines[0][-1][:-2]
new_lines[1][-1] = new_lines[1][-1][:-2]
new_lines[2][-1] = new_lines[2][-1][:-2]
for line in new_lines:
    for item in line:
        item = float(item)
        
for i in range(3):
    if i==0:
        for item in new_lines[i]:
            xx.append(float(item)*255)
    elif i==1:
        for item in new_lines[i]:
            yy.append(float(item)*255)
    elif i==2:
        for item in new_lines[i]:
            zz.append(float(item)*255)
# print(xx)
# exit()
# xx = lines[0]    
# yy = lines[1]    
# zz = lines[2]    


x = np.zeros(length)
y = np.zeros(length)
z = np.zeros(length)
c = []
# controlpoint = np.load('controlpoint.npy')
# controlpoint = controlpoint*255
# print(controlpoint)
# xx = []
# yy = []
# zz = []

# for i in range(10):
#     xx.append(controlpoint[i][0])
#     yy.append(controlpoint[i][1])
#     zz.append(controlpoint[i][2])


for i in range(length):
    [x[i], y[i], z[i]] = colormap[i]
    r = hex(int(x[i]))[2:]
    g = hex(int(y[i]))[2:]
    b = hex(int(z[i]))[2:]
    if len(r) == 1:
        r = '0' + r
    if len(g) == 1:
        r = '0' + r
    if len(b) == 1:
        r = '0' + r
    
    c.append(('#' + r + g + b).upper())

x= x.tolist()
y= y.tolist()
z= z.tolist()


# 首尾相连
# for i in (x, y, z):
#     i.append(i[0])

# print(x)


def interp_helper(values, num=50, kind='quadratic'):
    interp_i = np.linspace(min(values), max(values), num)
    return interp1d(np.linspace(min(values), max(values), len(values)), values, kind=kind)(interp_i)

point_num = 40
x_new, y_new, z_new = (interp_helper(i, point_num) for i in (x, y, z))


fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

zmax = np.array(z_new).max()
zmin = np.array(z_new).min()
# print('888888888888888888888888888888888888888888888888888888888888888888888888888888888888888888888888888888')
print(len(z_new) - 1)

# for i in range(11):


for i in range(len(z_new) - 1):
    # ax.plot(x_new[i:i + 2], y_new[i:i + 2], z_new[i:i + 2],
    #         color=plt.cm.jet(int((np.array(z_new[i:i + 2]).mean() - zmin) * 255 / (zmax - zmin))))
    ax.plot(x_new[i:i + 2], y_new[i:i + 2], z_new[i:i + 2],
            color=c[int(i/(point_num/192))],linewidth=3)

print(xx)
for i in range(0,10):
    ax.plot(xx[i:i+2], yy[i:i+2], zz[i:i+2],c='black', linewidth=1, marker='o',markeredgecolor='black', markerfacecolor ='r')

plt.savefig('./pic_tmp/'+filename.split('.')[0]+'.pdf', dpi=300)

plt.show()
