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
filename = 'C98.png'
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

x = np.zeros(length)
y = np.zeros(length)
z = np.zeros(length)
c = []
controlpoint = np.load('../visualization/sample_control_points.npy')
controlpoint = controlpoint*255
print(controlpoint)
xx = []
yy = []
zz = []
cc = []

for i in range(10):
    xx.append(controlpoint[i][0])
    yy.append(controlpoint[i][1])
    zz.append(controlpoint[i][2])
    r = hex(int(controlpoint[i][0]))[2:]
    g = hex(int(controlpoint[i][1]))[2:]
    b = hex(int(controlpoint[i][2]))[2:]
    if len(r) == 1:
        r = '0' + r
    if len(g) == 1:
        r = '0' + r
    if len(b) == 1:
        r = '0' + r
    cc.append(('#' + r + g + b).upper())
    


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
ax.set_xlabel('red')
ax.set_ylabel('green')
ax.set_zlabel('blue')

zmax = np.array(z_new).max()
zmin = np.array(z_new).min()
# print('888888888888888888888888888888888888888888888888888888888888888888888888888888888888888888888888888888')
print(len(z_new) - 1)

# for i in range(11):


for i in range(len(z_new) - 1):
    # ax.plot(x_new[i:i + 2], y_new[i:i + 2], z_new[i:i + 2],
    #         color=plt.cm.jet(int((np.array(z_new[i:i + 2]).mean() - zmin) * 255 / (zmax - zmin))))
    ax.plot(x_new[i:i + 2], y_new[i:i + 2], z_new[i:i + 2],
            color=c[int(i/(point_num/256))],linewidth=3)
for i in range(1,8):
    ax.plot(xx[i:i+2], yy[i:i+2], zz[i:i+2],c='black', linewidth=1, marker='o',markeredgecolor='black', markerfacecolor =cc[i+1])

plt.savefig('./pic_tmp/'+filename.split('.')[0]+'.pdf', dpi=300)

plt.show()
