import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from PIL import Image

# 示例数据点
x = np.array([0, 28, 56, 84, 112, 140, 168, 196, 224, 255])
yr = np.array([255, 227, 210, 194, 166, 150, 130, 115, 97, 63])
yg = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
yb = np.array([255, 227, 210, 194, 166, 150, 130, 115, 97, 63])

# 创建三次样条插值对象
csr = CubicSpline(x, yr, bc_type='natural')  # 使用自然边界条件
csg = CubicSpline(x, yg, bc_type='natural')
csb = CubicSpline(x, yb, bc_type='natural')

# 在新的x值范围内进行插值
x_r = np.linspace(0, 255, 256)
y_r = csr(x_r)

x_g = np.linspace(0, 255, 256)
y_g = csg(x_g)

x_b = np.linspace(0, 255, 256)
y_b = csb(x_b)

# 通过复制创建图像
# 将y_r, y_g, y_b复制为(30, 256)的形状
r_channel = np.tile(y_r, (30, 1))  # 复制y_r，得到(30, 256)的矩阵
g_channel = np.tile(y_g, (30, 1))  # 复制y_g，得到(30, 256)的矩阵
b_channel = np.tile(y_b, (30, 1))  # 复制y_b，得到(30, 256)的矩阵

# 合并三个通道，创建一个(3, 30, 256)的数组
rgb_image = np.stack([r_channel, g_channel, b_channel], axis=0)

# 转换为图像格式并保存
# 转换为0-255范围的整数
rgb_image = np.clip(rgb_image, 0, 255).astype(np.uint8)

# 使用PIL保存图像
image = Image.fromarray(rgb_image.transpose(1, 2, 0))  # 转换为HWC格式
image.save('rgb_image.png')

# 显示图像
plt.imshow(rgb_image.transpose(1, 2, 0))  # 转换为HWC格式显示
plt.axis('off')  # 不显示坐标轴
plt.show()
