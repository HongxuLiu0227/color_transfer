import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from collections import Counter

# 输入和输出文件夹
input_folder = "111"  # 你的输入文件夹
output_folder = "input_new"  # 你的输出文件夹
os.makedirs(output_folder, exist_ok=True)

# 颜色过滤阈值
white_thresh = 240  # 认为 RGB 三通道都大于 240 的是白色
black_thresh = 30   # 认为 RGB 三通道都小于 30 的是黑色

# 处理所有图片
for filename in os.listdir(input_folder):
    if filename.lower().endswith(('png', 'jpg', 'jpeg')):
        image_path = os.path.join(input_folder, filename)
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)  # 读取为 BGR
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 转换为 RGB

        # 获取图像尺寸
        h, w, _ = image.shape

        # 筛选有效颜色
        valid_pixels = []
        for i in range(h):
            for j in range(w):
                r, g, b = image[i, j]
                if not (r > white_thresh and g > white_thresh and b > white_thresh):  # 过滤白色
                    if not (r < black_thresh and g < black_thresh and b < black_thresh):  # 过滤黑色
                        valid_pixels.append((r, g, b))

        if not valid_pixels:
            continue  # 如果没有有效颜色，跳过该图片

        # 统计颜色比例
        color_counts = Counter(valid_pixels)
        total_valid_pixels = sum(color_counts.values())
        
        # 按比例排序颜色
        color_ratios = {color: count / total_valid_pixels for color, count in color_counts.items()}
        sorted_colors = sorted(color_ratios.items(), key=lambda x: x[1], reverse=True)

        # 生成新图片
        new_width, new_height = 256, 256
        bar_chart = np.ones((new_height, new_width, 3), dtype=np.uint8) * 255  # 创建白色背景

        # 计算每个柱子的宽度
        current_x = 0
        for (color, ratio) in sorted_colors:
            bar_width = int(ratio * new_width)
            if bar_width > 0:
                bar_chart[:, current_x:current_x + bar_width] = color
                current_x += bar_width
        print(current_x)
        chart = np.ones((new_height, current_x, 3), dtype=np.uint8) * 255  # 创建白色背景
        
        current_x = 0
        for (color, ratio) in sorted_colors:
            bar_width = int(ratio * new_width)
            if bar_width > 0:
                chart[:, current_x:current_x + bar_width] = color
                current_x += bar_width
        output_path = os.path.join(output_folder, f"processed_{filename}")
        cv2.imwrite(output_path, cv2.cvtColor(chart, cv2.COLOR_RGB2BGR))

        # 显示新生成的图片
        # plt.imshow(bar_chart)
        # plt.axis("off")
        # plt.show()
