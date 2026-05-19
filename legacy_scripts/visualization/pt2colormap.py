import torch
import numpy as np
from PIL import Image

points = torch.load('./predicted_control_points.pt')
print(points.shape)  # (1,3,10)


points = points[0].permute(1, 0).cpu().detach().numpy()
fragment_length = int(256 / 8)
colormap = np.zeros((30, 256, 3))
for i in range(8):
    if i != 7:
        colormap[:, fragment_length*i:fragment_length*(i+1)] = points[i+1]
    else:
        colormap[:, fragment_length*i:] = points[i+1]

print(colormap.max())
im = Image.fromarray((colormap*255).astype(np.uint8), 'RGB')
im.save('./co.png')
print(colormap.shape)  # (1,3,10)

