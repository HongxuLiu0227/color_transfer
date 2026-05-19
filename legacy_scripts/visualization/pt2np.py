import torch
import numpy as np

x = torch.load('predicted_control_points.pt')
x = x.permute(0, 2, 1)
x = torch.squeeze(x)
print(x.shape)
x = x.cpu().detach().numpy()
np.save('sample_control_points', arr=x)
