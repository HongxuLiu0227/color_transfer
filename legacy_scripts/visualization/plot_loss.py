import numpy as np
import matplotlib.pyplot as plt

# 读取loss文件
dataloss = np.loadtxt("./output1/dataloss.txt", delimiter=',')
colorloss = np.loadtxt("./output1/colorloss.txt", delimiter=',')
reconloss = np.loadtxt("./output1/reconloss.txt", delimiter=',')
totalloss = np.loadtxt("./output1/totalloss.txt", delimiter=',')
orderloss = np.loadtxt("./output1/orderloss1.txt", delimiter=',')
# 生成x轴
iterations = range(1, len(dataloss) + 1)

# 绘制loss曲线
plt.figure(figsize=(10, 6))
# plt.plot(iterations, dataloss, label='Data Loss', color='blue',linestyle='-')
# plt.plot(iterations, colorloss, label='Color Loss', color='green',linestyle='-')
# plt.plot(iterations, reconloss, label='Reconstruction Loss', color='red',linestyle='-')
# plt.plot(iterations, totalloss, label='Total Loss', color='black')
plt.plot(iterations, orderloss, label='Order Loss', color='gray')

plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("Loss Curve")
plt.legend()
plt.grid()

# 保存loss曲线
plt.savefig("./output1/loss_curve.png", dpi=300)
plt.show()
