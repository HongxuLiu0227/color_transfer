from jittor import nn, optim, Module
import jittor as jt
import numpy as np
import os, sys
from utils import get_config, load_data, saveImage, transformImage, rgb2Lab, lab2rgb, ColorOrderLoss, rgb_to_lab, rgb_to_lab_colormap, plot_losses
from network import AntoEncoder

# 读取配置
config = get_config("config.yaml")
max_iter = config['max_iter']
batch_size = config['batch_size']
data_path = config['data_path']
outputPath = config['output_path']
save_iter = config['save_iter']
model_path = config['model_path']
save_Model = config['save_model']
beta1 = config['beta1']
beta2 = config['beta2']

# 设置 Jittor 使用 GPU（若可用）
jt.flags.use_cuda = 1

# 初始化模型并转到 GPU
autoencoder = AntoEncoder(config)
autoencoder = autoencoder.cuda()
train_data = load_data(data_path, batch_size)  # 获取训练图片

# 初始化变量与优化器
iterations = 0
data_step_size = config['data_step_size']
color_step_size = config['color_step_size']
recon_step_size = config['recon_step_size']
cal_loss = nn.MSELoss()  # 均方误差损失
colorOrderLoss = ColorOrderLoss()

Optimizer = optim.Adam(autoencoder.parameters(), lr=1e-3, betas=(beta1, beta2))
scheduler = optim.lr_scheduler.StepLR(Optimizer, recon_step_size, gamma=0.1, last_epoch=-1)

# 用于记录损失值
datalossValue = []
colorlossValue = []
reconlossValue = []
totallossValue = []

while True:
    for it, (image, txtdata, colormaps, imagepath) in enumerate(train_data):
        iterations += 1

        # 预处理：将 RGB 图片和色彩图转换到 Lab 空间
        input_lab = rgb_to_lab(image)
        input_colormap_lab = rgb_to_lab_colormap(colormaps)

        # 将数据移动到 GPU 并 detach
        image = image.cuda().detach()         # RGB 图片 tensor, shape ([batch, 3, 256, 256])
        txtdata = txtdata.cuda().detach()       # 灰度图 tensor, shape ([batch, 1, 256, 256])
        colormaps = colormaps.cuda().detach()   # 色彩图 tensor, shape ([batch, 3, 256])
        input_lab = input_lab.cuda().detach()
        input_colormap_lab = input_colormap_lab.cuda().detach()

        # 模型前向传播
        image_data, image_color = autoencoder(input_lab)  # image_color: shape ([batch, 3, 10])

        # 生成控制点并构造生成色彩图
        colormapLength = colormaps.shape[2]
        curveNumber = 7  # 曲线段数量
        ctrColorNum = int(colormapLength / curveNumber + 1)
        geneColormap = jt.zeros((batch_size, 3, colormapLength)).cuda()

        # 定义 B 样条矩阵
        M = jt.array([[1, 4, 1, 0],
                      [-3, 0, 3, 0],
                      [3, -6, 3, 0],
                      [-1, 3, -3, 1]], dtype=jt.float32) / 6
        M = jt.Var(M, requires_grad=False)

        PMatrix = jt.zeros((batch_size, 4, 3 * curveNumber))
        for icurve in range(curveNumber):
            P0 = image_color[:, :, icurve]
            P1 = image_color[:, :, icurve + 1]
            P2 = image_color[:, :, icurve + 2]
            P3 = image_color[:, :, icurve + 3]
            PMatrix[:, 0, icurve * 3:(icurve * 3 + 3)] = P0
            PMatrix[:, 1, icurve * 3:(icurve * 3 + 3)] = P1
            PMatrix[:, 2, icurve * 3:(icurve * 3 + 3)] = P2
            PMatrix[:, 3, icurve * 3:(icurve * 3 + 3)] = P3

        for icurve in range(curveNumber):
            segmenticontrolpoints = PMatrix[:, :, icurve * 3:(icurve * 3 + 3)]
            segmenticontrolpoints = segmenticontrolpoints.permute(0, 2, 1)
            segmenticontrolpoints = segmenticontrolpoints.reshape(1, -1, 4)
            segmenticontrolpoints = segmenticontrolpoints.permute(0, 2, 1).squeeze()
            corresColorNum = ctrColorNum
            endIndex = (icurve + 1) * ctrColorNum
            endnumber = 1
            tstepdivide = corresColorNum
            if icurve == (curveNumber - 1):
                corresColorNum = colormapLength - ctrColorNum * icurve
                endIndex = colormapLength
                endnumber = 1.01
                tstepdivide = corresColorNum - 1
            tstep = 1 / tstepdivide
            tarray = jt.arange(0, endnumber, tstep)
            tMatrix = jt.zeros((corresColorNum, 4))
            tMatrix[:, 0] = 1
            tMatrix[:, 1] = tarray
            tMatrix[:, 2] = tarray * tarray
            tMatrix[:, 3] = tarray * tarray * tarray
            tMatrix = jt.Var(tMatrix, requires_grad=False)
            curCurveColorPoints = jt.matmul(M, segmenticontrolpoints)
            curCurveColorPoints = jt.matmul(tMatrix, curCurveColorPoints)
            curCurveColorPoints = curCurveColorPoints.permute(1, 0).unsqueeze(0)
            curCurveColorPoints = curCurveColorPoints.reshape(batch_size, 3, -1)
            geneColormap[:, :, icurve * ctrColorNum:endIndex] = curCurveColorPoints

        # 颜色有序性损失
        colororder_loss = colorOrderLoss(geneColormap)

        # 数据损失：对 image_data 归一化后与 txtdata 比较
        bs, _, graydatah, graydataw = image_data.shape
        image_data = image_data.view(bs, 1, graydatah * graydataw)
        maxvalue = image_data.max(dim=2)[0].view(bs, 1, 1, 1)
        minvalue = image_data.min(dim=2)[0].view(bs, 1, 1, 1)
        image_data = image_data.view(bs, 1, graydatah, graydataw)
        image_data = (image_data - minvalue) / (maxvalue - minvalue)
        dataloss = cal_loss(image_data, txtdata)

        # 颜色损失：生成的色彩图与输入色彩图（Lab）之间的差异
        colorloss = cal_loss(geneColormap, input_colormap_lab)
        datalossValue.append(float(dataloss.item()))
        colorlossValue.append(float(colorloss.item()))

        # 重建过程：根据 image_data 重建 Lab 图
        recon_image = jt.ones((batch_size, 3, 1, graydatah * graydataw)).cuda()
        recon_index = jt.round(image_data * 255).int()
        recon_index = recon_index.view(batch_size, 1, 1, -1)
        for i in range(batch_size):
            recon_image[i, :, 0, :] = geneColormap[i, :, recon_index[i, 0, 0, :]]
        recon_image = recon_image.view(batch_size, 3, graydatah, graydataw)
        recon_loss = cal_loss(recon_image, input_lab)
        reconlossValue.append(float(recon_loss.item()))
        totalloss = recon_loss + dataloss + colorloss + colororder_loss
        totallossValue.append(float(totalloss.item()))

        print(f"迭代次数:{iterations}  总损失:{totalloss.item()}  数据损失:{dataloss.item()}  颜色损失:{colorloss.item()}  重建损失:{recon_loss.item()}")

        # 反向传播及更新参数
        Optimizer.zero_grad()
        totalloss.backward()
        Optimizer.step()
        scheduler.step()

        # 定时保存图片与模型
        if iterations % save_iter == 0:
            image_color_display = geneColormap.view(geneColormap.shape[0], 3, -1).unsqueeze(2).repeat(1, 1, 30, 1)
            saveImage(image_data, os.path.join(outputPath, f"data_image-{iterations}.png"))
            saveImage(image_color_display, os.path.join(outputPath, f"cololr_image-{iterations}.png"))
            saveImage(recon_image, os.path.join(outputPath, f"recon_image-{iterations}.png"))

        if iterations % save_Model == 0:
            save_model_path = os.path.join(model_path, f'AutoEncoder_{iterations:08d}.pt')
            jt.save(autoencoder.state_dict(), save_model_path)

        if iterations % 1000 == 0:
            np.savetxt("./output/reconloss.txt", np.array(reconlossValue), fmt='%f', delimiter=',')
            np.savetxt("./output/dataloss.txt", np.array(datalossValue), fmt='%f', delimiter=',')
            np.savetxt("./output/colorloss.txt", np.array(colorlossValue), fmt='%f', delimiter=',')
            np.savetxt("./output/totalloss.txt", np.array(totallossValue), fmt='%f', delimiter=',')

        if iterations >= max_iter:
            sys.exit('Finish training')
