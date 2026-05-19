# ColorItUp 连续颜色映射恢复

本项目是论文代码与实验材料整理版本，用于从一张没有图例的二维标量场可视化图像中，恢复连续 colormap 以及对应的底层标量数据。

方法整体采用“解耦与重建”的思路：

1. 对输入可视化图像进行编码。
2. 从隐空间分别解码出标量数据图和 colormap 控制点。
3. 由控制点生成平滑连续的 colormap。
4. 使用可微 colormapping 重建原始可视化图像。
5. 通过数据损失、颜色损失、重建损失和颜色有序性损失共同优化模型。

## 主要文件

- `network.py`：PyTorch 网络结构，包含图像编码器、数据解码分支和颜色解码分支。
- `utils.py`：旧版数据读取、颜色空间转换、colormap 插值、颜色有序性损失和图像保存工具。
- `train.py`：原始训练脚本，保留用于对照和复现实验。
- `train_v2.py`：整理后的训练脚本，修复了设备不一致、输出目录、数据打乱、可微重建和日志记录等问题。
- `test.py`：较早的测试与自监督微调入口。
- `test_best.py`：原 best-model 推理与自监督微调脚本，保留用于对照。
- `test_v2.py`：整理后的测试脚本，主要沿用 `test_best.py` 的逻辑，但支持命令行参数、更清晰的冻结策略、可微重建、CSV 指标和自动保存输出。
- `config.yaml`：训练和路径配置。
- `requirements.txt`：项目依赖说明。

## 目录结构

- `input/`：真实可视化图像测试输入。
- `input_sy/`：合成可视化图像测试输入。
- `gt_colormap/`：用于评估的真实 colormap 图像。
- `experiments/`：消融实验、评估变体和框架迁移脚本。
- `legacy_scripts/`：早期开发中的预处理、可视化和调试工具。
- `dataset/`：合成训练数据的默认放置目录。完整训练集体积较大，不随 Git 仓库一起跟踪。
- `models/`：训练 checkpoint 和消融实验 checkpoint 的默认放置目录。
- `model_best/`：最佳模型 checkpoint 的默认放置目录。

## 推荐训练方式

推荐优先使用整理后的训练脚本：

```powershell
python train_v2.py --config config.yaml
```

常用参数示例：

```powershell
python train_v2.py --data-path dataset --output-path output_v2 --model-path models --batch-size 4 --device auto
```

`train_v2.py` 相比原始 `train.py` 的主要改进：

- 自动选择 CPU 或 CUDA 设备。
- 训练张量统一放到正确设备上，避免 CPU/GPU 混用。
- 使用可微 colormap 采样进行重建。
- 自动创建输出和模型目录。
- DataLoader 默认打乱数据。
- 训练日志保存为 CSV。

## 推荐测试方式

推荐优先使用整理后的测试脚本：

```powershell
python test_v2.py --input-dir input --output-dir output_v2 --fine-tune-steps 1000 --device auto
```

调试时可以只跑前几张图：

```powershell
python test_v2.py --input-dir input --output-dir output_v2_debug --fine-tune-steps 1 --limit 1 --device cpu
```

`test_v2.py` 默认只微调 `linearModel`，即 colormap 预测分支。这一策略对应 `test_best.py` 中冻结主干网络和数据解码器、只优化颜色分支的逻辑。

测试输出包括：

- `*_data.png`：预测的标量数据图。
- `*_colormap.png`：预测的连续 colormap。
- `*_recon.png`：由预测数据和 colormap 重建出的图像。
- `*_control_points.txt`：预测的 colormap 控制点。
- `metrics.csv`：每张图在微调过程中的 loss、MSE 和 PSNR。

## 实验脚本

实验脚本统一组织在 `experiments/` 下：

- `experiments/ablations/`：训练和测试消融实验脚本。
- `experiments/evaluation_variants/`：旧的推理和评估变体。
- `experiments/jittor/`：Jittor 框架实验版本。

运行这些实验脚本时，建议从项目根目录执行，以保证旧脚本中的相对路径仍然有效。

## 数据和模型权重

完整训练数据和模型权重体积较大，不随 Git 仓库一起跟踪。训练或完整推理前，请将相关文件放到默认目录，或通过命令行参数指定自定义路径：

- 训练数据：`dataset/`
- 训练 checkpoint：`models/`
- 最佳模型 checkpoint：`model_best/AutoEncoder_00050000.pt`

`test_v2.py` 默认读取：

```powershell
model_best/AutoEncoder_00050000.pt
```

也可以通过参数指定其他 checkpoint：

```powershell
python test_v2.py --checkpoint path/to/checkpoint.pt
```

## 旧脚本说明

`test.py` 和 `test_best.py` 仍然保留，主要用于追溯原始实验逻辑。新的论文代码整理和复现实验建议优先使用：

- 训练：`train_v2.py`
- 测试/推理：`test_v2.py`

`legacy_scripts/` 中的脚本主要来自早期预处理、可视化和调试流程。

## 推荐工作流

1. 使用 `train_v2.py` 训练模型。
2. 使用 `test_v2.py` 对输入图像进行自监督微调和推理。
3. 使用 `experiments/` 下的脚本进行消融实验和评估变体复现。
