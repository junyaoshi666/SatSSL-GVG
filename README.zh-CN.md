# SatSSL + GVG · 基于卫星时序的作物生长监测

[English](README.md) · [权重下载](README.md#pretrained-encoders) · [输入规范](MODEL_CARD.md#satellite-inputs) · [预训练方法](PRETRAINING.md)

给定一个地块及其目标日期，模型从不规则的 Sentinel-1/2 观测中提取 **256 维卫星表征**。预训练时，SatSSL 预测被掩蔽的观测事件状态，GVG 进一步利用农户照片之间的视觉关系。推理时只需卫星观测。

![模型框架](figures/framework.png)

## 快速使用

下载后可对照[权重清单](weights/manifest.json)和[校验值](weights/SHA256SUMS)核对两个编码器。合成示例可验证编码器和预训练流程。复算论文的田间精度还需要研究观测、数据划分及相应读出器。

下载包含 `weights/` 的完整仓库，在根目录运行以下命令。建议使用 Python 3.12 和独立环境。

```bash
python -m pip install -r requirements.txt
python encode.py --variant satssl_gvg --seed 42
python encode.py --variant satssl --seed 42
python -m unittest discover -s tests -v
python make_example.py demo
python encode.py --input demo/history.npz --output demo/features.npy --variant satssl_gvg --seed 42
```

默认示例使用合成数据。`demo/features.npy` 的一行代表一个地块在某个目标日期的表征。估计具体性状时，用对应田间测量独立拟合读出器。基线使用 `satssl`，引导模型使用 `satssl_gvg`。仓库各提供一份种子 42 的编码器权重，便于在相同种子下对比。论文和下图报告三个种子（42、43、44）的平均表现，单份编码器搭配新拟合的读出器会得到不同结果。

## 研究结果

2025 年湖北 10 个研究区共有 170 块调查田。使用 120 块训练田中的 6 块拟合随机森林读出器，SatSSL+GVG 在测试集上的七项性状 Macro R² 为 **0.574**，SatSSL 为 0.444，直接特征对齐为 0.501。每个随机种子的 Macro R² 为各性状 R² 的等权平均值，图表报告三个种子的均值。

![七项性状的标签效率](figures/label_efficiency.png)

2025 年模型直接迁移到 2026 年，六项共同性状的 Macro R² 为 **0.518**。利用新一季实测数据拟合新读出器后，同一冻结编码器还能用于估计株高和叶、茎、穗鲜重。

![湖北水稻四项性状的多期估计](figures/regional_estimates.png)

图中依次为 2025 年不同日期的发育阶段、地上生物量、叶面积指数和叶片氮浓度估计。水稻分布掩膜仅限定制图范围。

## 预训练与数据

`python train.py --variant satssl_gvg` 可用合成数据执行一次预训练更新。运行 `python -m unittest discover -s tests -v` 检查模型、输入、损失和导出。训练流程与输入样例见[预训练文档](PRETRAINING.md)。仅在从原始照片提取视觉特征时需要额外安装 `timm`，并按[上游许可](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/blob/main/LICENSE.md)单独获取 DINOv3 权重。卫星推理和合成示例无需这些依赖。

公开内容包括卫星编码器权重、预训练与表征提取代码和合成样例。完整研究数据受项目管理要求限制，允许共享的实测数据与实验结果可向论文通讯作者提出合理请求获取。
