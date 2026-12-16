# 人民币衣领图像局部差异分析

一个基于正常样本的图像异常检测原型。当前研究对象是 2015 年版 100 元人民币正面人像衣领特写。核心程序在 Python 中实现，另有使用 ONNX Runtime 的 Android 离线演示应用。

项目只有真币样本，**没有真实假币测试样本**。输出的异常分数和热图表示图像与已采集的正常参考之间的差异，不能作为真伪结论。

## 核心思路

```text
真币衣领 → 质量检查 → ORB / RANSAC 配准 → 冻结的 MobileNetV3-Small
         → 多尺度特征融合 → 随机采样 → 正常特征库

待测特写 → 相同预处理及特征提取 → 与参考库逐点最近邻比较
         → 局部差异图 → 99% 分位数 → 阈值判断
```

该方法借鉴 PatchCore 的局部特征库与最近邻思路。项目使用 MobileNetV3-Small 中两层的 72 维融合特征，每张训练图随机选 64 个位置，使用 1-NN 欧氏距离和 99% 分位数。编码器使用 ImageNet 预训练权重，人民币数据没有用于反向传播更新网络。核心集采样及论文中的图像分数重加权没有在此实现。

几何配准不可靠或图像质量不足时，程序不应把失败解释成异常检测结果。热图位于配准后的坐标系。

## 已有实验

首批数据为 30 张不同的真币，每张各有一张正面图与衣领特写。按实体划分后有 18 张训练、5 张验证、7 张测试特写。15 张训练特写配准通过并参与建库，得到 960 个参考向量。阈值由 5 张验证图计算。

| 独立真币测试 | 结果 |
| --- | --- |
| 可分析 | 7 / 7 |
| 未提示明显差异 | 6 / 7 |
| 真币误报 | 1 / 7 |

样本量很小，无法据此推断整体准确率或跨设备泛化能力。项目没有真实假币样本，无法报告假币召回率。受控的图像擦除和位移实验只说明对指定图像操作的响应，不代表假币检验。

## 目录

| 位置 | 内容 |
| --- | --- |
| `src/rmb/models.py` | 冻结特征提取、多尺度融合与分块最近邻 |
| `src/rmb/vision.py` | 图像质量检查、ORB 与 RANSAC 配准 |
| `src/rmb/experiments.py` | 模板选择、参考库、阈值校准、评估与 ONNX 导出 |
| `src/rmb/inference.py` | 单图分析与差异热图 |
| `src/rmb/data.py` | 样本清单、实体分组检查与图像读取 |
| `src/rmb/baseline.py` | GLCM 和梯度特征基线 |
| `tests/` | 核心流程测试 |
| `android/` | Android 原型与本地 ONNX 推理 |
| `docs/` | 实验细节和资源说明 |

## 安装与验证

需要 Python 3.11。以下示例在项目根目录运行，首次安装需要联网。PyTorch 可按机器环境从 [官方安装说明](https://pytorch.org/get-started/locally/)选择对应版本，CPU 环境也可运行。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python -m pytest -q
rmb --help
```

如果 PowerShell 不允许激活脚本，也可直接用 `.venv\Scripts\python.exe` 执行 Python 命令。

### 本机单图示例

本地整理副本中的 `local_assets/` 包含实际冻结版 Python 参考资源与一张示例特写，可以直接验证：

```powershell
rmb infer --image local_assets/samples/collar.jpg --version 2015 --region collar --model-dir local_assets/reference --output outputs/example.json --device cpu
```

结果 JSON 和热图写入 `outputs/`，两者默认不加入 Git。示例不要求重新训练或下载预训练权重。

**公开仓库的资源说明**：真实照片、照片生成的模板与参考向量保留在本地并被 Git 忽略。克隆公开仓库后，源代码和测试可用，但上述实拍单图示例需要自行提供经授权的参考资源及图片。需要自行采集数据时，可先运行 `rmb plan --help` 和 `rmb build-bank --help` 查看入口。请确保按实体分组，并将建库、验证和测试分开。

## Android 原型

使用 Android Studio 打开 `android/`。工程使用 Java 17、Android SDK 35 与 Gradle Wrapper，联网下载构建依赖。根目录下可用：

```powershell
cd android
.\gradlew.bat assembleDebug
```

本地整理副本已保留模型文件。它们位于 `android/app/src/main/assets/models/`，并被 Git 忽略。公开仓库克隆后需要将对应版本的 `bundle.json`、`features.onnx`、`2015_collar.bin` 和 `2015_collar.png` 放入该目录再构建可分析的应用。资源来自同一次 ONNX 导出，配置中有校验值，不要混用不同版本。

应用只作为演示原型。输入须为指定版本的纸币图像，面额和版本由用户确认。应用结果需要人工复核。

## 代码和资源说明

项目源码由项目成员共同完成。当前未指定开源许可证，第三方库和预训练权重各自的权利及使用条件见 [第三方组件说明](docs/第三方组件说明.md)。数据和模型资源的公开发布须先由权利人确认；仓库默认不提交它们。

项目受 [PatchCore](https://arxiv.org/abs/2106.08265) 启发，骨干网络为 [MobileNetV3](https://arxiv.org/abs/1905.02244)。
