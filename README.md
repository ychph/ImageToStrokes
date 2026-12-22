# ImageToStrokes · 图片转笔画

把一张画拆成**底色、线稿和可以逐步重放的绘制指令**，导出分层的 OpenRaster 文件，在 Krita 等支持 ORA 的软件里继续编辑。

## 从原图到重建

下图均由仓库内的 [Atelier 管线](atelier/reconstruct.py) 使用默认参数生成。点击图片可查看原尺寸。

| 输入图 | 铺色阶段 | 重建结果 |
| :---: | :---: | :---: |
| ![西班牙阶梯原图](gallery/steps.jpg) | ![台阶和双塔的线稿与分区](gallery/steps-base.png) | ![阶梯、人群与建筑的明暗重建](gallery/steps-final.png) |
| ![神奈川冲浪里原图](gallery/wave.jpg) | ![浪花线稿与色块](gallery/wave-base.png) | ![浪花与船体重建](gallery/wave-final.png) |
| ![万国博览会法国展区原图](gallery/exhibition.jpg) | ![展厅分区铺色](gallery/exhibition-base.png) | ![展厅重建](gallery/exhibition-final.png) |
| ![楚格湖原图](gallery/zug.png) | ![湖景渐变底色](gallery/zug-base.png) | ![湖景软笔重建](gallery/zug-final.png) |

| 作品与馆藏来源 | 尺寸 | 绘制操作 | RGB 平均绝对误差 ↓（铺色 → 重建） |
| --- | ---: | ---: | ---: |
| [帕尼尼《西班牙阶梯》](https://www.metmuseum.org/art/collection/search/337498) | 525 × 624 | 262 | 23.365 → 11.470 |
| [葛饰北斋《神奈川冲浪里》](https://www.metmuseum.org/art/collection/search/45434) | 600 × 403 | 204 | 23.402 → 16.722 |
| [拉米《万国博览会法国展区一角》](https://www.metmuseum.org/art/collection/search/337525) | 600 × 391 | 216 | 15.560 → 9.152 |
| [透纳《楚格湖》](https://www.metmuseum.org/art/collection/search/337499) | 599 × 390 | 220 | 18.068 → 8.740 |

**第 0 步已经有底图。** 例如《西班牙阶梯》先提取线稿、划分 665 个区域并铺色，再做 262 次绘制操作。《楚格湖》则跳过线稿，从渐变底色起笔。算法根据剩余误差选择明暗、硬边色块、排刷、变宽曲线和线稿修正，随后调整颜色与局部细节。

这是一种近似重建，无法推断画家真实的笔顺。操作数不含线稿提取、区域划分和铺底。小人物、题字和纸张纹理容易丢失，平均误差也难以反映这些损失。

## 混合水彩引擎 · Arch B-Hybrid（最新进展）

针对透纳式混合水彩与高质感绘画（透明罩染 + 纸纹颗粒沉淀 + 密集短笔/点彩 + 细尖勾线），新增模块化引擎 [atelier/wet_hybrid_b/](atelier/wet_hybrid_b/)（详细设计、完整消融账本与当前瓶颈记录见 [atelier/ARCH_B_HYBRID.md](atelier/ARCH_B_HYBRID.md)）：

- **Physical Brush v2.5**：UV 丝带笔触解耦 **3 点力度曲线（`pressure`）× 含水量（`water_load`）× 颜料浓度（`concentration`）**，支持飞白枯笔、毛细暗边与不透明点睛；同时保留 2× 超采样锐利贝塞尔勾线。
- **光学减色混合与双色颗粒沉淀**：引入 Beer-Lambert / Kubelka-Munk 透明罩染（`km_glaze`）、3×3 梯度双色纸谷/纸峰颗粒沉淀（`two_tone_granulation`）与双色弯弧排线/点彩簇（`hatch_cluster`）。
- **精确解析梯度 Global Refit + 相位无关统计纹理损失**：在像素 L1/L2 与高频梯度损失之外，加入匹配局部高频标准差的相位无关统计纹理损失（`tex_refit_weight = 1.5`），避免 MSE 压平水彩纸纹颗粒。
- **可选 ONNX 深度/语义不规则分层 + Pass 2 局部精修**：支持纯 CPU 的 Depth Anything V2 Small（远/中/近景 3 层）与 BiRefNet-Lite（主体/背景分层）+ 接缝带修补 + 热点 ROI 断点续画精修，全程严格保证离线 JSON 重放 `replay_max_diff == 0`。

| 原图（《楚格湖》） | 旧版 MoE（220 ops, MAE 8.740） | Arch B-Hybrid（621 ops, MAE 6.972 / MS-SSIM 0.8000） |
| :---: | :---: | :---: |
| ![楚格湖原图](gallery/zug.png) | ![旧版湖景重建](gallery/zug-final.png) | ![Arch B-Hybrid 湖景重建](gallery/zug-hybrid-final.png) |

![Physical Brush v2.5 力度×含水量×颜料浓度样本](gallery/brush-v25-specimen.png)

> 跨画风零调参盲测（单层默认配置，`replay_max_diff = 0`）：Rossetti 人像水彩（`337500`）MAE **12.480**（`HF Corr 0.7485`）；梵高厚涂油画（`436535`）MAE **18.180**（优于干画法 Arch C 的 `21.62`）。

### 运行 Arch B-Hybrid

```shell
# Windows PowerShell（Linux/macOS 改用 PYTHONPATH=atelier）
$env:PYTHONPATH = "atelier"
python -m wet_hybrid_b gallery/zug.png run-zug-hybrid
python -m unittest discover -s atelier -v
```

> 可选深度/主体分层需额外安装 `onnxruntime` 并将 ONNX 权重放至 `models/`（详见 [atelier/ARCH_B_HYBRID.md](atelier/ARCH_B_HYBRID.md)）。

### 干画法粉彩 / 厚涂油画升级 · Arch C v4.1

将 Arch B-Hybrid 验证有效的保守裁边、Physical Brush v2.5（低含水高浓度厚涂 / 轻压飞白）、中尺度厚涂块面（`fine_shape`）、双色弯弧笔触簇、剪枝再生与相位无关统计纹理 Refit 迁移到 [atelier/dry_flow_v4.py](atelier/dry_flow_v4.py)，在相同 460 ops 预算下全面超越旧版 Arch C v3（均满足 `replay_max_diff = 0`）：

| 作品 | Arch C v3（MAE / MS-SSIM / HF Corr） | **Arch C v4.1（MAE / MS-SSIM / HF Corr）** |
| --- | :---: | :---: |
| 梵高《柏树与麦田》（`436535`, 厚涂油画） | 21.764 / 0.4112 / 0.2486 | **19.290 / 0.5303 / 0.5751** |
| 德加粉彩（`336789`, 极粗纸纹粉彩） | 31.679 / 0.3424 / 0.0486 | **31.438 / 0.4043 / 0.2542** |

![梵高厚涂油画 Arch C v3 vs v4.0 vs v4.1 对比](gallery/vangogh-arch-c-v41.png)

## 运行完整管线

建议使用 Python 3.11 的独立虚拟环境。以下命令在仓库根目录执行，适用于 Windows 或 Linux 的 CPU 环境。自动提线使用独立的第三方权重，下载前请查看下方许可说明。

```shell
python -m pip install -r requirements-atelier.txt
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python atelier/fetch_model.py
python atelier/reconstruct.py gallery/steps.jpg --out run-steps
```

打开 `run-steps/Atelier-MoE.html`，拖动分隔线比较原图与重建，也可以切换到铺色阶段。文件自带图片，可离线查看。

| 位置 | 内容 |
| --- | --- |
| `run-steps/review/steps/preview.png` | 最终预览 |
| `run-steps/review/steps/result.ora` | 可编辑的分层文件 |
| `run-steps/review/steps/operations.json` | 按阶段保存的绘制操作 |
| `run-steps/flat/steps/` | 铺色、区域图和线稿等中间结果 |
| `run-steps/summary.json` | 每张图的路由、操作数、误差与耗时 |

**复现整组展示**，或把文件名换成自己的图片。每张图的宽高各需在 64 至 4096 像素之间，建议先用长边约 600 像素的图试跑。每次指定新的输出目录。

```shell
python atelier/reconstruct.py gallery/steps.jpg gallery/wave.jpg gallery/exhibition.jpg gallery/zug.png --out run-gallery
```

**已有线稿**时，只需安装 `requirements-atelier.txt`，无需 PyTorch 或模型。传入与原图尺寸相同、位置对齐的白底黑线图。程序仍按图像特征判断是否采用线稿。

```shell
python atelier/reconstruct.py art.png --line ink.png --out run-art
```

默认根据图像分配绘制量。`--budget 160 --focus 40` 设置全局与局部目标，提前停止和末尾修正会影响实际操作数。`--audit` 逐项检查并撤销让两种误差都升高的操作。更多选项见 `python atelier/reconstruct.py --help`。

## 重放和验证

重放不需要原图、PyTorch 或模型。请保留完整的 `review/作品名/` 目录，指令引用其中的图层、线稿与区域图。用 `--steps 0` 查看底图，省略 `--steps` 可重放全部操作。

```shell
python atelier/replay_project.py run-steps/review/steps --steps 50 --out run-steps/step-50.png
python atelier/replay_project.py run-steps/review/steps --verify --out run-steps/replay.png
python -m unittest discover -s atelier -v
```

`--verify` 检查完整重放与 PNG 预览、ORA 合成图是否像素一致，并用残差核对原图摘要。独立拟合可能有微小的数值差异。**分享前注意**，HTML 内嵌原图，项目中的预览与 `residual.npy` 合起来也能还原输入图像。

## 独立基准实验 · 24 笔重画合成图

| 目标图 | 逐笔重放 | 第 24 笔 |
| :---: | :---: | :---: |
| <img src="example/target.png" width="200" alt="原始合成图"> | <img src="example/replay.gif" width="200" alt="依次执行 24 条笔画指令"> | <img src="example/proxy.png" width="200" alt="拟合终点"> |

每一步都生成 16 个候选笔画。能否先用少量像素估计收益，只完整试画其中最有希望的 4 笔？[固定样例](example/metrics.json)的结果如下。

| 策略 | 完整试画次数 | RGB 平均绝对误差 ↓ |
| --- | ---: | ---: |
| 全部试画 | 384 | 10.3671 |
| 筛选后试画 | 96 | 10.3671 |

重放动画按顺序执行 [replay](engine.py) 的笔画前缀，GIF 预览经过调色板量化，像素校验以程序输出的 PNG 为准。它展示了一种近似画法，无法推断原作者的实际笔顺。长期目标是为能操作画布的模型构造候选训练轨迹。

### 复现 24 笔基准

```shell
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py --out run-01
```

推荐 Python 3.11–3.13。首次安装依赖需要网络或本地 wheel。每次运行用新的输出目录。样例固定目标种子 72、拟合种子 38、预算 24 步。每一步生成 16 个候选；proxy 按少量像素估计收益，仅完整试画前 4 个；all 会完整试画全部候选。保留能降低 RGB 绝对误差的操作。试画只在候选边界框内栅格化。“像素一致”指结果与序列化后的重放一致，不等于和目标图一致。

输出：target.png、proxy.png、all.png、各自的笔触 JSON 和 metrics.json。该合成样例中两种模式 RGB MAE 均为 10.3671，完整候选试画次数 96 vs 384。不是普遍等画质或 4 倍运行速度的结论。预算增大也不能恢复原作者真实工序。

## 来源与许可


- 四幅输入图均由纽约大都会艺术博物馆标为 Public Domain，按 [The Met Open Access](https://www.metmuseum.org/hubs/open-access) 的 [CC0](https://creativecommons.org/publicdomain/zero/1.0/) 条款开放。具体出处见上表。铺色与重建图由本项目生成。
- 自动提线使用 [lllyasviel/Annotators 的 sk_model.pth](https://huggingface.co/lllyasviel/Annotators/blob/982e7edaec38759d914a963c48c4726685de7d96/sk_model.pth)。[上游仓库](https://huggingface.co/lllyasviel/Annotators) 标注许可为 `other`。模型未随本仓库分发，也不在本仓库 MIT 授权范围内。使用前请自行核实适用条款。下载脚本固定版本并校验 SHA-256，也可用 `ATELIER_LINE_MODEL` 指定同一权重的本地路径。

此仓库源码按 [MIT](LICENSE) 授权。依赖是独立安装的包，保留各自许可，未随仓库分发：

- [Pillow 11.3.0：上游许可证](https://github.com/python-pillow/Pillow/blob/11.3.0/LICENSE)
- [NumPy 2.2.6：BSD 3-Clause](https://github.com/numpy/numpy/blob/v2.2.6/LICENSE.txt)
- [Pydantic 2.11.7：MIT](https://github.com/pydantic/pydantic/blob/v2.11.7/LICENSE)
- [OpenCV Python 4.12.0.88 及第三方组件](https://pypi.org/project/opencv-python-headless/4.12.0.88/#licensing)
- [PyTorch 2.10.0 许可证](https://github.com/pytorch/pytorch/blob/v2.10.0/LICENSE)
