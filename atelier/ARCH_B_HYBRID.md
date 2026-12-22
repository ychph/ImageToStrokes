# Atelier 逆向绘画交接文档：仓库整理、Arch D 归档 & Arch B-Hybrid（v6/v7 混合水彩引擎）

> 更新时间：2026-12-22  
> 项目目录：`C:\Users\13395_ujdtfoe\Documents\ChatGPT\AgentProject\Atelier`  
> 运行环境：Windows 本地 CPU（无本地 PyTorch），`.venv/Lib/site-packages/atelier_paths.pth` 已自动挂载各代码子目录与 `.cache/flat-deps`，直接运行 `.\.venv\Scripts\python.exe` 即可使用 `cv2 4.12.0 / numpy 2.2.6 / PIL 11.3.0 / onnxruntime 1.32.0` 与全部模块（无需手动拼 `PYTHONPATH`）。  
> Shell 注意：Windows PowerShell 5.1（勿用 `&&` 或 `<<'EOF'`，改用 `;` 与 `@' ... '@ | python -`）。

---

## 1. 仓库结构（已完成根目录 212 个 `.py` 文件整理）

```text
Atelier/
├── archs/
│   ├── vector_lineart.py        # Arch A：线稿 + 平涂 / 动漫
│   ├── dry_flow_pipeline.py     # Arch C v3：干画法粉彩 / 炭笔流向笔触
│   ├── wet_wash_d.py            # Arch D（已归档快照，勿改动）：纯湿画法软晕染水彩
│   └── wet_hybrid_b/            # Arch B-Hybrid 模块化包（python -m wet_hybrid_b）
│       ├── brushes_v2.py        # Physical Brush v2.5：UV 丝带 + 3点力度曲线 + 含水量/浓度解耦 + 飞白/毛细暗边
│       ├── primitives.py        # 确定性图元渲染（含 km_glaze 光学减色混合、双色颗粒、双色排线、梯度罩染）
│       ├── solver.py            # 闭式最小二乘求解器（单色/km_glaze/双色排线/3×3 梯度颗粒 + 抗模糊打分）
│       ├── refit.py             # 精确解析梯度 Global Refit（含 HF 梯度损失 + 相位无关统计纹理损失）
│       ├── pipeline.py          # 零训练图像自适应主流程 + Prune-and-Regrow 闭环 + paint_mask 聚焦
│       ├── refine.py            # 断点续画 Pass 2 局部热点 ROI + 明暗点睛精修
│       ├── layered.py           # BiRefNet 主体/背景分层 & Depth Anything V2 远/中/近景 3 层 + 接缝修补 + Pass 2
│       ├── metrics.py           # HF Ratio/Corr/Std、MS-SSIM、Orientation Alignment、相位无关统计纹理损失
│       └── compare.py           # 3×4 局部放大对比图生成器
├── core/
│   ├── semantic_layers.py       # ONNX 推理封装（BiRefNet-Lite & Depth Anything V2 Small，纯 CPU 1.2s）
│   ├── global_refit.py / canvas_analysis.py / paper.py / layers.py ...
├── tools/ / training/ / evals/ / tests/ / legacy/ / docs/ / assets/
└── models/                      # 本地 ONNX 模型（已 gitignore，不入库）
```

> **本地 ONNX 模型下载源**（已忽略入库，按需放入 `models/`）：
> - `models/birefnet-general-lite.onnx`（213.6 MB，人像/物体前景抠图）：`https://hf-mirror.com/onnx-community/BiRefNet_lite-ONNX/resolve/main/onnx/model.onnx`
> - `models/depth-anything-v2-small.onnx`（94.5 MB，风景远/中/近景深度分层，CPU 1.2s）：`https://hf-mirror.com/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx`

---

## 2. 透纳水彩（`output/met-study/337499.jpg`, 599×390）演进与消融账本

| 版本 / 实验组 | 有效图元 | Full MAE ↓ | RMSE ↓ | MS-SSIM ↑ | Orient ↑ | HF Ratio ↑ | HF Std ↑ | HF Corr ↑ | Sky | Mtn | Lake | FG | 备注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Arch B v4（历史硬分割基线） | 180+64 | 6.888 | 9.830 | 0.7945 | — | — | — | — | 4.725 | 6.010 | 7.789 | 9.185 | 2× 放大有明显 k-means 拼图硬接缝 |
| Arch D（`wet_wash_d.py` 归档） | 461 | 7.224 | 10.818 | — | — | 0.3248 | — | 0.6061 | 4.700 | 6.079 | 8.270 | 9.991 | 纯湿画软晕染，无接缝 |
| Arch B-Hybrid v1（单层初版） | 460 | 7.187 | 10.573 | — | — | 0.4234 | 0.4337 | 0.6894 | 4.711 | 6.210 | 8.138 | 9.829 | 双色颗粒 + 排线/点彩簇 + 贝塞尔 + HF Refit |
| Arch B-Hybrid v5（单层 + Regrow + Brush v2） | 463 | 7.170 | 10.354 | 0.7884 | — | 0.4448 | — | 0.7322 | — | — | — | — | 双色弯弧排线 + `km_glaze` + 剪枝再生闭环 |
| Arch B-Hybrid v5 + Pass 2 Refine | 613 | 7.089 | 10.184 | 0.7931 | — | — | — | 0.7419 | — | — | — | 9.439 | 断点续画 +150 笔仅 14.1s |
| Depth-3 v6（远/中/近 3 层 + 接缝修补） | 503 | 7.030 | 10.232 | 0.7962 | 0.8737 | 0.4413 | — | 0.7293 | 4.701 | 6.053 | 7.942 | 9.594 | **无硬接缝情况下 MS-SSIM 首次反超 v4** |
| Depth-3 v6 + Pass 2 Refine | 623 | **6.956** | **10.078** | 0.7998 | **0.8796** | 0.4492 | — | **0.7388** | 4.701 | **6.045** | **7.790** | 9.398 | +120 笔耗时 6.3s，MAE 首破 7.0 |
| **默认配置：Sharp Bezier + Phys Brush v2.5 + StatTex (`tex_w=1.5`) + Pass 2** | **621** | **6.972** | **10.103** | **0.8000** | — | **0.4660** | **0.4810** | **0.7356** | **4.702** | **6.069** | **7.812** | **9.430** | **MS-SSIM 首次达到 0.8000，TexRMSE 4.671 → 4.511，无噪点** |
| StatTex 强纹理对照（`tex_w=4.5` + RichGran） | 618 | 7.020 | 10.200 | 0.7985 | — | 0.4860 | 0.5026 | 0.7229 | 4.709 | 6.114 | 7.937 | 9.473 | 高频纹理能量破 0.50，但像素 MAE 略升 |

---

## 3. 跨画风盲测（零调参，确认无单图过拟合）

| 作品 | 画风 | 管线 | 有效图元 | Full MAE ↓ | MS-SSIM ↑ | HF Ratio ↑ | HF Std ↑ | HF Corr ↑ | `replay_max_diff` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Rossetti `337500.jpg` | 人像水彩 | 单层默认（Phys v2.5 + StatTex 1.5） | 464 | **12.480**（旧 12.624） | 0.6951 | 0.5801 | 0.6025 | 0.7485 | 0 |
| Rossetti `337500.jpg` | 人像水彩 | BiRefNet-Lite 前/背景分层 + 接缝修补 | ~465 | 前景 `9.663`（单层 10.94） | — | — | — | — | 0 |
| Degas `336789.jpg` | 干画法粉彩 | 单层 Arch B-Hybrid（旧 v3） | ~460 | **30.360**（优于 Arch C 31.98） | — | — | — | — | 0 |
| Van Gogh `436535.jpg` | 厚涂油画 | 单层默认（Phys v2.5 + StatTex 1.5） | 463 | **18.180**（优于 Arch C 21.62） | 0.5025 | 0.4154 | 0.3999 | 0.6198 | 0 |
| Ruisdael `337493.jpg` | 粉笔 + 淡彩 | 单层 Arch B-Hybrid（旧 v3） | ~460 | 17.278 | — | — | — | — | 0 |

---

## 4. 关键工程发现与当前瓶颈记录

1. **所有核心组件均经 7 路消融验证为正收益**：贡献 Top 3 为 `hatch_cluster`（双色排线/点彩簇）、`sable/scratch` 变宽贝塞尔（保持 2× 超采样锐利线条效果优于丝带化）、3×3 梯度 `two_tone_granulation`。`broad_scumble` 中层竞争仅胜出 0–1 次，默认关闭（`use_broad_scumble=False`）。
2. **分层器分工**：人像/主体明确画作（`fg_area_frac ∈ [0.08, 0.85]`）用 `BiRefNet-Lite`；纯风景画用 `Depth Anything V2 Small`（远/中/近 3 层）+ `paint_mask` 掩码聚焦 + 接缝修补。
3. **当前核心瓶颈（供后续架构演进参考）**：
   - **像素 MSE 与真实随机相位纹理的内在张力**：相位无关统计纹理损失（`stat_texture_loss_and_grad`, `tex_w=1.5`）已有效缓解平滑倾向并将 MS-SSIM 推至 `0.8000`，但要进一步把大面积天空/远山/湖面的水彩颗粒感推进到 `HF Std > 0.70` 且细节逼近真画，仅靠当前 500–600 个贪心解析图元已接近边际收益拐点；
   - **下一阶段潜在突破口**：(a) 可微多尺度笔触渲染器（如 GPU/PyTorch 端到端优化笔触几何与位置，而不只是颜色/透明度 Refit）；(b) 引入轻量感知/风格特征损失（如 VGG/LPIPS 或 Patch 纹理描述符）替代纯像素 L2 选笔；(c) 针对特定画风（油画厚涂/粉彩/线稿平涂）完善专属架构与路由。

---

## 5. 快速验证命令

```powershell
# 运行 Arch B-Hybrid 全部单元测试（含解析梯度有限差分 + 确定性 JSON 回放）
.\.venv\Scripts\python.exe -m unittest tests/test_wet_hybrid_b.py -v

# 单层运行（自动适配画风，默认开启 Physical Brush v2.5 + StatTex 1.5）
.\.venv\Scripts\python.exe -m wet_hybrid_b output/met-study/337499.jpg output/arch_b_hybrid/test_run
```
