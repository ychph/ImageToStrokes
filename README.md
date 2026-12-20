# ImageToStrokes · 图片转笔画

**给定一张成图，能用 24 笔把它重新画出来吗？** 这个 Python 实验把合成图拟合为一串可以保存、检查和重放的 [JSON 笔画](example/proxy.json)。

| 目标图 | 逐笔重放 | 第 24 笔 |
| :---: | :---: | :---: |
| <img src="example/target.png" width="200" alt="原始合成图"> | <img src="example/replay.gif" width="200" alt="依次执行 24 条笔画指令"> | <img src="example/proxy.png" width="200" alt="拟合终点"> |

每一步都生成 16 个候选笔画。能否先用少量像素估计收益，只完整试画其中最有希望的 4 笔？[固定样例](example/metrics.json)的结果如下。

| 策略 | 完整试画次数 | RGB 平均绝对误差 ↓ |
| --- | ---: | ---: |
| 全部试画 | 384 | 10.3671 |
| 筛选后试画 | 96 | 10.3671 |

重放动画按顺序执行 [replay](engine.py) 的笔画前缀，GIF 预览经过调色板量化，像素校验以程序输出的 PNG 为准。它展示了一种近似画法，无法推断原作者的实际笔顺。长期目标是为能操作画布的模型构造候选训练轨迹。

## 复现实验

```shell
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py --out run-01
```

推荐 Python 3.11–3.13。首次安装依赖需要网络或本地 wheel。每次运行用新的输出目录。样例固定目标种子 72、拟合种子 38、预算 24 步。每一步生成 16 个候选；proxy 按少量像素估计收益，仅完整试画前 4 个；all 会完整试画全部候选。保留能降低 RGB 绝对误差的操作。试画只在候选边界框内栅格化。“像素一致”指结果与序列化后的重放一致，不等于和目标图一致。

输出：target.png、proxy.png、all.png、各自的笔触 JSON 和 metrics.json。该合成样例中两种模式 RGB MAE 均为 10.3671，完整候选试画次数 96 vs 384。不是普遍等画质或 4 倍运行速度的结论。预算增大也不能恢复原作者真实工序。

## 来源与许可

公开部分覆盖笔画拟合与重放。绘画模型微调仍在探索中。
此仓库源码按 [MIT](LICENSE) 授权。依赖是独立安装的包，保留各自许可，未随仓库分发：

- [Pillow 11.3.0：上游许可证](https://github.com/python-pillow/Pillow/blob/11.3.0/LICENSE)
- [NumPy 2.2.6：BSD 3-Clause](https://github.com/numpy/numpy/blob/v2.2.6/LICENSE.txt)
- [Pydantic 2.11.7：MIT](https://github.com/pydantic/pydantic/blob/v2.11.7/LICENSE)
