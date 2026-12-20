# ImageToStrokes · 图片转笔画

给定一张成图，怎样用一串可以保存、检查和重放的笔画把它重新画出来？本仓库提供 Python 笔画拟合与重放代码，以及一份可直接查看的 [JSON 笔画序列](example/proxy.json)。

## 从版画到水彩

以下三组来自尚未公开的 Atelier 实验。点击图片可放大。左列是输入图，中列是铺色阶段，右列是叠加笔触后的重建结果。

| 原图 | 铺色 | 重建 |
| :---: | :---: | :---: |
| ![葛饰北斋《神奈川冲浪里》](gallery/wave.jpg) | ![浪花线稿与分区铺色](gallery/wave-base.png) | ![浪花与船体重建](gallery/wave-final.png) |
| ![拉米《万国博览会法国展区一角》](gallery/exhibition.jpg) | ![展厅线稿与分区铺色](gallery/exhibition-base.png) | ![展厅重建](gallery/exhibition-final.png) |
| ![透纳《楚格湖》](gallery/zug.png) | ![湖景的初始色块](gallery/zug-base.png) | ![湖景软笔重建](gallery/zug-final.png) |

- **[葛饰北斋《神奈川冲浪里》](https://www.metmuseum.org/art/collection/search/45434)** · 200 次绘制操作。线稿保住了浪尖的轮廓，细小的飞沫和题字仍有损失。
- **[Eugène-Louis Lami《万国博览会法国展区一角》](https://www.metmuseum.org/art/collection/search/337525)** · 200 次绘制操作。可以对照展厅的建筑轮廓与人群细节，观察铺色后补回了哪些明暗层次。
- **[J. M. W. Turner《楚格湖》](https://www.metmuseum.org/art/collection/search/337499)** · 220 次绘制操作。跳过线稿，直接用软笔铺出湖面和山体的冷暖变化，岸边人物和纸面纹理则很难保留。

操作数不含前期的线稿提取、区域划分或底色生成。上述流程用到了额外的图层和笔刷工具，当前仓库的 `demo.py` 只能复现下方的合成图实验。

三幅作品及其馆藏图像均来自纽约大都会艺术博物馆（The Metropolitan Museum of Art）。馆藏页标为 Public Domain，图像按 [The Met Open Access](https://www.metmuseum.org/hubs/open-access) 的 [CC0](https://creativecommons.org/publicdomain/zero/1.0/) 条款开放。中、右两列为本项目生成的实验结果。

## 公开版实验 · 24 笔重画合成图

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
