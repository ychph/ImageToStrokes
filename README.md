# 图片转笔画（Image to Strokes）
这个项目探索把成图分解成可回放的笔画操作，为微调一个能调用画布工具的绘画模型构造候选训练轨迹。分解结果是一种能近似重建成图的画法。模型微调困难重重,进度暂时比较缓慢.


```shell
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py --out run-01
```

推荐 Python 3.11–3.13。首次安装依赖需要网络或本地 wheel。每次运行用新的输出目录。样例固定目标种子 72、拟合种子 38、预算 24 步。每一步生成 16 个候选；proxy 按少量像素估计收益，仅完整试画前 4 个；all 会完整试画全部候选。保留能降低 RGB 绝对误差的操作。试画只在候选边界框内栅格化。“像素一致”指结果与序列化后的重放一致，不等于和目标图一致。

输出：target.png、proxy.png、all.png、各自的笔触 JSON 和 metrics.json。该合成样例中两种模式 RGB MAE 均为 10.3671，完整候选试画次数 96 vs 384。不是普遍等画质或 4 倍运行速度的结论。预算增大也不能恢复原作者真实工序。

## 来源与许可

项目尚未完全上传,目前只写了一部分.
此仓库源码按 [MIT](LICENSE) 授权。依赖是独立安装的包，保留各自许可，未随仓库分发：

- [Pillow 11.3.0：上游许可证](https://github.com/python-pillow/Pillow/blob/11.3.0/LICENSE)
- [NumPy 2.2.6：BSD 3-Clause](https://github.com/numpy/numpy/blob/v2.2.6/LICENSE.txt)
- [Pydantic 2.11.7：MIT](https://github.com/pydantic/pydantic/blob/v2.11.7/LICENSE)
