# 明暗与结构线证据

```python
from sketch_evidence import make_sketch, extract_region_lines

sketch = make_sketch(image_path, coarseness='coarse',
                     relative_depth=None, deadline=None)
lines = extract_region_lines(sketch, bbox, min_length=35, max_lines=12)
```

`make_sketch` 返回原图大小、白底黑线结构图、平滑灰度、二值边和有序折线。坐标使用全图各轴独立归一化 0..1000；区域裁剪后仍保持全图坐标。`deadline` 是绝对单调时间，在有界操作之间和采样循环中检查；正在执行的 OpenCV 调用不能在内部即时中断。

## 算法责任

色调路径使用双边去噪、多尺度高斯、宽边对细边的支持、分位数明暗块边界、长 Hough 线段和有顶点上限的曲线简化。细长分枝边缘不会强制闭合成三角形。

可选相对深度贡献平滑的深度断层；无效输入拒绝，常量深度不增加边。输出 `source=tone/tone_depth`。候选弦会检查与真实边距离，并在缺乏支持的部分拆分，避免凭空封住开放空间。

`extract_region_lines` 对 bbox 内线段裁剪、排序，提供候选笔画，不生成闭合剪影或已验证几何。

## 质量边界

线条密度低不能证明轮廓正确，细结构也可能被删掉。明暗边可能来自照明而非实体边界；深度变化也不独立确定通行空间或空洞拓扑。全图结构线只作预览与局部证据，不能直接填成网格体。

验收应检查主方向、曲线简化、区域覆盖、开口是否被错误闭合。测试使用数学构造的图形和深度数组，不包含真实图像或私人实验指标。
