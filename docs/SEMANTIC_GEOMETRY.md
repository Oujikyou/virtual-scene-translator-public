# 语义结构到三维基本体

`semantic_geometry.py` 只消费结构数据，输出 `scene_spec` version 1 Cube/Cylinder。它不读图、不调用模型、网络或 UE。

```python
scene = structure_to_scene(structure, reference_height_cm=170,
                           coarseness='coarse', image_size=image_size,
                           deadline=monotonic_deadline)
camera = structure_camera(structure, image_size, reference_height_cm)
fit = inspect_structure_fit(structure, analysis, scene, camera)
```

`StructureCamera` 包含宽高、参考距离、向下视角、地板高度、人物参考点和框，提供 `project/screen/ground`。它与旧 `geometry_projection.Camera` 字段不同，消费者不能混读两种类型。

## 输入与坐标

结构包括校验后的 inventory、唯一 id 的 regions，以及可选 camera_estimate。每个区域含类别、层级、实心标记、多边形、洞孔、相对深度和线段。坐标各轴独立归一化 0..1000；外轮廓最多 128 点，point_depths 与 points 对齐。实心区域必须有有效多边形；相机估计只允许受限俯视角。

世界 X 向前、Y 向右、Z 向上；场景相机原点为 `[0,0,0]`。默认水平 FOV 90°、俯视 18°，均为假设。参考身高来自调用参数，缺省 170 cm；坐姿可见高度为粗略比例。缺少可靠人物时绝对尺寸仍不确定。

## 现有规则

- 相对深度映射到前后距离，地面混合弱平面先验与深度证据，再反投影保留坡度。
- 多边形表面通过有限扫描条带生成有厚度的 Cube；台阶踏面保持水平。
- 桥由主线生成桥面，树由竖线生成 Cylinder 树干及 Cube 树冠。
- 非实心、水和开口不填充；洞孔和开口侵入检查保守删除候选体块。
- 不可靠语义草稿不直接转成矩形；相同多边形及洞集合只使用一次。
- coarse/medium/fine 预算为 48/72/96 件，包含参考人物；总数仍受 scene 契约约束。

## 质量与统一方案

扫描条带近似可见表面，并没有恢复完整建筑体积、背面或真实通行空间。深度噪声、宽框、错误类别和缺失地形会造成薄板、碎片或悬空；延长推理或提高物体预算不能直接修复这些确定性规则。

`inspect_structure_fit` 记录边界投影误差、人物脚下支撑及相机假设。缺少可测主边时误差可为空，脚下支撑失败不等同于自动修复。数据通过校验与生成成功只代表管线完成。

教师提供的完整场景方案通过同一 scene 校验与 UE 管线，不应再次送入表面切条。统一入口见 [TRANSLATION_PIPELINE.md](TRANSLATION_PIPELINE.md)。几何回归使用合成多边形和数学性质验证可逆投影、洞口、深度顺序、预算、期限及支撑，不发布真实图像对应的坐标模板。
