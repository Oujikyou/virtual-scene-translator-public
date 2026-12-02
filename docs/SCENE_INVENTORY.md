# 本地场景语义清单

`scene_inventory.py` 回答主要对象、人物姿态和相对关系，不生成轮廓、不推测隐藏体积、不调用 UE。默认一次本地视觉请求，失败后不自动重试。

```python
from scene_inventory import analyze_inventory, inventory_schema, validate_inventory

inventory = analyze_inventory(raw_image, instruction, model,
                              compute_mode='auto', coarseness='coarse',
                              on_progress=log, deadline=absolute_deadline)
```

可注入 `call`；默认使用 Ollama transport。输出 version 1，含 `summary/weather/person/entities/relations`。最多 10 个实体、12 条关系。框使用 0..1000 的 `[left,top,right,bottom]`，只作粗定位。单次请求固定短上下文和输出预算，沿用本机计算配置；默认`deadline=None`不设总期限，显式期限会传入transport。

## 契约与一致性

实体类别为 `tree/vegetation/water/bridge/path/stairs/cliff/building/creature/light/opening/ground/other`。优先主要地形、道路和建筑；不因提示词出现某物而凭空补出。碎枝可归入树冠，天气记入 weather，HUD、文字、粒子和纹理不创建实体。

人物姿态为 `standing/seated/other/none`。`none` 使用 null 框；定位不确定时其他姿态也可缺框。仅可靠的完整人物姿态和尺度参考适合标定；局部手臂、武器、UI、坐姿和蹲姿不能直接当满身高。当前模型与一致性规则仍可能误判断，预览必须供人工核对。

明确人物姿态短语可保守降级站姿，人物重复实体和相关关系可按重叠一致性过滤。不确定的生物重叠保留警告；额外人类归 other。天空、雾、水与开口保持非实心。关系保护只删除无法成立的方向，不擅自反转猜测。

关系为 `above/below/in_front_of/behind/connects/supports`，端点引用实体 id，`person` 保留给已识别人物。连接表示物理连接的端点，不把被跨越的非实心表面当端点。

默认和可选复核入口共享 `inventory_ids.normalize_split_ids`：重名但框、类别或层级不同的对象获得唯一编号；保留其数据，舍弃原歧义 id 的有效关系。无效字段、未知端点和原始数量超限仍交给严格校验拒绝，不修改输入、不增加模型请求。

`validate_inventory` 拒绝未知字段、无效框、错误类型与未整理冲突 id。同类别、同层级、框 IoU≥0.9 的重复对象合并并重定向关系；重复关系和自引用删除。规范化与像素来源不能证明语义、尺度或空间准确。

## 计算与验证

GPU 选项可读同模型驻留显存，物理空闲与可复用权重分开计算，不计其他模型或 UE 的占用。查询失败保守选择，不主动卸载模型。

框过宽、类别混淆、主要地形遗漏和细物件过多都会影响下游。模块测试使用合成清单、合成图片和注入 transport，验证 schema、数量边界、姿态、编号、非实心区域与 deadline，不依赖私人图像或固定场景模板。
