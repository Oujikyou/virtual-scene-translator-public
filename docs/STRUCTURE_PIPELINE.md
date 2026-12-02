# 离线语义、轮廓与空间链路

默认离线入口是 `local_vision.analyze_scene_structure`，组合逻辑位于 `offline_structure.py`。旧 `analyze_silhouette` 与 API 分析入口保留二维契约。统一场景方案和教师方案导入见 [TRANSLATION_PIPELINE.md](TRANSLATION_PIPELINE.md)。

## 模块交接

| 模块 | 入口与责任 | 输出 |
| --- | --- | --- |
| `scene_inventory.py` | `analyze_inventory(...)`；一次本地视觉请求 | 语义清单、粗框、姿态、前后关系 |
| `inventory_ids.py` | `normalize_split_ids(...)`；整理重名对象 | 唯一编号与保守过滤的关系 |
| `depth_evidence.py` | `analyze_depth(...)` | 原图大小 float32 相对深度，0..1，越大越近 |
| `sketch_evidence.py` | `make_sketch(...)` | 白底黑线图、明暗、边证据、有序线段 |
| `pixel_contours.py` | `prepare_mask_context(...)` | 共享 SAM 编码与 work 图坐标 |
| `mask_evidence.py` | `region_masks(...)` | 每实体 mask/source/score 与同网格 depth |
| `structure_fusion.py` | `fuse_structure(...)` | `(structure, analysis)` |
| `offline_structure.py` | `analyze(...)` | 返回 analysis，回调发布各阶段 |
| `semantic_geometry.py` | `structure_to_scene/structure_camera` | 三维 scene 与参考相机 |
| `application_jobs.py` | 缓存、状态与显式生成 | 消费现有分析，不重复读图推理 |

`deadline` 使用 `time.monotonic()` 绝对秒数；默认`None`不设图片分析或空间计算总时间上限。显式期限仍会检查；失败不触发联网后端或 UE 请求。

## Structure 契约

```python
{
    'version': 1,
    'inventory': validated_inventory,
    'regions': [{
        'id': 'stable_id', 'label': 'name', 'category': 'ground',
        'bbox': [left, top, right, bottom],
        'depth': 'foreground', 'solid': True,
        'points': polygon, 'holes': hole_polygons,
        'point_depths': aligned_relative_values,
        'relative_depth': relative_value,
        'lines': polylines, 'source': 'pixel',
    }],
    'warnings': public_messages,
    'assumptions': {'depth_metric': False, 'depth_source': model_source},
}
```

二维坐标各轴独立归一化到 0..1000。`point_depths` 与 `points` 一一对应，`holes` 表达掩码空洞。未确认轮廓的实体保留语义位置，但使用 `points=[]/solid=False`，不允许下游编造矩形填满。

`source` 记录像素、色调深度或语义草稿来源；它不表示语义正确。`depth` 是粗层级，`relative_depth` 是可见像素的相对远近，均不是真实距离。天空、雾、开口、水面和视觉效果不生成实心结构；人物遮挡地面不应自动变成地板洞。

旧 `analysis` 只含 `version/regions/person_bbox`，标签映射为原 `kind`，草稿来源映射为 `boundary_draft`。需要语义分类的几何消费者读取 `structure.category`，不通过旧 `kind` 猜测对象类型。

## 状态与数据隔离

`GET /api/state` 可包含 `inventory/evidence/structure`。`evidence` 包含 `sketch_png_base64/depth_png_base64/source/metric=False`。字段缺失时前端隐藏证据区；输入改变清除旧证据，重连不重复分析。

检查点使用统一信封，几何改动可直接消费结构数据而无需重跑模型。UE 只收到三维基本体、摆放参数与任务 ID，不收到图片、提示词或模型产生的代码。

本机原图、检查点、运行日志、关卡信息、模型缓存与 API 配置不属于公开源码。蒸馏样本必须经显式审阅流程导出，不能直接复制运行缓存。技术回归使用合成图形与注入后端。
