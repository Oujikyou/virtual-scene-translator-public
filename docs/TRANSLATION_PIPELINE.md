# 场景翻译方案与接口

“虚拟场景翻译器”将分析后端与 UE 执行隔开。图片和自然语言先形成结构判断，再变成可校验的场景方案；教师提供的完整三维方案、本地分析结果和远端分析结果最终使用同一个方案契约。此阶段仅建立接口，不训练模型或自动收集原图。

## 核心链路

```text
图片 + 自然语言
  → 分析后端 → 结构 / 轮廓
  → prepare_translation → 场景方案 v1
  → 用户检查 → UE 桥接队列 → Cube / Cylinder

教师完整几何 → make_plan / validate_plan → 用户检查 → 同一 UE 桥接
```

教师方案直接保留完整体积和落地关系，不再经过旧的剪影转换。`reference_height_cm` 是分析时使用的尺度记录，不会再次缩放已经写好的 `scene`。已有图片分析及旧二维接口兼容保留；旧规则的几何质量不因统一接口而自动改善。

## 场景方案 v1

仅允许以下字段：

| 字段 | 含义 |
| --- | --- |
| `version` | 整数 `1` |
| `source` | `teacher` / `local` / `company`，表示产物来源 |
| `instruction` | 已使用的自然语言要求，1–4000 字符 |
| `reference_height_cm` | 参考身高，1–10000 厘米 |
| `image_size` | `[宽, 高]` 整数像素，未知或纯几何输入时为 `null` |
| `scene` | 现有 `scene_spec` v1；仅 Cube / Cylinder 及局部坐标、尺寸、旋转 |
| `assumptions` | 最多 16 条、每条最多 240 字符的估计或不确定性说明 |

坐标单位是厘米，局部 X 向前、Y 向右、Z 向上。编辑器相机位置、目标关卡、Actor 文件夹和请求 ID 属于执行阶段，不写入可复用方案。方案不容纳图片数据、文件绝对路径、接口配置、密钥、Python 代码或 UE 回执。严格字段校验有助于隔离这些信息，但自由文本中的敏感内容仍须通过发布审查。

## Python API

```python
from translation_contracts import make_plan, validate_plan

# scene 由教师或设计者提供，所有物体都是已规划的完整基本体。
plan = make_plan(
    scene,
    source="teacher",
    instruction="保留连续地面与两侧建筑，人物参考 2 米。",
    reference_height_cm=200,
    image_size=None,
    assumptions=["建筑背面是粗略估计。"],
)
plan = validate_plan(plan)
```

`validate_plan` 返回归一化副本，不修改输入；未知字段、不支持版本、无效尺度、非法基本体直接失败。两者均不读取图片、不调用模型、不执行 UE。

```python
from translation_pipeline import prepare_translation

plan, fit_report = prepare_translation(
    analysis,
    structure=structure,  # 可省略，省略时使用兼容二维转换。
    image_size=(1280, 720),
    reference_height_cm=200,
    coarseness="coarse",
    source="local",
    instruction="保留主要剪影与道路。",
    deadline=absolute_monotonic_deadline,
)
```

`prepare_translation` 只消费已有检查点。结构输入复用 `semantic_geometry`；纯二维输入复用 `silhouette_spec`。返回 `(plan, fit_report)`，二者均不包含 UE 提交。方案的 `assumptions` 记录固定视场角、俯视角、非米制深度及已检测的支撑问题。完整拟合测量保留在 `fit_report`，不会把“校验合法”当成视觉正确。

期限使用 `time.monotonic()` 的绝对秒数，默认`deadline=None`不设总时间上限。过期期限在计算前拒绝；结构转换和兼容二维转换都沿用调用方显式期限，返回前再次检查。无自动推理重试、云端回退或 UE 生成。

## 接口归属与验证

`translation_contracts.py` 管理方案字段；`translation_pipeline.py` 组合几何和拟合；分析模块不直接提交 UE；UE 执行只消费校验后的 `plan.scene`。后续训练适配器输出同一个方案即可接入执行阶段，数据审核与样本管理保持独立。

回归只使用人工构造的几何和轮廓，不依赖任何真实截图：

```text
python -m unittest tests.test_translation_contracts
```
