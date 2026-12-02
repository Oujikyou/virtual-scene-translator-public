# 分析模式、构图骨架与旧紧凑输出

界面使用快速、平衡、精细。HTTP 的 `coarseness` 继续接受 `coarse/medium/fine`，分别对应这三档，旧调用方和恢复记录无需改枚举。

## 默认构图入口

`1.1-composition-pilot` 的页面默认使用 `analysis_provider="composition"`，由独立 `CompositionVision` 读取 `composition_skeleton_v1` 模型。快速、平衡、精细共享同一模型、系统提示和构图骨架，模型只识别一次原图中的主要群组；档位只改变规则生成的体块细节。

| 构图模式 | 模型输出 | 模型主要群组 | 上下文 / 输出上限 | 后续规则 |
| --- | --- | --- | --- | --- |
| 快速 | CompositionSkeleton v1 | 通常 3–8 组 | 8192 / 3072 tokens | 主要体块 |
| 平衡 | 同一份骨架 | 同一份群组 | 8192 / 3072 tokens | 补充树冠、坡面与桥栏 |
| 精细 | 同一份骨架 | 同一份群组 | 8192 / 3072 tokens | 增加宏观细分 |

模型不负责厘米尺度、相机和 UE transforms。原图尺寸、用户要求及参考身高由调用者提供；`composition_metadata` 另存相机与参考人物信息，不进入骨架监督答案。字段见 [构图契约](composition_contract.md)，公开样例见 [合成构图 Sample v2](../team_training/examples/synthetic_composition.sample.json)。

`composition_geometry.composition_to_plan` 按所选档位将骨架纯规则展开为统一 TranslationPlan；生成继续消费已校验的 `plan.scene` 并保留构图 fit。完成分析后，页面只修改精细度会调用 `POST /api/composition/convert`，用当前 `analysis_id` 的缓存骨架与 metadata 切档，不再调用模型。接口返回 202 与新 `job_id`；成功后它成为新的 `analysis_id`，旧 ID 过期，失败保留之前有效方案与档位。修改图片、要求或参考尺度仍需重新分析。

`web/composition.js` 在原图叠加或线稿中显示 `outline/spine/focus` 和群组角色，开口使用虚线，视觉中心使用黄色圆圈。单独的“体块投影”页签显示 `composition_projection`，用于比较规则场景与原图的大线条；它基于相机假设，不是原图实测轮廓。

## 旧蒸馏入口的分档预算

以下表格及短格式模块仅适用于 `analysis_provider="distilled"`。它们使用旧完整方案监督训练的模型，与默认构图入口的共享骨架预算分开。

| 旧蒸馏模式 | 模型输出 | 最大主块 | 上下文 / 输出上限 |
| --- | --- | --- | --- |
| 快速 | CompactScene v1 | 16 | 4096 / 2048 tokens |
| 平衡 | CompactScene v1 | 32 | 8192 / 4096 tokens |
| 精细 | 完整 TranslationPlan v1 | 96 | 16384 / 12288 tokens |

上限不是目标数量，也不是保证耗时。旧蒸馏权重仍是完整方案教师目标训练的模型；快速和平衡是新的推理格式试验，尚未专项训练或完成新图视觉验收。原本地和公司后端沿用各自既有粒度映射；上表不适用于构图入口。

## 旧蒸馏短格式模块

`compact_scene_output.py` 只管理短格式、提示词和展开器，不读取图片、不请求模型、不调用 UE。模型输出 `{"v":1,"b":[[0,x,y,z,sx,sy,sz],...]}`；0 为 Cube，1 为 Cylinder。位置和完整尺寸使用整数厘米，局部 X 向前、Y 向右、Z 向上。行末可选三个整数角度，顺序仍是 pitch/yaw/roll；省略时为零。Cylinder 的两个直径必须相等。

`compact_schema(tier)` 返回输出 JSON Schema；`compact_prompt(tier)` 返回推理提示；`expand_compact(data, *, tier, instruction, image_size, reference_height_cm)` 严格验证全部行，再返回标准 TranslationPlan。对象 ID、请求文本、图像尺寸和尺度记录由调用方填写，不要求模型重复生成。超出主块预算直接失败，不裁切场景。

`fine_plan_output.py` 管理精细输出约束。精细继续保留完整场景、尺度换算、空间合法性检查和投影流程；模型输出改为有界整数厘米和整数角度，说明文字限长，防止数值与说明不必要膨胀。它不自动合并或删除模型生成的体块。

`DistilledVision.analyze_plan(..., coarseness='fine')` 根据模式选择输出契约和推理预算；`application_jobs.py` 显式传入界面选择。短格式展开后，所有模式统一执行 `validate_plan → validate_spatial_plan → plan_preview`。生成阶段仅消费已校验的 `plan.scene`，UE 桥接与执行代码无需了解模型输出格式。

## 失败与时间估算

构图入口的 `composition_vision.make_composition_guard` 检查重复群组 ID、相同轮廓包络、主要群组超限与数值精度失控；它不使用旧体块的重复几何判据。上下文和输出预算三档固定，长度中断或骨架校验失败均拒绝生成。

旧蒸馏请求单独启用重复几何检测：忽略 ID，相同形状、位置、尺寸和旋转连续出现多次时停止；正常同形物体位于不同位置不触发。其他模型请求不默认启用旧几何检查。`ollama_transport.InferenceOutputLimit` 在长度中断、本地内容安全上限或输出 guard 失败时保留有界原文和结束元数据，不续写、不补 JSON、不提交 UE。应用层将其保存为本地 `inference_failure` 检查点，诊断摘要来自 `inference_diagnostics.summarize_partial_output`。原文不进入普通状态响应，也不进入发布包；摘要只是收到的文字计量，不能单独证明图片理解错误。

构图入口的初始估时按 `composition_auto` 的快速/平衡/精细为 180/240/300 秒，`composition_cpu` 三档均为 600 秒。三档使用相同输出量先验，仅规则尾部预算为 10/30/60 秒；缓存切档使用纯规则估时，不写入模型推理历史。旧蒸馏入口另用 `distilled_auto/distilled_cpu` 的分档历史与输出量估算。时间只是估计，成功必须收到并验证完整方案。

## 验证边界

自动回归用合成数据验证骨架契约、共享推理预算、纯规则切档、失败保存及现有 UE 提交契约；旧短格式另验证整数与预算约束和零旋转展开。视觉效果需要原图和参考镜头人工验收。可解析、合法或运行更快不能代替未见图片的构图、连通性与空间还原验收。
