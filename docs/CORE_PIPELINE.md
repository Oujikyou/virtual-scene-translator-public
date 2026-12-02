# 虚拟场景翻译器：核心流程

目标是把图片与自然语言要求转为可检查的场景方案，再生成 UE5 中可编辑的 Cube/Cylinder。图片理解、空间规划、生成执行和蒸馏样本管理分别由独立模块负责。

```mermaid
flowchart LR
    Input[图片与自然语言] --> Compose[构图骨架模型]
    Compose --> Skeleton[三档共享骨架]
    Skeleton --> Rules[按档位规则展开]
    Rules --> Plan[统一场景方案]
    Input --> Analyze[兼容本地或 API 分析]
    Analyze --> Evidence[对象 轮廓 深度证据]
    Evidence --> Spatial[空间转换]
    Spatial --> Plan
    Input --> FullPlan[旧完整方案模型]
    FullPlan --> Plan
    Teacher[导入教师场景方案] --> Plan
    Plan --> Preview[用户检查]
    Preview --> Validate[数据校验]
    Validate -->|用户点击生成| UE[单次 UE 任务]
    UE --> Result[取得结果后结束]
    Plan --> Review[显式样本审阅]
    Review --> Export[合格样本导出]
```

统一方案接口见 [TRANSLATION_PIPELINE.md](TRANSLATION_PIPELINE.md)，蒸馏样本接口见 [DISTILLATION_DATA.md](DISTILLATION_DATA.md)。导入教师方案复用生成管线；导入或分析不会自动生成关卡、自动采集图像或启动训练。

## 构图骨架入口

`1.1-composition-pilot` 的页面默认使用独立 `analysis_provider="composition"`。`Application` 通过 `composition_backend=CompositionVision(...)` 调用 `analyze_skeleton`，返回 `(skeleton, metadata, plan, fit, analysis_preview)`。新模型系列为 `virtual-composition-skeleton`，安装契约为 `composition_skeleton_v1`；旧 `analysis_provider="distilled"` 仍由 `DistilledVision` 返回完整场景方案。两个入口使用各自安装清单与输出校验，不混用权重。三档及旧入口的预算边界见 [ANALYSIS_MODES.md](ANALYSIS_MODES.md)。

骨架模型只识别一次主要群组、原图锚点、中心线、前中后景和连接关系。快速、平衡、精细共享相同模型、系统提示、8192-token 上下文与 3072-token 输出预算；推理输出通常为 3–8 个主要群组，档位只改变后续规则体块细节。相机与参考人物 metadata 位于骨架外，原图尺寸、用户要求及参考身高以调用者输入为准，不能被模型方案文字覆盖。

构图预览直接保留骨架的 `outline/spine/focus/category/role`，开口保留 `kind="opening"`、`solid=false`，不经过会丢掉这些字段的旧 `validate_analysis`。`web/composition.js` 在原图叠加或线稿中绘制大轮廓、中心线和视觉中心，单独的“体块投影”页签显示 `composition_projection`，即规则场景按同一相机假设的投影，便于对照原图锚点。线稿与投影都需要用户检查，不能单凭合法 JSON 或体块数量判定实图还原达标。

完成分析后，`POST /api/composition/convert` 用当前 `analysis_id` 和 `coarseness` 对缓存骨架重新展开规则体块。该操作不调用模型，成功后产生新的可生成 `analysis_id`；转换失败保留之前有效的骨架、方案及档位。改变图片、要求或参考尺度仍需重新分析。缓存切档耗时不写入模型推理历史。

新模型尚未安装或输出未通过校验时，本入口明确失败，不替换为旧完整方案、原模型或 API 答案。有限输出预算、重复群组和数值失控等失败保留 `inference_failure` 检查点，不自动重试、续写或提交 UE。训练发生、资源完整与实图质量分别依赖真实清单和独立验收；版本名称不代表模型已经训练完成或效果达标。训练链路见 [COMPOSITION_TRAINING.md](COMPOSITION_TRAINING.md)。

## 离线结构分析入口

`local_vision.analyze_scene_structure` 调用 `offline_structure.analyze`，依次完成：

1. `scene_inventory.analyze_inventory` 识别主要对象、人物姿态和相对关系，使用一次本地视觉语言模型请求。
2. `depth_evidence.analyze_depth` 产生相对深度；`sketch_evidence.make_sketch` 产生明暗与结构线证据。
3. `mask_evidence.region_masks` 在语义区域内提取像素掩码，`structure_fusion.fuse_structure` 融合轮廓、空洞和相对深度。
4. 返回兼容的二维 `analysis`，通过回调保存 `inventory/evidence/structure/analysis`。
5. 用户检查结果后，空间转换生成标准三维 `scene`，统一方案记录来源、尺度和假设。

图片分析和空间计算默认不设总期限；`deadline=None`、`timeout=None`表示无总时间上限，显式期限仍供接口调用者使用。计时仅为估算；模型首输出、输出停滞和连接健康检查仍有独立检测。失败不自动重试，不自动切换到联网后端，也不自动提交 UE。

计时逻辑单独维护在 `analysis_timing`，成功历史按后端、运算方式和档位隔离。旧完整方案的精细档首次估时为 GPU 优先 15 分钟、纯 CPU 30 分钟；新骨架的 `composition_auto` 为快速 180 秒、平衡 240 秒、精细 300 秒，`composition_cpu` 三档均为 600 秒。骨架三档使用相同输出字符先验，规则尾部预算分别为 10/30/60 秒。收到稳定输出采样后按字符速率修正剩余时间，未知剩余输出量使用保守先验；校验阶段缩短尾部，速度低于预期时延长预计时间。百分比仍是估计，只有实际分析完成才为 100%；计时模块不能改变任务状态或触发请求。

旧 `distilled` 入口的精细档完整方案使用16384-token上下文与12288-token输出预算；这组预算不适用于默认构图入口。旧入口使用紧凑JSON和至多一位小数，避免旧6144预算截断。低显存协同模式为较长缓存减少4个GPU层，保留原选择CPU/GPU的入口。输出仍有有限长度预算；未完成JSON或不合法方案继续拒绝生成，不自动续写或补齐。

## 蒸馏场景方案入口

`distilled_vision.DistilledVision.analyze_plan` 校验独立已训练模型清单与资源，使用同训练数据的系统提示和RGB缩略图，直接返回 `TranslationPlan v1`。图片最长边取安装清单的 `image_max_edge`，旧清单默认384；训练的 `min_pixels`、`max_pixels` 一并记录，以便检查视觉编码预算。模型名称允许 `virtual-scene-translator` 下的独立版本标签，保留旧版清单兼容。本入口不经过对象清单解析或轮廓转几何；生成复用原任务队列，保留完整场景方案。用户要求、原图尺寸及尺度以本次输入为准，模型文字不能替换生成位置要求。

二维预览来自 `plan_preview.plan_preview` 的体块投影框，按假设视角显示，标为边界草稿；它不是原图实测剪影，也不能证明模型理解正确。没有完整合法方案时失败，不自动调用教师缓存、原模型或公司模型补答案。小样本权重及其训练报告只验证训练发生，泛化与构图质量需独立图片验收。

## 兼容分析入口说明

`local_vision.analyze_silhouette` 保留原主边候选流程：VLM 定位 → SAM 初始区域 → 主边候选 → VLM 选择已有候选 → 空间一致性检查 → 精修轮廓。候选按区域独立编号，未知编号或跨区域选择拒绝。它与离线结构入口的职责不同，不能将其第二个流程步骤误当作自动重试。

`codex_vision.analyze_silhouette` 使用用户配置的 Responses API 返回兼容二维契约。该后端的轮廓没有像素测量保证，标记为 `boundary_draft`。配置和传图边界见 [CODEX_ANALYSIS.md](CODEX_ANALYSIS.md)。

## 场景生成

`scene_spec.validate_scene` 校验所有对象后，`ue_client.call_ue` 向 `ue_bridge` 提交一次生成任务。UE 在主线程调用 `ue_blockout.generate` 创建 Actor；一批对象处于同一撤销事务，不自动保存关卡。

请求携带唯一 `request_id` 和检查时的 `expected_world`。默认以当前编辑器视口相机为原点，只跟随水平朝向；明确的世界坐标使用 `placement_mode=world`。UE 处于 Play/Simulate、关卡发生变化或已有任务时拒绝生成。

接收结果未知时保存相同任务 ID 并进入 `unconfirmed`，只查询同一任务，不重复提交。成功后结束，不附带图片推理、截图或自动调整。

## 检查点与任务状态

`application_jobs.Application` 管理单任务、日志、计时和阶段交接。`JobArtifacts` 使用 `{contract_version,job_id,stage,data}` 信封，同时保留内存副本；本机写盘失败记录警告，不丢弃已完成数据。

主要阶段包括输入、语义清单、证据、结构、二维分析、三维场景、拟合报告、UE 回执和结果。构图入口另保存 `composition_skeleton`、`composition_metadata`、`composition_fit`、`plan` 和 `analysis`；生成继续发送已有 `plan.scene`，保留构图拟合报告，不再次识图或拟合。兼容候选链另有定位、像素、候选、主边审查与指导阶段。具体枚举以 `job_artifacts.STAGES` 为准。

`GET /api/state` 返回当前状态；构图结果另含 `composition_skeleton/composition_metadata/composition_fit/composition_projection`，其 `preview_kind="composition_skeleton"`。`GET /api/checkpoints/<stage>` 读取当前阶段，尚未完成返回 404；`GET /api/environment` 增加 `composition` 公开快照并保留旧 `distillation` 字段。显式读取检查点没有模型或 UE 副作用。启动不扫描旧任务重放请求，重连只读取状态。

运行缓存可能包含原图、提示词、相机和关卡信息，只属于用户本机数据。源代码仓库、发布包和训练导出不应自动包含这些缓存。

## 质量边界

单张图不能确定真实相机、隐藏表面或绝对深度。默认空间转换采用 90° 水平 FOV、18° 向下视角及参考尺度假设；修改尺度或相机假设会改变结果。像素来源、JSON 校验通过和对象数量都不代表视觉还原成功。

验收应检查大轮廓、主要角度、前后层级、连续地面、空间开口和物体支撑。相对深度不是米制距离，缺失地形、宽泛语义框或错误分类仍可能造成碎片。教师方案与本地方案使用同一场景契约，方便比较和替换；统一接口本身不会改善视觉模型质量。

应用、HTTP、前端、模型传输和 UE 接口的责任见 [MODULE_API.md](MODULE_API.md)；开发与合成测试见 [DEVELOPMENT.md](DEVELOPMENT.md)。
