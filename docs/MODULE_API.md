# 虚拟场景翻译器：模块与 API

本文记录应用、分析、空间、生成和训练数据的边界。旧入口保留兼容；新统一方案见 [TRANSLATION_PIPELINE.md](TRANSLATION_PIPELINE.md)，样本接口见 [DISTILLATION_DATA.md](DISTILLATION_DATA.md)。

`GET /api/ue`返回`{ue, ue_error?, connect_command}`，只检查UE桥接，不读取分析服务或任务状态。`GET /api/identity`返回`{application, api_version, version, resource_root}`，用于启动器核对当前服务身份；路径仅在本机运行时生成，不写入公开源码。旧`/api/environment`的UE字段保持兼容。

`ue_connection.connection_snapshot(bridge_request, root)`组合UE连接视图；`ue_connect.connect(root)`在编辑器中加载固定三个模块到专用`_vst_ue`包。桥接health的可选`bridge_module`只允许`ue_bridge`和`_vst_ue.ue_bridge`，原生命令仍仅支持refresh/pump，不接受模型代码。

`AdaptiveTiming.observe(message, elapsed, stage)` 只观察既有进度；`snapshot(estimate, source, elapsed, stage, status)` 输出计时状态，增加 `estimate_revised`、`output_chars` 和可空 `output_chars_per_second`。`estimate_source` 支持 `initial/history/output_rate/stage/extended`，缓存规则切档另使用 `rules`。它不访问 UE、模型或图片，不执行取消/重试。旧完整方案成功耗时用 `distilled_auto/distilled_cpu` 隔离，新骨架用 `composition_auto/composition_cpu`；骨架三档统一输出先验，`rule_seconds` 只调整规则尾部估时。

## 应用与基础模块

| 模块 | API 与责任 |
| --- | --- |
| `app.py` | 启动、组合依赖、浏览器与自有进程生命周期 |
| `application_jobs.py` | `Application`；独立 `composition_backend` 与 `distilled_backend`、单任务、阶段缓存、`submit_composition_conversion` 和显式生成 |
| `local_http.py` | `LocalServer/make_handler`；本机路由与静态文件白名单 |
| `image_input.py` | `image_dimensions`；PNG/JPEG 与尺寸校验 |
| `instruction_options.py` | `parse_instruction_options`；明确尺度、摆放与单位解析 |
| `job_artifacts.py` | `JobArtifacts.checkpoint/load/list_stages`；版本信封、内存副本与原子写盘 |
| `company_api.py` | `get_configuration/snapshot/configure`；私有 Key 与公开状态分离 |
| `company_responses.py` | `run_analysis`；一次 Responses SSE 图片请求，完整 JSON 输出 |
| `codex_client.py/codex_vision.py` | CLI 兼容适配与统一二维 API 分析 |
| `managed_ai.py` | 工具管理的引擎与资源状态 |
| `engine_endpoint.py` | 共享 loopback 推理地址与备用端口 |
| `gpu_runtime.py` | `inference_options/resident_model_vram_mib`；物理空闲与同模型驻留预算 |
| `ollama_transport.py` | 有界 HTTP 分片读取、首输出、停滞与总期限 |
| `ue_client.py` | `call_ue/UERequestRejected`；UE HTTP、主线程 refresh/pump 和明确拒绝 |
| `ue_bridge.py/ue_blockout.py/native_ue.py` | 队列、固定主线程命令、可撤销 Actor 批量创建 |

本地推理默认端口 11435，无法绑定时尝试 11436/21435；不接管其他服务，不修改系统网络设置。UE bridge 使用 loopback 8765，工具页面使用 loopback 8766。

GPU 预算为物理空闲加当前同模型可复用的驻留权重，其他进程不计入。查询失败保守选择。CPU 模式不查询驻留；策略不通过测试主动卸载模型或启动推理。

## 分析与空间模块

| 模块 | API 与责任 |
| --- | --- |
| `local_vision.py/offline_structure.py` | `analyze_scene_structure/analyze`；离线组合与共享期限 |
| `composition_vision.py` | `CompositionVision.analyze_skeleton`；新骨架模型一次推理，返回骨架、metadata、方案、拟合报告与预览 |
| `composition_contours.py` | `refine_composition(raw,skeleton,model_root,on_progress)`；共享一次本地掩膜编码，确认实体轮廓并简化至8点，返回骨架和来源报告；不调用语言模型或UE |
| `composition_partition.py` | `partition_composition(raw,skeleton,on_progress)`；快速模式CPU宏观明暗/长边线分区，返回规则骨架与开放显示边线；不改训练目标，缓存于 `composition_partition` |
| `composition_contracts.py` | `validate_composition_skeleton/validate_composition_metadata`；图像构图与相机/参考尺度独立校验 |
| `composition_geometry.py` | `composition_to_plan/composition_camera`；三档共享骨架、纯规则体块展开及同相机投影 |
| `distilled_vision.py` | `DistilledVision.analyze_plan`；兼容旧完整 `TranslationPlan v1` 模型，不消费新骨架权重 |
| `distilled_runtime.py` | `load_runtime(base, output_contract=None)`；默认旧完整方案，新骨架显式指定 `composition_skeleton_v1` |
| `scene_inventory.py` | `analyze_inventory/inventory_schema/validate_inventory`；主要语义、姿态、框和关系 |
| `inventory_ids.py` | `normalize_split_ids`；不同重名对象唯一编号和歧义关系过滤 |
| `depth_evidence.py` | `analyze_depth`；真实相对深度证据 |
| `sketch_evidence.py` | `make_sketch/extract_region_lines`；明暗与结构线 |
| `mask_evidence.py/structure_fusion.py` | `region_masks/fuse_structure`；区域像素与结构交接 |
| `vision_semantics.py/vision_contracts.py` | 兼容定位、主边候选选择、schema 和校验 |
| `pixel_contours.py` | `prepare_mask_context/extract_region_contours`；SAM 编码、区域匹配与精修 |
| `boundary_candidates.py` | `generate_boundary_candidates`；各区独立编号的开放候选 |
| `boundary_quality.py` | `correct_boundary_choices`；覆盖、方向和支撑一致性 |
| `contour_guidance.py/contour_cleanup.py` | 正负提示、实体侧、去噪与多边形简化 |
| `silhouette_spec.py` | `validate_analysis/analysis_to_scene`；兼容二维与几何组合 |
| `semantic_geometry.py` | `structure_to_scene/structure_camera/inspect_structure_fit`；语义几何与相机假设 |
| `geometry_*.py` | 地面、墙、物体、投影与支撑规则 |
| `scene_spec.py` | `validate_scene/validate_vector`；UE 共享的严格三维契约 |

结构契约详见 [STRUCTURE_PIPELINE.md](STRUCTURE_PIPELINE.md)，构图契约见 [composition_contract.md](composition_contract.md)。`1.1-composition-pilot` 的页面默认使用 `analysis_provider="composition"`；骨架三档共用模型、系统提示、8192-token 上下文与 3072-token 输出预算，档位只进入规则展开。统一场景方案独立于图片后端和 UE；教师或构图入口已经给出完整 scene 时直接校验并发送，不重复拟合。

## 核心字段

| 字段 | 单位与约定 |
| --- | --- |
| `bbox/person_bbox` | `[left,top,right,bottom]`，各轴独立 0..1000，正宽高 |
| `points` | 有效闭合形体顶点，末点无需重复首点 |
| `boundary` | 有序开放主边，不使用 bbox 四边冒充主边 |
| `holes/lines` | 洞孔多边形与开放折线，全图归一化坐标 |
| `solid_side` | 绝对画面方向 left/right/above/below |
| `kind` | 旧二维契约为 ground/wall/mass/column/platform/connector；独立构图预览另保留 opening/water |
| `category` | 语义对象类别；新几何消费此字段 |
| `depth` | foreground/midground/background，非真实距离 |
| 构图 `outline/spine/focus` | 全图 0..1000 锚点；外轮廓、可空中心线与可空视觉中心，模型输出使用整数 |
| 构图 `role/links` | 群组构图职责与 leads_to/frames/connects 关系，开口保留 negative_space |
| `composition_metadata` | 原图尺寸、相机假设与参考人物尺度；独立于模型骨架，输入尺寸和参考身高归调用者 |
| `composition_projection` | `[{id,points,outline}]`，规则场景按构图相机的归一化投影；不等同于图片实测轮廓 |
| `relative_depth/point_depths` | 0..1，相对远近；逐点深度须与外轮廓对齐 |
| `source/selection_source` | 数据来源与选择来源分别记录，不代表质量 |
| `image_size` | 原图 `[width,height]`，裁剪展示不改变坐标约定 |
| `reference_height_cm` | 厘米，明确参考尺度；缺省 170 |
| `center_cm/size_cm/origin_cm` | `[X,Y,Z]` 厘米；场景 X 向前、Y 右、Z 上 |
| `rotation_deg` | `[pitch,yaw,roll]`，UE Rotator 度数 |
| Cylinder `size_cm` | `[diameter,diameter,height]`，两直径一致 |
| `placement_mode` | world/camera；默认当前编辑器视口相机原点及水平朝向 |
| `deadline` | `time.monotonic()` 绝对秒数，非 Unix 时间；默认`None`不设总时限 |

scene 为 `{'version':1,'objects':[...]}`，对象只含 `id/shape/center_cm/size_cm/rotation_deg`，shape 为 cube/cylinder。不接受可执行模型代码。

`parse_instruction_options` 返回 `reference_height_cm/placement_mode/origin_cm`；明确单位和坐标由纯规则解析，未知信息保留默认值。图片、要求或尺度修改后需要重新分析；只有精细度变化时，构图入口可以使用缓存规则切档。旧 API 显式参数保留兼容。

## 本机 HTTP 与状态

| 接口 | 行为 |
| --- | --- |
| `GET /` | 页面与本次 session token |
| `GET /api/state` | 当前状态、日志、数据、计时 |
| `GET /api/checkpoints/<stage>` | 当前阶段信封，不存在 404 |
| `GET /api/environment` | 本地引擎、UE、后端公开状态、估时与连接命令；新 `composition` 快照与旧 `distillation` 字段并存 |
| `POST /api/analyze` | 图片参数校验和单一分析任务；`analysis_provider` 为 local/codex/distilled/composition，接受后返回 202 与 job_id |
| `POST /api/composition/convert` | `{analysis_id,coarseness}`；只用当前骨架缓存规则切档，返回 202 与新 job_id，不调用模型 |
| `POST /api/generate` | 消费当前结果并显式提交生成 |
| `POST /api/plan/import` | 校验完整方案并建立新的可生成结果；不调用模型或 UE |
| `POST /api/plan/export` | 请求体为 `{}`；只从缓存构造可移植方案 |
| `POST /api/samples/export` | 明确 `review=accepted` 后导出样本；可选 `split/image_ref`；构图结果导出原生 Sample v2 骨架，旧方案仍为 v1 |
| `POST /api/company/config` | 用户 API 配置，不回传 Key |
| `POST /api/prepare` | 准备自有本地引擎 |
| `POST /api/check` | 查询已经提交的同一 UE 任务 |
| `POST /api/shutdown` | 关闭工具和自有进程 |

导入方案和样本相关新增接口以各自契约文档与实际路由为准。所有 POST 保持 Host、Origin、session token、JSON 与大小校验；不允许并发启动任务。

状态为 idle/analyzing/analyzed/generating/succeeded/failed/recovering/unconfirmed。`UERequestRejected` 表示接受前的明确拒绝；未知接收结果不能推断未创建 Actor，只查询原任务 ID。

构图分析保存 `composition_skeleton/composition_metadata/composition_fit/plan/analysis` 检查点，状态另提供同名构图字段、`composition_projection` 及 `preview_kind="composition_skeleton"`。开口、中心线与群组角色不经过旧 `validate_analysis`。生成复用现有 `plan.scene` 和构图 fit，不再推理或拟合。

缓存切档只接受当前构图结果的 `analysis_id` 和 `coarse/medium/fine`；不接受新图片、模型或其他参数。成功的新 `job_id` 同时成为新 `analysis_id`，旧 ID 过期；失败保留之前有效骨架、方案及档位。切档耗时不写进模型推理历史。输出长度、重复群组或数值失控失败保留有界 `inference_failure`，不自动重试或交给另一个模型。

`JobArtifacts` 信封为 `{contract_version:1,job_id,stage,data}`，job ID 为 32 位十六进制，stage 受固定枚举限制。内存副本不受外部后续修改影响；读写不会触发模型、自动恢复或 UE 请求。

## 前端与变更规则

`app.html/app.css` 管页面与样式；`web/api.js` 管 session/API；`web/preview.js` 管图片、主边和证据；`web/composition.js` 管构图骨架的原图锚点、中心线、视觉中心及独立体块投影；`web/timing.js` 管估时；`web/translation.js` 管方案和样本控件；`web/ui.js` 管输入、状态和按钮，并在只修改构图精细度时调用缓存规则切档。

页面初始选择构图入口。原图叠加和线稿保留图片坐标中的构图锚点；构图结果可额外选择“体块投影”，查看规则场景按假设相机得到的投影。切档不会重新请求模型，图片、要求和参考尺度变化仍需重新分析。

`ContourPreview.bindImageInput` 只在 canSelect 为真时调用 onFile；普通文字粘贴不受影响，选图不自动分析。预览使用 textContent 和有约束的 PNG 数据，不接收用户 HTML。重连不重发任务。

新增文件同步静态白名单和程序收集流程。契约变更同步 schema、校验、消费方、前端和合成测试；具体开发流程见 [DEVELOPMENT.md](DEVELOPMENT.md)。
# 三档分析接口

默认构图骨架、缓存规则切档以及旧蒸馏紧凑输出的预算和失败诊断见 [ANALYSIS_MODES.md](ANALYSIS_MODES.md)。`coarseness` 的内部枚举不变，界面名称为快速、平衡、精细；UE 消费的场景契约不变。
