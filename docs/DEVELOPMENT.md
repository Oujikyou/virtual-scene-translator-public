# 开发与模块交接

虚拟场景翻译器保持小型、可替换模块：图片理解 → 可检查证据 → 统一场景方案 → 显式 UE 生成；蒸馏数据在独立、显式的审阅导出流程中管理。本轮接口建设不包含自动训练。

## 功能责任

| 功能 | 模块 | 交接数据 |
| --- | --- | --- |
| 应用任务、日志、计时 | application_jobs | state、job ID、检查点 |
| 本机 HTTP/session、启动身份 | local_http、app_runtime、web/api.js | 路由、请求、版本/目录身份和错误 |
| 界面与预览 | web/ui.js、web/preview.js、web/timing.js | 输入、证据、倒计时 |
| 图像输入与组合 | image_input、local_vision、offline_structure | input、analysis、structure |
| 指令单位和位置 | instruction_options | 身高、摆放模式、原点 |
| 可配置 API | company_api、company_responses、codex_vision | 私有凭据与公开分析分离 |
| 语义与编号 | scene_inventory、inventory_ids | inventory |
| 深度与线证据 | depth_evidence、sketch_evidence | 相对深度、线和预览 |
| 像素融合 | mask_evidence、structure_fusion、pixel_contours | regions、holes、sources |
| 空间转换与统一方案 | semantic_geometry、geometry_*、translation_* | scene、plan、fit |
| 显式样本审阅 | training_samples | 审阅后的训练样本 |
| UE 连接视图、传输与 Actor | ue_connection、ue_connect、web/ue.js、ue_client、native_ue、ue_bridge、ue_blockout | 独立连接状态、回执和结果 |
| 引擎与硬件 | managed_ai、gpu_runtime、ollama_transport | 资源、进程与限时输出 |
| 阶段存储与启动 | job_artifacts、app | 信封、组合依赖 |

旧分析和生成 API 保留兼容。模块只消费直接依赖的契约，不反向导入应用，不因失败自动选择另一条分析或生成路径。

UE刷新只调用`GET /api/ue`，不读取AI/Codex/蒸馏状态，不更改分析缓存、不重试生成。分析结束后单独更新UE状态，避免沿用启动时的连接状态。`/api/environment`保留旧聚合字段供兼容，新功能不得依赖它刷新UE。

桥接只在当前 UE Python 会话存活；重启编辑器后需重新执行连接命令。连接拒绝、响应超时和其他传输错误分别返回 `ue_error_code=bridge_not_running/bridge_timeout/bridge_unreachable`，旧 `ue_error` 仍保留。Play/Simulate 或生成忙碌期间只提示退出/等待，不展开重连说明，不替用户停止游戏或重新提交任务。

启动器通过`GET /api/identity`核对应用、接口版本、发行版本和资源目录；只复用同一实例。UE连接脚本仅将三个固定模块加载到`_vst_ue`专用包，不覆盖编辑器的全局同名模块。切换资源目录或桥接源码时，仅在工具自己的桥接无任务运行时停止旧连接；不关闭编辑器、不修改关卡。

## 修改接口

1. 确认字段的产生阶段、消费者、单位、可缺省性和版本。
2. 同步 schema、validator、直接消费者、检查点和前端。
3. 图片各轴独立 0..1000；场景使用厘米；角度采用 UE Rotator 度数。
4. 像素来源和模型/规则选择来源分开记录，不把来源当作质量证明。
5. 增加必要行为回归；不以固定私人图片坐标、对象数量或内部调用次数替代效果验收。

公开接口见 [MODULE_API.md](MODULE_API.md)、[STRUCTURE_PIPELINE.md](STRUCTURE_PIPELINE.md)、[TRANSLATION_PIPELINE.md](TRANSLATION_PIPELINE.md) 与 [DISTILLATION_DATA.md](DISTILLATION_DATA.md)。

## 合成测试与本机检查点

仓库测试只使用人工构造的几何、颜色图、假 transport 和临时目录，不依赖用户原图、截图衍生方案或私有工程。空间测试检查连通、支撑、开口、有限变换和投影可逆等性质。

开发排查可以显式读取本机检查点，但数据不属于公开源码：

```python
from job_artifacts import JobArtifacts
from silhouette_spec import validate_analysis

store = JobArtifacts('.local_ai/jobs')
payload = store.load(job_id, 'analysis')
analysis = validate_analysis(payload['data'])
```

读取不会恢复任务、请求模型或重提 UE。失败时先查最后完成阶段，复用可用的输入与输出；不为了取回已有数据重跑全流程。

## 必要验证

开发使用 Python 3.12 和项目声明的图像依赖。按修改范围选择相关测试，跨模块收口再执行全套：

```powershell
python -m unittest discover -s tests
node --check web/api.js
node --check web/preview.js
node --check web/timing.js
node --check web/ui.js
node tests/test_preview_evidence.js
```

这些检查不运行模型或 UE。真实验证仅在变更需要时显式执行，使用有授权的输入，记录局限并在既定验证结束后停止。

## 源码与发布边界

源码收集采用白名单。原图、文档原件、蒸馏私有数据、本机 jobs、日志、配置、认证文件、模型权重、引擎二进制、打包产物和私人实验历史均排除。

样本默认不自动采集，只有显式审阅合格的记录才用于导出；导出前仍须人工核对提示词和方案中的敏感内容。公有样例应从零构造，不能通过更换文件名把原图对应坐标伪装成合成数据。

发布依赖和模型来源应固定版本、验证 hash、保留第三方许可。低影响源码改动不自动下载资源或重建整套模型。新增前端文件同步本机静态白名单，新增 Python 模块同步源码和程序收集流程。
