# 构图骨架离线训练

新监督目标是 `composition_skeleton_v1`。模型读取图片并输出主要群组、图像轮廓、中心线、前中后景和连接关系；三个精细度档位共享同一份答案。相机、参考人物、厘米尺度和 UE primitive transform 由后续规则处理。骨架字段见 [构图契约](composition_contract.md)。

## 数据与划分

原生样本使用整数 `version=2`，必填 `sample_id`、`image_ref`、`instruction`、`composition_skeleton`、`review`、`split`；可带独立的 `composition_metadata` 和 `scene_group`。`sample_id` 是 32 位小写 UUID hex。公开字段示例见 [合成构图 Sample v2](../team_training/examples/synthetic_composition.sample.json)，仅演示契约。旧 Sample v1 可额外携带一份已查看原图并审核的 `composition_skeleton`；仅有旧方案的 transforms 不能产生新监督。

`scene_group` 对同一场景的多视角、裁剪和再编码保持一致，并将整组分到一个 split。导出与训练入口都重新核验图片内容，阻止同图和同场景跨 train/validation/test；无损再编码按解码像素去重。有损再编码、网络缩图和类似视角仍需图片比对与人工分组。对同图三档的相同骨架，导出器只保留一个训练权重；互相冲突的骨架必须显式选择审核版本。

先完成第一批独立审核、训练和未见场景验收，再处理新批次。最终合并数据时保留既有验证/测试场景归属，重新检查新旧图片是否同源。验证集用于挑选 checkpoint；测试集只用于最终评价。

```text
python tools/export_distillation.py --dataset datasets/composition_batch --output exports/composition_batch --supervision-target composition_skeleton_v1
```

输出仍采用 `qwen_vl_messages_v1` JSONL，但记录与 manifest 声明新监督目标、版本、跨档共享和完整答案。只导出 accepted 图片样本，不复制图片、相机 metadata 或私有来源字段到模型答案。图像锚点中整数值写成整数，减少 `.0` 的无效 token。

模型监督与推理共用 `composition_contracts.validate_model_composition_skeleton`：3–8 个主要组、整数图像锚点，以及 `DEPTH_SCALE_VALUES`/`THICKNESS_SCALE_VALUES` 的短数值词表。导出与训练预检直接拒绝词表之外的答案，不自动四舍五入教师证据。独立几何编辑仍使用较宽的 `validate_composition_skeleton`，不受模型生成词表限制。

## DeepSeek 等教师数据

教师可以使用不同模型。以下工具接收本地 JSONL 或 JSON 数组中的 OpenAI 风格 `messages`，以及 `conversations` 的 human/gpt 对话。每条记录需有一个相对 `image_ref` 或 `images`，最后一个 assistant 答案必须是完整 JSON 骨架，或对象中明确的 `composition_skeleton` 字段。

```text
python tools/import_composition_data.py --input datasets/composition_batch/annotations.jsonl --dataset datasets/composition_batch --output datasets/composition_batch/samples --accept-reviewed
```

省略 `--accept-reviewed` 时保持 pending，待图文对应关系和场景分组审核后再接纳。工具只转换标注文本，不导入、合并或执行教师模型的权重。仅有分析文字或旧完整方案，需要观察原图后重新标注骨架。

## 小样本起始参数

RTX 5060 8 GB 的起始配置：NF4 QLoRA；只训练语言 attention 的 q/v LoRA；rank 8、alpha 16、dropout 0.05、学习率 3e-5、2 个均衡洗牌 epoch、gradient accumulation 2、10% warmup 和 cosine 衰减。视觉编码器、projector、完整基座参数均冻结。约 20 个 train 图片时，2 epoch 是 40 次图片监督、20 次 optimizer update。

原始 Qwen3-VL-4B 基座必须已在本地。新目标从干净基座建立 fresh adapter，实际训练前校验已固定基座的 config 和两份权重 shard SHA。`--resume-adapter` 仅用于同目标、同数据的中断续跑，不能继承旧完整方案 adapter；新增或纠正数据后的新实验应从干净基座重新训练。训练与合并均为 local-files-only，不调用公司接口或下载模型。

```text
.packaging/training/venv/Scripts/python.exe tools/train_distillation.py --model .packaging/training/base_model --dataset exports/composition_batch/train.jsonl --dataset-root datasets/composition_batch --output .packaging/training/composition_batch --epochs 2 --gradient-accumulation 2 --learning-rate 3e-5 --lr-schedule cosine --warmup-ratio 0.1 --lora-dropout 0.05 --max-pixels 262144 --min-pixels 65536 --image-max-edge 768 --max-length 8192 --loss-chunk 64 --require-holdout --generation-max-seconds 180 --max-seconds 7200
```

先在同一命令后加 `--prepare-only`，使用真实本地 processor 检查每图总 token 数、答案监督 token 数和 assistant 边界。全答案含结束 token 都参与监督，超过显式 max-length 的样本直接报错，不裁掉答案尾部。图片缩放是 RGB Lanczos；骨架模型的安装清单保留训练时图片预算，推理时应使用一致预处理。

`validation.jsonl`、`test.jsonl` 默认读取 train.jsonl 同目录；也可显式传 `--validation-dataset`、`--test-dataset`。每个 epoch 评价验证 loss 并保留最佳 adapter，可用 `--eval-steps` 修改频率、`--early-stopping-patience` 停止持续退化的训练。`--skip-generation` 只跳过生成验证，不跳过独立 teacher-forced loss。生成上限默认取最长完整答案加 256 token；`--holdout-generation-limit` 控制每个独立 split 生成数量。

## 证据与发布

私有 run 报告区分 optimizer step、图片监督次数和最终选中的 checkpoint，记录各图片出现次数、参数真实变化、frozen vision/projector、基座/数据/adapter 校验值、训练与独立验证 loss、生成 JSON/契约合法性、重复 16-gram 比例和 token-limit 是否到顶。较低训练 loss 或合法 JSON 不能代替对未见图的构图、连通性、支撑和三档投影验收。

合并与转换保留监督契约，转换需使用新名字：

```text
python tools/merge_distillation.py --model .packaging/training/base_model --adapter .packaging/training/composition_batch/adapter --output .packaging/training/composition_batch_merged
python tools/convert_distilled_model.py --merged-model .packaging/training/composition_batch_merged --output .packaging/training/composition_batch_gguf --model-name virtual-composition-skeleton:1.0-batch1
python tools/install_distilled_model.py --offline-root dist/offline_bundle --model-gguf .packaging/training/composition_batch_gguf/distilled-q4_K_M.gguf --adapter .packaging/training/composition_batch/adapter/adapter_model.safetensors --training-report .packaging/training/composition_batch/run_manifest.json --model-tag 1.0-batch1
```

骨架安装到独立 `virtual-composition-skeleton` 模型系列及 `.local_ai/distillation/composition_manifest.json`。原 `virtual-scene-translator` 和其 `manifest.json` 保留兼容。`load_runtime(base)` 及 `load_runtime(base, "translation_plan_v1")` 都读取旧模型；新的 `CompositionVision` 显式调用 `load_runtime(base, "composition_skeleton_v1")`，只读取新模型。页面默认选中构图入口；底层加载器的默认值继续兼容旧完整方案契约，两个输出契约不会混用。

离线试验版名称为 `1.1-composition-pilot`，与模型自身的版本标签分开。包内模型数量、文件字节数、训练图片/步骤和可用状态必须来自实际安装清单及权重校验，不能从版本名称或预检成功推断训练完成、独立图效果达标。

安装后的本地验收使用 accepted 匿名 Sample 数据集，先检查完整数据的同图/同 scene 跨 split 泄漏，再优先选取不同 scene。工具仅启动自己管理的本地引擎，每例请求一次骨架，不发送到 UE；超时结束本轮，最终回收自有引擎。

```text
python tools/evaluate_composition.py --bundle dist/offline_bundle --dataset datasets/composition_batch --split test --limit 5 --output .packaging/evaluation/composition_batch --max-seconds 300
```

`--bundle` 是含 `.local_ai` 的离线包根目录，`--dataset` 是含 `samples/` 与图片的原始数据集根目录；`--max-seconds` 限制每例模型请求总时长。输出必须是新建的私有目录，可放项目 `.packaging/` 或项目与离线包之外。每例保存原始输出、骨架、fit、preview 或受限失败证据，不复制图片。`summary.json` 仅包含匿名编号、token、耗时、schema/geometry 检查与场景计数；视觉质量保持 `unreviewed`，须对照原图人工评审。

## 应用接入与缓存切档

`Application(composition_backend=CompositionVision(...))` 为页面默认的 `analysis_provider="composition"` 建立独立入口。快速、平衡、精细共享同一骨架模型、系统提示和推理预算（8192 上下文、3072 输出 tokens），只在规则展开时分档；旧 `distilled` 入口继续消费完整方案模型，其分档预算只适用于旧入口，见 [ANALYSIS_MODES.md](ANALYSIS_MODES.md)。原图尺寸、要求与参考身高属于调用者，相机/人物 `composition_metadata` 不进入模型监督答案。

分析结果保存 `composition_skeleton`、`composition_metadata`、`composition_fit`、`plan` 与 `analysis` 检查点。`web/composition.js` 在原图叠加及线稿中保持开口、`spine`、`focus` 和群组角色，独立的“体块投影”页签显示规则场景投影。状态附带 `composition_projection=[{id,points,outline}]` 和 `preview_kind="composition_skeleton"`。生成只发送已经检查的 `plan.scene`，保留规则 fit，不再次拟合。

`POST /api/composition/convert` 接受 `{analysis_id,coarseness}`，对当前缓存骨架重新展开规则体块，不再次模型推理；返回 202 和新 `job_id`，成功后它成为新的 `analysis_id`，旧 ID 过期。转换失败保留之前有效目标与方案。只有精细度变化可使用该接口，修改图片、要求或参考尺度应重新分析。`GET /api/environment` 增加 `composition` 快照，旧 `distillation` 字段保持兼容。

构图初始估时按 `composition_auto` 的快速/平衡/精细为 180/240/300 秒、`composition_cpu` 三档均为 600 秒；相同模型输出先验与不同规则尾部成本分开。缓存切档不记入推理耗时历史。有限输出、重复群组或数值失控失败保留 `inference_failure`，不自动重试。页面经审核导出新构图结果时使用原生 Sample v2，包含骨架及独立 metadata，图片字节和完整方案不进入新监督。

公开 Git 只包含接口、规则、文档、合成测试与匿名结果。真实图片、教师答案、完整 run、adapter、HF 权重、GGUF 和私人路径留在忽略目录；安装清单只有匿名运行计数、预处理参数与权重校验值。
