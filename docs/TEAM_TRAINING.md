# 团队图片训练交付与接收

本页约定 DeepSeek 等教师输出怎样变成可校验、可审核的场景样本。私有接收记录使用 `not_found`、`received` 和 `validated` 表达核查、接收和格式验证状态。

## 团队目录约定

同事可在私有协作目录中按 `team_training/<匿名贡献者>/<批次>/` 新增独立批次。公开 Git 保留脱敏说明和合成格式范例。真实截图、教师答案、模型权重、接收记录和完整推理日志保存在私库或 Git 忽略的 `datasets/`、`.packaging/`，通过已授权的渠道交付。

一批交付至少包含以下材料：

| 文件 | 用途 |
| --- | --- |
| `README.md` | 数据来源、教师模型名称/版本、生成方法、数量、需要接入的任务 |
| `manifest.json` | 匿名批次 ID、样本数量、各 split 数量、图片/标注授权和再分发范围、数据是否脱敏 |
| `samples/*.json` | 一图一份 Sample v1；图片路径相对于本地数据集根目录 |
| `images/` | 本地配对图片；提交源码时排除，引用名使用匿名 ID |
| `receipts/*.json` | 接收方新增的状态、核查范围、格式错误与下一步，不改原始结果 |

`manifest.json` 是独立的交付元数据，不把许可证、路径、密钥或日志塞进严格校验的 Sample/Plan。数据许可应明确图片和教师答案能否用于训练、内部使用及再分发；模型许可证不自动覆盖输入图片。

## 可直接校验的格式

入口是 [Sample v1](DISTILLATION_DATA.md)，其中 `plan` 必须通过 [TranslationPlan v1](TRANSLATION_PIPELINE.md) 校验。可复制 [合成样本 JSON](../team_training/examples/synthetic_platform.sample.json)，再使用 [合成配对示例](../team_training/examples/README.md) 验证本地导出链路。

教师最终答案必须是完整 JSON 方案：厘米单位、局部 X 向前/Y 向右/Z 向上，完整 Cube/Cylinder 的中心、尺寸、旋转，以及合理的连续地面和支撑。分析文字、二维框、Markdown 围栏、推理过程或 Python 代码不能直接当作场景方案。无法推断的深度/背面尺寸写入 `assumptions`，不要把未知量伪装成测量值。

```python
import json
from pathlib import Path
from training_samples import validate_sample

sample = json.loads(Path("datasets/team_batch/samples/anonymous.json").read_text(encoding="utf-8-sig"))
sample = validate_sample(sample)
```

字段校验通过后，接收方检查图片许可、隐私、画面与几何对应关系，再显式改成 `review="accepted"`。同一原图的裁剪/重编码/答案修订保持同一个 `train`、`validation` 或 `test` 分组，避免数据泄漏；重复原图只选一个教师版本。

```text
python tools/export_distillation.py --dataset datasets/team_batch --output exports/team_batch_v1
```

导出器生成 `qwen_vl_messages_v1` 的 `train.jsonl`、`validation.jsonl`、`test.jsonl` 与 manifest，答案使用统一系统提示并将 `source` 规范为学生的 `local`。输出不复制图片。DeepSeek 可以作为教师来源；不能据此把任意 DeepSeek 训练 checkpoint 当作当前学生模型可安装的权重。训练权重另须交付底座/架构、训练配置、adapter 或合并状态、文件哈希、许可及独立未见场景评价。

## 新构图骨架交付

构图训练可直接交付 `composition_skeleton_v1`，示例见 [合成骨架样本](../team_training/examples/synthetic_composition.sample.json)。模型答案只含 `version`、`summary`、`focus`、`groups`、`links`；坐标是图像归一化 `0..1000`，保留 3–8 个主要群组及引导/框景/连接关系，角色、图标与 HUD 不生成几何。路径和桥需连接的 `spine`；开口使用 `negative_space`，水面使用 `water` 薄层群组；距离和厚度比例表达粗略体量，不等同于真实测量。

原生样本使用整数 `version=2`，字段为 `version`、`sample_id`、`image_ref`、`instruction`、`composition_skeleton`、`review`、`split`，可另带 `composition_metadata`（相机和参考人物假设）与 `scene_group`（同源场景分组）。先用 `distillation_dataset.validate_distillation_sample` 校验，再审核为 accepted。旧 Plan 可以保留在原格式；构图答案须实际观察图片后独立标注，不能仅从旧三维 transforms 反推视觉意图。

```text
python tools/export_distillation.py --dataset datasets/team_skeleton_batch --output exports/team_skeleton_v1 --supervision-target composition_skeleton_v1
```

## 用不同显卡训练后的参数交付

显卡型号可以不同，但要使用同一个学生底座、骨架目标版本和系统提示。当前学生为 `Qwen3-VL-4B-Instruct`，教师可以是 DeepSeek；教师的 checkpoint 不能直接装进这个学生。建议同事先交付可审核骨架样本，再统一合批训练。独立训练的多个 LoRA 不能简单相加，优化器状态也不能直接合并。

若交付自己训练的结果，在批次目录提交脱敏参数摘要，权重和完整日志另行私有交付。摘要至少包含：底座 revision/权重哈希、`output_contract`、系统提示哈希、LoRA rank/alpha/targets、学习率/轮数、图片像素预算、按场景划分的样本计数、所选 checkpoint、adapter/GGUF 哈希和独立测试结果。示例见 [参数摘要范例](../team_training/examples/training_summary.example.json)。范例中的空值必须替换为真实记录，不能作为已训练证据；实际安装仍核验训练报告、权重文件与冻结视觉模块条件。

接受状态依次为 `received → validated → trained → runtime_checked → human_accepted`。`runtime_checked` 只说明本地链路实际运行；视觉质量由最后一步单独验收，不自动升级状态。

## 无法使用时怎样留言

在贡献者原目录新增接收记录，写出所查 commit 和文件路径、`received`/`incompatible` 等真实状态、匿名样本 ID、缺失字段或不兼容原因，并链接本页的合成范例。保留原文件和目录，不替换教师答案，不写“已训练成功”或“效果达标”，除非已经实际完成训练和评价。

公开记录不包含原图、base64、私人文件名、绝对工作目录、公司接口/网关、token、key 或完整日志。结构合法只能证明能被程序读取；合成范例只验证接口，不能证明真实景观重建能力。
