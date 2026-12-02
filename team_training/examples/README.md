# 合成图片/方案配对范例

`synthetic_platform.sample.json` 可直接通过 `training_samples.validate_sample`。其图片引用是占位，运行下面的显式命令才会在本地生成配对合成 PNG；源码不附真实图片或训练结果。使用默认 `pending` 时不能导出训练数据。

```text
python team_training/examples/create_synthetic_example.py --output-root datasets/team_format_example
```

检查已知几何的合成图后，可使用显式选项生成 `accepted` 的接口试验数据：

```text
python team_training/examples/create_synthetic_example.py --output-root datasets/team_format_accepted --accept-synthetic
python tools/export_distillation.py --dataset datasets/team_format_accepted --output exports/team_format_example
```

脚本使用 Python 标准库生成 512×384 等距示意图，不读取外部图片，不联网，不执行训练或 UE 操作；不覆盖已有输出。生成的样本保留唯一的固定示例 ID，因此复制为真实样本时必须创建新的 UUID。示例只含一个 validation 样本，没有 train 或独立 holdout；导出验证不能证明训练质量。

合成示例由本项目创建，可用于复制、修改和格式验证；其许可不代表真实团队图片或教师答案已获得再分发授权。数据授权、教师版本、分组计数等记录在数据集根目录的独立 manifest，Sample v1 本身不接受额外字段。

`synthetic_composition.sample.json` 是同一合成图的原生骨架 Sample v2 范例，使用 `distillation_dataset.validate_distillation_sample` 校验。模型目标只描述大体构图，不含完整 UE transforms；人物尺度/相机假设在独立 metadata。此处相机值只是解码接口的假设，合成等距图不对应已标定的透视相机。要试验骨架导出，可将该文件作为唯一的 `samples/*.json`，显式审核后使用 `--supervision-target composition_skeleton_v1`。不要把两份示例当成两张独立训练图。

2026-11-20 已实际校验两种样本格式，并用本地合成图分别导出旧 Plan 与原生骨架 JSONL；两次均为一个 validation 样本，未执行训练。
