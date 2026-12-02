# 虚拟场景翻译器：蒸馏样本接口

样本层只建立可审阅的数据接口，不自行执行训练，也不自动采集图片。独立训练、模型合并和部署由工具脚本显式执行。图像理解与场景方案生成使用统一 `TranslationPlan v1`；具体接口见 [TRANSLATION_PIPELINE.md](TRANSLATION_PIPELINE.md)。

## 样本流程

1. 使用自己的图片和要求得到场景方案，或导入教师提供的方案。
2. 显式创建样本；初始状态为 `pending`，不能进入训练导出。
3. 人工检查轮廓、连续地面、连接关系、尺度假设和隐私内容。
4. 将样本标记为 `accepted` 或 `rejected`；仅 `accepted` 可导出。
5. 人工指定 `train`、`validation`、`test`，同一原图的变体保持在同一分组。接口不会自动分配，避免把同一场景混入训练和验收。

```python
from training_samples import make_sample, validate_sample, export_sample

# plan 已通过 translation_contracts 的校验。
sample = make_sample(plan, image_ref="images/synthetic.png")
sample["review"] = "accepted"  # 完成人工检查后显式确认。
sample["split"] = "validation"
sample = validate_sample(sample)
training_json = export_sample(sample)
```

`export_sample` 返回 JSON 字符串，不写文件、不发送网络请求、不执行 UE 命令。调用方自行选择保存位置。

## Sample v1

| 字段 | 约定 |
| --- | --- |
| `version` | 整数 `1` |
| `sample_id` | 自动生成的 32 位小写 UUID hex，不包含来源文件名或路径 |
| `image_ref` | `null` 或数据集内相对图像引用，例如 `images/synthetic.png`；只允许 PNG、JPEG、WebP |
| `plan` | 通过 `validate_plan` 校验的统一场景方案；坐标是方案局部坐标 |
| `review` | `pending / accepted / rejected` |
| `split` | `train / validation / test`，缺省为 `train` |

图像引用统一为 `/` 分隔的相对路径；拒绝盘符、绝对路径、URL、父目录穿越、编码穿越和控制字符。引用不会触发文件读取。`image_ref=null` 可用于暂未绑定图片或文本场景的方案；要作为图片训练样本使用，需要之后显式绑定经过审核的图像。

## 数据边界

样本只包含上述字段，未知字段一律拒绝。不会从任务状态复制原图 bytes/base64、实际 UE 世界路径、视口位置、生成回执、日志或凭据，也不会打包图像文件。导出结构本身不代表它可以公开分享。

`instruction`、`assumptions` 和物体名称属于自由文本，图像内容也可能包含私人信息。结构校验不能证明这些内容已经脱敏；人工接受样本前必须检查这些内容，并在需要时修改图片、提示词和标签。不要把未经审核的真实项目截图、私有坐标或凭据加入公开数据集。自动导出不提供“已彻底脱敏”的保证。

源码仅提供合成测试案例，不附带真实参考图片、衍生答案或训练数据集。`tools/export_distillation.py` 显式将已接受图像方案导出为 Qwen-VL messages JSONL，统一训练与推理的系统提示，将教师来源规范为学生的 `local` 输出。重复原图和跨分组原图哈希拒绝导出；裁剪等变体由人工保证同组。

`tools/train_distillation.py` 执行独立语言层 QLoRA，冻结视觉模块、只监督完整答案、不截断坏JSON。`tools/merge_distillation.py` 合并权重，`tools/convert_distilled_model.py` 转换量化，`tools/install_distilled_model.py` 根据实际训练记录安装独立模型。`distilled_vision.py` 直接输出标准方案，生成沿用现有UE管线；预览是体块投影，非实测剪影。训练和评价资料只保留本地，资源清单只含匿名训练计数、版本及权重哈希。数据规模及未见场景验收见 [DISTILLATION_ROADMAP.md](DISTILLATION_ROADMAP.md)。
