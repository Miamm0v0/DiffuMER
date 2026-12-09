# Mood Heist

Mood Heist 在多模态情感热身权重上训练结构化字段补全。第一版把同一份 Vibe Hard 热身权重用于关系训练和普通遮罩对照。需要改变热身数据或目标时，可以用本目录的热身入口生成新的初始化权重。

## 运行环境

在工作区根目录运行下方命令。使用与 `third_party/LLaDA-V` 兼容的 Python、PyTorch、Transformers 和 PEFT 环境。配置文件通过 PyYAML 读取。训练配置默认使用支持 BF16 的 CUDA 设备。

## 准备数据

用 `scripts/prepare_data.py` 从已获取的标注和本地媒体制作 JSONL 清单。配置中每个数据来源的路径位于 `data/mood_heist/manifests/<dataset>/`。关系训练默认读取 ECGF、Mult²EMo、CICERO 以及两组热身回放数据。

| 配置名称 | 监督内容 |
| --- | --- |
| `mer_caption_plus` | 原始 `name,reason` CSV 或 Vibe Hard 的原始描述清单 |
| `deemo` | `metadata.jsonl` 和对应片段，使用身体语言、音频与视觉线索、情绪 |
| `ecgf` | 带 `Conversation_id` 和 `Utterances` 的标注，使用目标话语的情绪与原因 |
| `mult2emo` | 本地作者标注导出，事件背景作为给定条件 |
| `cicero` | v1 带人工答案索引的问答记录，保留可能事件的语义 |

```text
python mood_heist/scripts/prepare_data.py --source ecgf --split train --input path/to/ecgf-train.json --output data/mood_heist/manifests/ecgf/train.jsonl
```

分开准备训练和验证清单，保留同一对话或视频的分组 ID。通过 `--media-root` 指定对齐后的 ECGF 视频目录，或在输入中提供显式媒体路径。Mult²EMo 的本地导出包含 `post_id`、`post_text`、`event_description`、`experienced_emotion` 和 `expressed_emotion`，可附带 `experienced_intensity`、`expressed_intensity`、`appraisal` 和 `image_path`。

清单沿用 `inputs.audio_path` 和 `inputs.audio_feature_path` 接口，可以用根目录的 `tools/extract_audio_features.py` 提取 HuBERT 特征。读取 DEEMO 视频里的音轨需要支持相应媒体格式的 Torchaudio 后端，也可以在输入中提供已提取的 WAV。训练配置中的 HuBERT 特征维度、采样率和编码器应与提取设置匹配。

## 训练

下面两条命令使用同一份热身权重。把示例中的权重路径替换为实际 Vibe Hard 热身产物。

```text
python mood_heist/scripts/train.py --config mood_heist/configs/relations.yaml --init-from-warmup outputs/vibe_hard/warmup/checkpoint-final.pt
python mood_heist/scripts/train.py --config mood_heist/configs/token_only.yaml --init-from-warmup outputs/vibe_hard/warmup/checkpoint-final.pt
```

初始化会校验基座、词表和可迁移权重。关系训练创建自己的画布和优化器。继续同一运行时使用 `--resume`，并传入本项目保存的 `checkpoint-<step>.pt` 或 `checkpoint-final.pt`。设置 `--output-dir` 可为独立种子或配置指定另一份运行目录。

运行 Mood Heist 自己的热身时，使用下面的入口。产生的 `warmup.pt` 也可传给 `--init-from-warmup`。

```text
python mood_heist/scripts/train_warmup.py --config mood_heist/configs/warmup.yaml
```

运行目录记录数据来源、权重初始化路径、验证损失和实际遮罩计数。默认配置把整字段与全部目标策略用在至少有两个标注目标的关系样本上。训练目标超过预设槽位时，脚本会报告样本和所需长度，槽位预算可在配置中按字段调整。

## 推理和评测

一般补全输入使用 JSONL，每行包含 `dataset`、`sample_id`、`inputs`、`given_fields` 和 `query_fields`。例如给定情绪并查询原因。

```json
{"dataset":"ecgf","sample_id":"example","inputs":{"text":"The speaker just heard that the event was cancelled."},"given_fields":{"emotion":"disappointment"},"query_fields":["cause"]}
```

```text
python mood_heist/scripts/infer.py --training-config mood_heist/configs/relations.yaml --config mood_heist/configs/trace_eval.yaml --checkpoint path/to/checkpoint.pt --input path/to/queries.jsonl --output outputs/mood_heist/relations/predictions.jsonl
python mood_heist/scripts/evaluate.py --mode validation --predictions outputs/mood_heist/relations/predictions.jsonl --reference path/to/validation.jsonl --output outputs/mood_heist/relations/validation.json
```

TRACE 留作最终迁移评测。官方题目模式传入 `--trace-task`、`--instructions` 和 `--media-root`，按官方说明为 `--field-mapping` 提供“查询字段名到答案 JSON 键路径”的映射。预先转换的结构化清单也可以逐条提供 `trace_field_paths`。省略映射时，原始题目模式会退回一个 JSON 答案槽位。

`evaluate.py --mode trace` 按完整官方样本 ID 导出预测并报告无效答案。官方指标需要对应的评测器。外部验证的 exact match 和 token F1 用于本地诊断。 [TRACE-Bench 任务与文件说明](https://huggingface.co/datasets/county/TRACE-Bench)
