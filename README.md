# DiffuMER

Vibe Hard 与 Mood Heist 各有一套任务代码、配置和实验记录。两个方向使用同一套 LLaDA-V 源码和音频接入组件。

| 目录 | 用途 |
| --- | --- |
| [vibe_hard/](vibe_hard/README.md) | 证据、推理和情绪的联合生成。包含训练、推理和数据工具。 |
| [mood_heist/](mood_heist/README.md) | 情感关联字段补全。包含独立热身、关系训练和 TRACE 评测入口。 |
| [common/](common/) | 两个模型共用的音频适配器。 |
| [tools/](tools/) | 共用命令行工具，目前提供 HuBERT 音频特征提取。 |
| [third_party/](third_party/) | LLaDA-V 上游源码。 |
| `data/` 和 `outputs/` | 本地数据、清单、权重和运行结果。 |

从工作区根目录执行各项目 README 中的命令。Vibe Hard 的配置继续使用根目录下的数据和权重路径。Mood Heist 的默认清单和运行产物分别放在 `data/mood_heist/` 与 `outputs/mood_heist/`。

两个项目各自维护热身设置。Mood Heist 第一版通过 `--init-from-warmup` 引用兼容的 Vibe Hard 热身权重，后续可用同一接口接入本项目的热身产物。
