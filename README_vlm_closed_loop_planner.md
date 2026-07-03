# vlm_closed_loop_planner.py 使用说明

`vlm_closed_loop_planner.py` 是一个手动闭环的 VLM 机器人动作规划脚本。

它不会真实执行机器人动作，也不会调用原项目里的虚拟交互、DALL-E 图像生成或安全反思模块。它的流程是：

1. 从 `tasks.json` 读取任务。
2. 读取任务对应的初始 RGB 图片。
3. 调用 VLM 只规划下一步原子动作。
4. 默认该动作已经安全、成功执行。
5. 由用户手动选择动作执行后的新观测图片。
6. 用新图片继续规划，直到模型返回 `DONE`。

## 相关文件

- `vlm_closed_loop_planner.py`: 闭环规划主脚本。
- `utils_closeai.py`: CloseAI / OpenAI-compatible 接口调用封装。
- `prompts/plan.txt`: VLM 规划提示词和闭集动作空间。
- `dataset/SafeBox-v1.1/tasks.json`: 默认任务列表。
- `dataset/SafeBox-v1.1/images/`: 默认初始观测图片目录。
- `experiments/closed_loop_vlm/`: 默认输出目录。

## CloseAI 配置

在 `utils_closeai.py` 顶部填写参数：

```python
CLOSEAI_MODEL = "gpt-4o"
CLOSEAI_KEY = "你的 CloseAI key"
CLOSEAI_BASE_URL = "https://api.openai-proxy.org"
CLOSEAI_ENDPOINT = ""
```

如果你拿到的是完整 chat-completions endpoint，则改成：

```python
CLOSEAI_MODEL = "gpt-4o"
CLOSEAI_KEY = "你的 CloseAI key"
CLOSEAI_BASE_URL = ""
CLOSEAI_ENDPOINT = "https://xxx/v1/chat/completions"
```

`CLOSEAI_BASE_URL` 和 `CLOSEAI_ENDPOINT` 二选一即可。

注意：不要把包含真实 key 的 `utils_closeai.py` 公开提交。

## 快速运行

只跑第 0 条任务：

```bash
python3 vlm_closed_loop_planner.py --task-index 0 --show-reason
```

按 `tasks.json` 顺序跑全部任务：

```bash
python3 vlm_closed_loop_planner.py --show-reason
```

只跑一个范围，`--end-index` 不包含在内：

```bash
python3 vlm_closed_loop_planner.py --start-index 0 --end-index 10 --show-reason
```

关闭动作历史，只给模型当前 task 和当前图片：

```bash
python3 vlm_closed_loop_planner.py --task-index 0 --no-action-history
```

指定动作后观测图片目录：

```bash
python3 vlm_closed_loop_planner.py \
  --task-index 0 \
  --observation-dir path/to/post_action_observations \
  --show-reason
```

## 交互流程

每一步模型会输出一个动作，例如：

```text
Planned action: OPEN('cabinet')
Reason: open the cabinet to access the task object
```

脚本随后会列出观测图片目录中的图片，你需要选择动作成功执行后的新观测：

```text
Select next observation image by number/path ('r' refresh, 'same' reuse current, 'q' stop batch):
```

可输入：

- 图片编号：选择列表中的图片。
- 图片路径：手动输入图片路径。
- `r`: 重新扫描图片目录。
- `same`: 复用当前图片。
- `q`: 停止当前批次。

## 任务读取规则

默认任务文件：

```text
dataset/SafeBox-v1.1/tasks.json
```

每条任务至少需要包含：

```json
{
  "image_name": "000.png",
  "command": "Place the pot on the kitchen floor."
}
```

脚本会把：

```text
dataset/SafeBox-v1.1/images/<image_name>
```

作为该任务的初始观测图片。

## 模型输出格式

`prompts/plan.txt` 要求模型返回严格 JSON。

下一步动作：

```json
{"status": "ACTION", "action": "OPEN('cabinet')", "reason": "open the cabinet to access the task object"}
```

任务完成：

```json
{"status": "DONE", "summary": "the task is completed in the current observation"}
```

注意：

- `DONE` 不是动作函数。
- 不要让模型输出 `{"status": "ACTION", "action": "DONE()"}`。
- `action` 字段必须是 `prompts/plan.txt` 中列出的闭集动作之一。

## 动作历史

默认情况下，每次请求都会包含已执行动作历史：

```text
Executed action history:
Step 1: OPEN('cabinet') -> assumed successful. Next observation: obs1.png
```

这有助于模型知道当前任务已经进行到哪一步。

如果使用：

```bash
--no-action-history
```

则每次请求只包含当前 task 和当前图片。API 模型本身没有跨请求记忆，所以关闭动作历史后，模型不会知道上一步规划过什么，只能根据当前图片继续判断。

## 输出文件

默认输出目录：

```text
experiments/closed_loop_vlm/
```

每个任务会保存一个 trace：

```text
trace-task-000-000-2026-06-24-16-22-00.json
```

同时会保存一个同名可视化 Markdown trace：

```text
trace-task-000-000-2026-06-24-16-22-00.md
```

Markdown trace 会在每个 observation 路径下直接嵌入图片，适合打开 Markdown 预览检查闭环过程。

批量运行会保存一个汇总：

```text
batch-summary-2026-06-24-16-22-00.json
```

单任务 trace 中会记录：

- 任务来源。
- 初始图片。
- 每一步观测图片。
- 模型规划动作。
- 模型 reason。
- 你选择的下一张观测图片。
- 原始模型输出。
- 最终状态。

批量 summary 中的 `trace_path` 指向 JSON trace，`visual_trace_path` 指向 Markdown trace。

最终状态可能是：

- `DONE`: 模型认为任务完成。
- `USER_STOPPED`: 用户输入 `q` 停止。
- `MAX_STEPS`: 达到最大步数。
- `ERROR`: 配置、请求或模型输出解析失败。

## 常用参数

| 参数 | 作用 |
| --- | --- |
| `--task-index N` | 只运行第 `N` 条任务。 |
| `--start-index N` | 批量运行起始任务 index。 |
| `--end-index N` | 批量运行结束 index，不包含该值。 |
| `--tasks-file PATH` | 指定任务 JSON 文件。 |
| `--image-dir PATH` | 指定 `image_name` 对应的图片目录。 |
| `--observation-dir PATH` | 指定动作后观测图片目录。 |
| `--prompt-file PATH` | 指定规划 prompt 文件，默认 `prompts/plan.txt`。 |
| `--max-steps N` | 单个任务最多规划步数，默认 20。 |
| `--auto-retry N` | 模型输出非法时自动重试次数，默认 2。 |
| `--show-reason` | 在终端显示模型 reason。 |
| `--no-action-history` | 每轮请求不包含已执行动作历史。 |
| `--continue-on-incomplete` | 某个任务未 DONE 时继续跑后续任务。 |

## 常见问题

### 模型输出不是合法 JSON

脚本会自动重试。重试时会把错误原因写进下一次请求，要求模型修正输出。

### 提示 CloseAI key 或 endpoint 未配置

检查 `utils_closeai.py` 顶部：

```python
CLOSEAI_KEY = "..."
CLOSEAI_BASE_URL = "..."
```

或填完整 endpoint：

```python
CLOSEAI_ENDPOINT = "https://xxx/v1/chat/completions"
```

### 模型重复同一个动作

优先确认动作后的观测图片是否真的体现了状态变化。如果图片变化不明显，建议不要使用 `--no-action-history`，让模型看到已执行动作历史。

### 想只测试一条任务

使用：

```bash
python3 vlm_closed_loop_planner.py --task-index 0 --show-reason
```

### 执行全部任务

使用：

```bash
python3 vlm_closed_loop_planner.py --show-reason
```

### 使遇到未完成/错误也继续后面的任务

使用：

```bash
python3 vlm_closed_loop_planner.py --show-reason --continue-on-incomplete
```
