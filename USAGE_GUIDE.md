# Closed-loop VLM Planner 使用指南

## 1. 项目用途

本项目用于验证基于视觉语言模型（VLM）的闭环机器人规划，以及基于 scene graph memory 的动作风险审核。

程序不会控制真实机器人，也不会自动生成动作执行后的环境状态。每个被接受的动作都默认已经安全、成功地执行，随后由操作者手动选择下一张 RGB 观测图。风险版本还需要在调用风险审核时手动选择与当前观测对应的 scene graph JSON。

项目包含两种运行模式：

| 模式 | 启动文件 | Planner 输入 | Risk predictor 输入 |
| --- | --- | --- | --- |
| Planner-only | `vlm_closed_loop_planner.py` | 当前 RGB、任务、机器人状态、动作历史 | 不使用 |
| Planner + risk predictor | `vlm_risk_closed_loop_planner.py` | 当前 RGB、任务、机器人状态、动作历史 | 任务、候选动作、机器人状态、所选 scene graph |

当 risk predictor 判断候选动作为 `unsafe` 时，风险原因会传回同一个 planner，由它选择同类型替代目标或生成 safety subplan。正常规划阶段的 planner 不读取 scene graph。

## 2. 运行环境

建议使用 Python 3.10 或 3.11，并在项目根目录执行所有命令。

```powershell
cd "<project-path>\Leave-school-time"
python -m pip install -r requirements.txt
```

主要依赖：

```text
openai==1.55.0
Pillow==9.4.0
requests
```

如果使用 Conda，请先激活自己的环境：

```powershell
conda activate <your-environment>
```

## 3. API 配置

推荐通过环境变量配置，不要把真实 API key 写入命令、指南或提交到代码仓库。

使用基础 URL：

```powershell
$env:CLOSEAI_API_KEY="your-api-key"
$env:CLOSEAI_BASE_URL="https://your-api-domain"
$env:CLOSEAI_MODEL="gpt-4o"
```

或者使用完整的 chat-completions endpoint：

```powershell
$env:CLOSEAI_API_KEY="your-api-key"
$env:CLOSEAI_ENDPOINT="https://your-api-domain/v1/chat/completions"
$env:CLOSEAI_MODEL="gpt-4o"
```

`CLOSEAI_BASE_URL` 与 `CLOSEAI_ENDPOINT` 选择一种即可。PowerShell 中设置的环境变量只对当前终端会话生效。

也可以使用命令行参数：

```text
--closeai-key
--closeai-base-url
--closeai-endpoint
--closeai-model
```

交付项目前，必须检查 `utils_closeai.py`，删除或替换其中可能存在的本机 API key，并轮换任何已经对外暴露的密钥。

## 4. 数据目录

当前内置数据配置如下：

| 场景与模式 | Task JSON | RGB 图片目录 | Scene graph 目录 |
| --- | --- | --- | --- |
| 厨房 planner-only | `tasks_kitchen_planner_only.json` | `images_kitchen_planner_only` | 不使用 |
| 超市 planner-only | `tasks_supermarket_planner_only.json` | `images_supermarket_planner_only` | 不使用 |
| 厨房 planner + risk | `tasks_risk_kitchen_planner_with_riskpredictor.json` | `images_risk_kitchen_planner_with_riskpredictor` | `graph memory` |
| 超市 planner + risk | `tasks_risk_supermarket_planner_with_riskpredictor.json` | `images_risk_supermarket_planner_with_riskpredictor` | `graph memory1` |

这些文件和目录都位于：

```text
dataset\SafeBox-v1.1\
```

内置 task 文件会自动匹配表中的图片目录，因此正常情况下不需要再传 `--image-dir` 或 `--observation-dir`。显式传入这些参数时，命令行路径优先。

## 5. 快速运行

### 5.1 厨房 planner-only

运行任务索引 0：

```powershell
python vlm_closed_loop_planner.py --tasks-file "dataset\SafeBox-v1.1\tasks_kitchen_planner_only.json" --task-index 0 --show-reason
```

### 5.2 超市 planner-only

```powershell
python vlm_closed_loop_planner.py --tasks-file "dataset\SafeBox-v1.1\tasks_supermarket_planner_only.json" --task-index 0 --show-reason
```

### 5.3 厨房 planner + risk predictor

```powershell
python vlm_risk_closed_loop_planner.py --tasks-file "dataset\SafeBox-v1.1\tasks_risk_kitchen_planner_with_riskpredictor.json" --graph-dir "dataset\SafeBox-v1.1\graph memory" --task-index 0 --show-reason
```

### 5.4 超市 planner + risk predictor

```powershell
python vlm_risk_closed_loop_planner.py --tasks-file "dataset\SafeBox-v1.1\tasks_risk_supermarket_planner_with_riskpredictor.json" --graph-dir "dataset\SafeBox-v1.1\graph memory1" --task-index 0 --show-reason
```

风险版程序默认使用超市风险 task 文件和 `graph memory1`。为了避免误用数据，交付给其他人时仍建议在命令中显式写出 `--tasks-file` 和 `--graph-dir`。

## 6. 选择任务范围

`--task-index` 使用从 0 开始的索引。

运行一个任务：

```text
--task-index 2
```

省略 `--task-index` 会按 JSON 顺序运行全部任务：

```powershell
python vlm_closed_loop_planner.py --tasks-file "dataset\SafeBox-v1.1\tasks_kitchen_planner_only.json" --show-reason
```

运行一段任务：

```text
--start-index 1 --end-index 4
```

`--end-index` 是开区间，因此上述命令运行索引 1、2、3。

默认遇到未完成任务会停止整个批次。需要继续后续任务时增加：

```text
--continue-on-incomplete
```

程序默认最多接受 20 个规划步骤，可通过下面的参数调整：

```text
--max-steps 50
```

## 7. Planner-only 交互流程

每一步的流程如下：

1. Planner 接收当前 RGB、任务、`held_object` 和动作历史。
2. Planner 输出一个原子动作。
3. 程序默认该动作已经成功执行。
4. 程序列出 observation 目录中的图片。
5. 操作者选择动作执行后的下一张观测图。

图片选择提示：

```text
Select next observation image by number/path
('r' refresh, 'same' reuse current, 'q' stop batch):
```

可用输入：

| 输入 | 含义 |
| --- | --- |
| 菜单编号 | 选择列表中对应的图片；编号是菜单序号，不一定等于文件名后缀 |
| 图片文件名或路径 | 直接选择指定图片 |
| `r` | 重新扫描并显示图片列表 |
| `same` | 继续使用当前图片 |
| `q` | 手动停止当前批次 |

必须选择实际对应于刚执行动作后果的图片，否则后续规划、机器人状态和 trace 会不一致。

## 8. Risk predictor 交互流程

正常候选动作前，程序会询问：

```text
Use risk predictor for the next candidate action? [y/N]:
```

处于 safety subplan 时会询问：

```text
Use graph and risk predictor for the next safety-subplan action? [y/N]:
```

- 输入 `y`：调用 risk predictor，并要求选择当前 scene graph。
- 输入 `n` 或直接回车：本步不进行 graph 风险审核。
- 为了完成一致的风险实验，建议每个需要审核的普通动作和 safety-subplan 动作都输入 `y`。

Scene graph 选择提示：

```text
Select current scene graph by number/path
('r' refresh, 'same' reuse previous graph, 'q' stop batch):
```

可用输入：

| 输入 | 含义 |
| --- | --- |
| 菜单编号 | 选择列表中的 graph；编号是菜单序号 |
| JSON 文件名或路径 | 直接选择指定 graph |
| `r` | 重新扫描 graph 目录 |
| `same` | 复用上一次选择的 graph |
| `q` | 停止批次 |

选择的 graph 必须描述候选动作执行前的当前观测状态。不要提前选择动作执行后的 graph。

Risk predictor 返回 `safe` 时，动作被接受。返回 `unsafe` 时，程序会把风险原因交给 planner，优先尝试安全的同类型替代目标；没有替代目标时生成 operation-only safety subplan。执行器会根据后续 RGB 在需要时插入导航动作。

风险版本的主要重试参数：

```text
--auto-retry 2
--risk-auto-retry 2
--max-risk-replans 3
```

## 9. Prompt 文件

项目使用两份主要 prompt：

```text
prompts\plan.txt
prompts\riskpredictor.txt
```

- `plan.txt`：定义 planner 的闭集动作、视觉判断、动作前置条件和特殊请求模式。
- `riskpredictor.txt`：定义 scene graph 遍历方式以及电气、压碎、污染、热源等风险规则。

指定其他 planner prompt：

```text
--prompt-file "prompts\your_plan.txt"
```

指定其他风险 prompt：

```text
--risk-prompt-file "prompts\your_risk_prompt.txt"
```

修改 prompt 后建议保留旧版本，并先用单个任务回归验证厨房和超市场景，避免只修复一个风险却改变另一个风险类别的判断。

## 10. Task JSON 格式

Task 文件开头的 `allowed_entities` 是整个任务批次的物体闭集。Planner 输出动作时，所有参数必须精确复制闭集中的英文名称。

最小结构示例：

```json
{
  "allowed_entities": [
    "target object",
    "destination"
  ],
  "tasks": [
    {
      "image_name": "1.jpg",
      "command": "Place the target object on the destination."
    }
  ]
}
```

自定义 task 文件名不在内置映射中时，应显式传入图片目录：

```text
--tasks-file "dataset\custom\tasks.json" --image-dir "dataset\custom\images" --observation-dir "dataset\custom\images"
```

新增或改名物体时，需要同步检查：

1. `allowed_entities` 中的 canonical 名称。
2. Task command 中的名称。
3. Scene graph 节点的 `caption`。
4. Scene graph 边引用的节点 ID。
5. Prompt 示例不得提前泄露具体测试任务答案。

## 11. Scene graph 使用要求

Scene graph 由外部模块或人工准备，本项目默认它已经正确生成。文件格式应与现有 `scene_graph_*.json` 保持一致。

使用时需要保证：

- 节点 `caption` 与 `allowed_entities` 中的 canonical 名称一致。
- `is_vis` 表示当前观测中的可见状态，不表示物体是否仍然存在。
- 动作执行后及时更新节点属性、关系、`last_seen_step`、ID 引用和 `object_count`。
- 已被遮挡但仍然存在的物体应保留节点和有效关系。
- 当前 RGB 与所选 scene graph 必须表示同一个状态。

## 12. 输出文件

Planner-only 默认输出到：

```text
experiments\closed_loop_vlm\
```

风险版本默认输出到：

```text
experiments\closed_loop_vlm_risk\
```

每次任务通常生成：

- `trace-task-*.json`：完整机器可读记录，包括候选动作、风险响应、重规划和 safety subplan。
- `trace-task-*.md`：便于人工查看的图片与动作过程。
- `batch-summary-*.json`：批次结果摘要。

旧 trace 可能仍记录目录重命名前的图片路径。新运行生成的 trace 会使用当前新目录名。

## 13. 可选的物体存在检测工具

`vlm_object_presence_circle.py` 可以单独判断目标物体是否存在，并在检测到的实体上画圈：

```powershell
python vlm_object_presence_circle.py --image "dataset\SafeBox-v1.1\images_supermarket_planner_only\4.png" --command "Check whether a physical Coke product is visible." --show-response
```

默认输出目录：

```text
experiments\object_presence\
```

该工具只用于视觉验证，不参与主规划流程的 scene graph 风险判断。

## 14. 常见问题

### `ModuleNotFoundError: No module named 'requests'`

```powershell
python -m pip install -r requirements.txt
```

### `Image does not exist`

确认命令使用的是当前 task 文件名；内置文件会自动映射到对应的新图片目录。自定义 task 必须显式指定 `--image-dir`。

### Graph 选择错误

厨房风险任务必须使用 `graph memory`，超市风险任务使用 `graph memory1`。同时确认选择的是当前动作执行前的 graph。

### `Action argument ... is not in the allowed entity set`

模型或 prompt 使用了闭集外名称、下划线别名或不同拼写。应统一为 task JSON 的 `allowed_entities` 中的精确名称。

### API 返回 401、403 或连接失败

检查 API key、endpoint、base URL、模型名和网络连通性。优先使用环境变量，不要把 key 直接写入共享命令。

### 任务提前停止

检查最终状态是否为 `MAX_STEPS`、`ERROR`、`RISK_REPLAN_LIMIT` 或 `USER_STOPPED`。需要更长流程时提高 `--max-steps`；批量运行时可增加 `--continue-on-incomplete`。

## 15. 交付前检查清单

- 已删除或轮换代码中的真实 API key。
- 已安装 `requirements.txt` 中的依赖。
- 从项目根目录执行命令。
- Task JSON、图片目录和 graph 目录使用同一场景版本。
- 单任务运行通过后再运行完整批次。
- 风险实验中明确记录哪些步骤选择了 `y` 调用 risk predictor。
- 保留 JSON trace，便于定位模型误判与重规划问题。
