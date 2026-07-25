# Qwen3-0.6B 轻量命令行对话脚本设计

## 目标

在 `Qwen_Trial` 目录中提供脚本 `scripts/chat.py`，从本地目录加载
`Qwen3-0.6B`，在 CUDA GPU 上进行具有多轮上下文的命令行对话。

## 范围

- 使用 `QWEN_MODEL_PATH` 指向的本地 `Qwen3-0.6B` 权重目录。
- 仅支持 CUDA；CUDA 不可用时直接输出中文错误并退出，不回退到 CPU。
- 使用 Hugging Face Transformers 原生模型及 tokenizer API。
- 对话历史仅保存在当前进程内，不写入磁盘。
- 提供必要的交互命令，不加入网页界面、服务端 API 或持久化数据库。

## 用户接口

默认启动方式：

```powershell
python .\scripts\chat.py
```

可选参数：

- `--model-path`：覆盖默认本地模型路径。
- `--max-new-tokens`：单次回复允许生成的最大 token 数。
- `--temperature`：采样温度。
- `--top-p`：核采样阈值。

交互命令：

- `/help`：显示命令说明。
- `/clear`：清空全部对话历史。
- `/think on`：启用 Qwen3 thinking 模式。
- `/think off`：关闭 thinking 模式。
- `/exit` 或 `/quit`：退出程序。

按 `Ctrl+C` 中断当前交互，按 `Ctrl+D` 或 Windows EOF 退出程序。

## 架构

脚本分为三个可独立测试的部分：

1. 参数与交互命令处理：解析启动参数和斜杠命令。
2. 对话状态管理：保存 `user`/`assistant` 消息、清空历史，并在输入超过上下文预算时从最早完整轮次开始裁剪。
3. 模型运行：检查 CUDA、加载 tokenizer 和模型、套用 Qwen chat template、生成并解码新 token。

模型使用 `torch.bfloat16` 并明确放置在 `cuda` 设备。生成时只解码输入
token 之后的新 token，随后把用户输入及模型回复追加到历史中。

## 上下文管理

每次生成前，通过 tokenizer 的 chat template 计算完整历史长度。输入预算为：

`模型最大上下文长度 - max_new_tokens`

若超过预算，逐轮删除最早的 `user` 与对应 `assistant` 消息，保留最新对话。
若单条最新用户输入本身仍超过预算，则进行 token 级截断并显示警告。

系统不默认添加 system prompt，以减少 token 占用并忠实使用 Qwen3 的默认对话模板。

## Thinking 模式

默认关闭 thinking，以获得更短、更快的普通对话。脚本将
`enable_thinking` 传给 Qwen tokenizer 的 chat template。切换只影响后续回复，
不会清空既有上下文。

## 错误处理

- 模型目录不存在：显示实际路径并退出。
- CUDA 不可用：说明脚本为 GPU-only 并退出。
- 模型或 tokenizer 加载失败：输出简洁原因并退出。
- CUDA 显存不足：提示减小 `--max-new-tokens`、清空上下文或结束其他 GPU 进程。
- 无效斜杠命令：显示 `/help` 提示，不把命令发送给模型。
- 空输入：忽略并继续等待输入。

## 测试与验收

自动化测试不加载实际模型，覆盖：

- `/clear`、`/think on|off`、退出及未知命令的解析结果。
- 对话消息按正确角色顺序追加。
- 清空历史。
- 超出预算时删除最早完整轮次并保留最近内容。
- 命令行参数的默认值及覆盖值。

人工验收使用真实 CUDA 模型：

1. 启动脚本并确认显示 RTX GPU 与本地模型路径。
2. 提问“我叫小明”，再问“我叫什么”，确认模型利用上下文回答。
3. 执行 `/clear`，确认历史计数归零。
4. 执行 `/think on` 和 `/think off`，确认模式状态更新。
5. 执行 `/exit`，确认正常退出。
