# QwenScope

Qwen3-0.6B 的本地、GPU-only 前向推理与机制可解释性工作台。它提供多轮
CLI 对话，以及用于查看 Prefill、Decode、残差流、QKVO、GQA、SwiGLU、
激活统计和真实权重切片的 WebUI。

> 模型权重不包含在仓库中。请自行下载 `Qwen/Qwen3-0.6B`。

## 目录结构

```text
Qwen_Trial/
├─ scripts/
│  ├─ chat.py          # 多轮命令行对话
│  └─ webui.py         # visual_v0 统一启动器
├─ visual_v0/
│  ├─ backend/
│  │  ├─ app.py        # FastAPI 应用装配与路由
│  │  ├─ schemas.py    # API 数据契约
│  │  ├─ runtime.py    # 单例模型运行时
│  │  ├─ inference.py  # Prefill/Decode 与 SSE
│  │  ├─ tracer.py     # PyTorch hooks、激活与权重
│  │  └─ runs.py       # 运行记录、完整 logits 与 Replay
│  └─ frontend/
│     ├─ js/api.js     # 后端通信
│     ├─ js/timeline.js
│     ├─ js/graph.js   # 单层计算网络
│     ├─ js/modelGraph.js # 28 层全模型网络
│     └─ ...           # 手机式 WebUI
├─ tests/              # 轻量单元测试
└─ docs/               # 设计与实施记录
```

## 安装

```powershell
python -m pip install -r requirements.txt
```

通过环境变量指定模型权重：

```powershell
$env:QWEN_MODEL_PATH = "D:\models\Qwen3-0.6B"
```

未设置时，默认查找仓库同级目录下的 `models/Qwen3-0.6B`。

## 命令行对话

```powershell
python .\scripts\chat.py
```

支持 `/help`、`/clear`、`/think on`、`/think off` 和 `/exit`。

## visual_v0

```powershell
python .\scripts\webui.py
```

浏览器默认打开 <http://127.0.0.1:8000>。如不希望自动打开：

```powershell
python .\scripts\webui.py --no-browser
```

visual_v0 提供：

- Prefill 与 Decode 两阶段的 SSE 记录与逐 token 回看；GPU 完成生成后一次性载入界面。
- 每个可见 prompt token 的逐层 prefill 激活；长 prompt 保留最近 128 个位置用于可视化。
- 28 层残差主干与 Attention/MLP 写入的论文式全模型网络。
- 单层 Pre-RMSNorm、Q/K/V、逐 head QK-Norm、RoPE、GQA、Softmax、
  Value aggregation、head concat、O projection 与 SwiGLU 关系图。
- 28 层 residual-in、self-attention、MLP、residual-out 激活摘要。
- 详细模式中的 Q/K/V/O、Q/K head RMSNorm、gate/up/down 投影。
- Eager Attention 的逐 head 熵与 top source token。
- 论文式跨 token Attention 连线；界面明确区分观测路由与因果归因。
- 单层计算图采用可缩放 SVG、MathML 公式和显式连接端口；宽屏与手机布局分别适配。
- 全模型图按 Early/Middle/Late/Output 分段，并分列展示 Residual、Attention 与 MLP 写入。
- 对比、因果、研究入口可查看解锁条件；能力未实现或缺少研究权重时不会伪造结果。
- 模型 revision、权重 SHA-256、dtype、attention backend、seed 和 KV cache 元数据。
- 可选的完整 float16 logits 压缩记录、确定性 Replay 与运行导出 API。
- Final RMSNorm、绑定 Embedding 的 LM Head、词表 logits 与采样路径。
- Hook Neutrality Audit：比较相同 eager backend 下开关 passive hooks 的 logits。
- 后端暂时不可用时自动指数退避重连；运行详情默认只返回轻量摘要。
- 每个模块的 shape、mean、std、RMS、norm、零值比例与数值切片。
- Top-5 候选 token 及概率。
- 全部命名参数的检索，以及任意权重的精确分页切片和统计。
- 概览、详细、权重三种模式，以及手机底部导航。

为了保证交互速度，浏览器不会一次复制完整激活张量或全部 5.96 亿权重；
激活按当前 token 展示统计与代表性数值，权重在选中参数后按 128 个值分页读取。
这避免浏览器内存、PCIe 传输和显存占用失控，同时所有命名权重仍可访问。
完整词表 logits 默认关闭，可在 WebUI 中按运行启用。

## 测试

```powershell
python -m unittest discover -s tests -v
```
