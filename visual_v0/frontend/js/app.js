import {
  fetchJson,
  generate,
  loadWeight as fetchWeight,
  replay,
  runAudit,
} from "./api.js";
import { ComputationGraph } from "./graph.js?v=svg6";
import { ModelNetworkGraph } from "./modelGraph.js?v=network3";
import { state } from "./state.js";
import { decodeToken, expandPrefill } from "./timeline.js";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

const elements = {
  runtimeStatus: $("#runtimeStatus"),
  runtimeText: $("#runtimeText"),
  conversation: $("#conversation"),
  prompt: $("#promptInput"),
  send: $("#sendButton"),
  clear: $("#clearButton"),
  thinking: $("#thinkingToggle"),
  maxTokens: $("#maxTokensInput"),
  fullLogits: $("#fullLogitsToggle"),
  currentToken: $("#currentToken"),
  currentStep: $("#currentStep"),
  traceStatus: $("#traceStatus"),
  tokenTrack: $("#tokenTrack"),
  tokenCount: $("#tokenCount"),
  layerGrid: $("#layerGrid"),
  inspector: $("#inspector"),
  inspectorTitle: $("#inspectorTitle"),
  selectedLayerChip: $("#selectedLayerChip"),
  play: $("#playButton"),
  traceView: $("#traceView"),
  weightView: $("#weightView"),
  weightSearch: $("#weightSearch"),
  weightList: $("#weightList"),
  weightDetail: $("#weightDetail"),
  weightResultCount: $("#weightResultCount"),
  toast: $("#toast"),
  modelDialog: $("#modelDialog"),
  modelCardGrid: $("#modelCardGrid"),
  runMetadata: $("#runMetadata"),
  networkTitle: $("#networkTitle"),
  networkCanvas: $("#networkCanvas"),
  networkNodeDetail: $("#networkNodeDetail"),
  modelNetworkCanvas: $("#modelNetworkCanvas"),
  replay: $("#replayButton"),
  audit: $("#auditButton"),
  auditResult: $("#auditResult"),
  workspaceDialog: $("#workspaceDialog"),
  workspaceDialogTitle: $("#workspaceDialogTitle"),
  workspaceDialogStatus: $("#workspaceDialogStatus"),
  workspaceDialogCopy: $("#workspaceDialogCopy"),
  workspaceDialogRequirements: $("#workspaceDialogRequirements"),
};

const computationGraph = new ComputationGraph(
  elements.networkCanvas,
  elements.networkNodeDetail,
);
const modelNetworkGraph = new ModelNetworkGraph(
  elements.modelNetworkCanvas,
  (layer) => selectLayer(layer),
);

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatNumber(value, digits = 3) {
  if (value === undefined || value === null) return "—";
  const absolute = Math.abs(value);
  if (absolute >= 1e6) return `${(value / 1e6).toFixed(1)}m`;
  if (absolute > 0 && absolute < 0.001) return value.toExponential(2);
  return Number(value).toFixed(digits);
}

function showToast(message) {
  elements.toast.textContent = message;
  elements.toast.classList.add("show");
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => elements.toast.classList.remove("show"), 2800);
}

const WORKSPACE_CAPABILITIES = {
  compare: {
    title: "对比模式",
    status: "P1 · 尚未实现",
    copy:
      "当前后端只保存和回放单次运行。可靠的对比必须锁定两个 Run Spec，并确认模型 revision、token 对齐和采样参数一致后，才能解释 logits 与激活差异。",
    requirements: [
      "双运行选择、固定基线与可复现 Run Spec",
      "Token 对齐和逐层 activation / logit delta",
      "模型 revision、seed 与采样参数一致性检查",
    ],
  },
  causal: {
    title: "因果模式",
    status: "P1 · 尚未实现",
    copy:
      "目前展示的是激活和 Attention 路由，它们属于观测关系。因果模式必须真正执行 activation patching、消融或定向替换，并与无干预基线比较输出效应。",
    requirements: [
      "可验证的 InterventionPlugin 与 hook-point 契约",
      "基线 / 干预成对运行和 logit effect 计算",
      "Activation patching、ablation 与覆盖率记录",
    ],
  },
  research: {
    title: "研究模式",
    status: "P2 · 等待研究产物",
    copy:
      "CLT、SAE、Circuit Tracer 和 J-Lens 需要与当前 Qwen3-0.6B revision 精确匹配的外部权重与特征元数据；仓库目前没有这些研究产物。",
    requirements: [
      "Qwen3-0.6B 对应的 CLT / SAE 权重与特征字典",
      "Circuit Tracer replacement model、error nodes 与 attribution coverage",
      "与当前模型 revision 对齐的 J-Lens / J-Space artifact",
    ],
  },
};

function showWorkspaceCapability(mode) {
  if (mode === "learn") return;
  const capability = WORKSPACE_CAPABILITIES[mode];
  if (!capability) return;
  elements.workspaceDialogTitle.textContent = capability.title;
  elements.workspaceDialogStatus.textContent = capability.status;
  elements.workspaceDialogCopy.textContent = capability.copy;
  elements.workspaceDialogRequirements.innerHTML = capability.requirements
    .map((item) => `<li>${escapeHtml(item)}</li>`)
    .join("");
  elements.workspaceDialog.showModal();
}

function setRuntime(kind, text) {
  const dot = elements.runtimeStatus.querySelector(".status-dot");
  dot.className = `status-dot ${kind === "ready" ? "" : kind}`;
  elements.runtimeText.textContent = text;
}

async function loadModelInfo() {
  setRuntime("loading", "正在载入 Qwen3-0.6B");
  try {
    state.model = await fetchJson("/api/model");
    state.modelLoadRetries = 0;
    clearTimeout(state.modelRetryTimer);
    setRuntime("ready", `${state.model.device} · CUDA`);
    renderLayerGrid();
    renderModelCard();
    renderWeights();
  } catch (error) {
    state.modelLoadRetries += 1;
    const delay = Math.min(10000, 1500 * state.modelLoadRetries);
    setRuntime("error", `${Math.ceil(delay / 1000)} 秒后重连`);
    if (state.modelLoadRetries === 1) {
      showToast(error.message || "无法连接本地模型");
    }
    clearTimeout(state.modelRetryTimer);
    state.modelRetryTimer = setTimeout(loadModelInfo, delay);
  }
}

function renderModelCard() {
  if (!state.model) return;
  const stats = [
    ["架构", state.model.architecture],
    ["参数", `${(state.model.parameter_count / 1e6).toFixed(1)}M`],
    ["层数", state.model.layers],
    ["隐藏维", state.model.hidden_size],
    ["注意力头", state.model.attention_heads],
    ["KV 头", state.model.kv_heads],
    ["上下文", `${state.model.context_length} tokens`],
    ["GPU", state.model.device],
  ];
  elements.modelCardGrid.innerHTML = stats
    .map(
      ([label, value]) =>
        `<div class="model-stat"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`,
    )
    .join("");
}

function renderRunMetadata(payload) {
  const metadata = payload.metadata;
  if (!metadata) return;
  elements.runMetadata.innerHTML = `
    <span class="summary-label">LAST REPRODUCIBLE RUN · ${escapeHtml(payload.run_id)}</span>
    <p>revision ${escapeHtml(metadata.model_revision || "local")}<br>
    seed ${payload.seed} · max ${payload.max_new_tokens ?? "—"} · full logits ${payload.record_full_logits ? "on" : "off"}<br>
    ${escapeHtml(metadata.dtype)} · ${escapeHtml(metadata.attention_backend)} attention<br>
    Transformers ${escapeHtml(metadata.transformers_version)} · ${escapeHtml(metadata.cuda_device)}<br>
    weight sha256 ${escapeHtml(metadata.weight_sha256 || "unknown")}</p>`;
}

function renderConversation() {
  if (!state.messages.length) {
    elements.conversation.innerHTML = `
      <div class="empty-conversation">
        <span class="empty-symbol">⌁</span>
        <h3>观察模型如何形成下一个词</h3>
        <p>输入一句话，逐 token 查看每层的激活、残差与候选概率。</p>
      </div>`;
    return;
  }
  elements.conversation.innerHTML = state.messages
    .map(
      (message, index) =>
        `<div class="message ${message.role} ${message.pending ? "pending" : ""}" data-message="${index}">${escapeHtml(message.content)}</div>`,
    )
    .join("");
  elements.conversation.scrollTop = elements.conversation.scrollHeight;
}

function renderTokenTrack(latest = false) {
  if (!state.tokens.length) {
    elements.tokenTrack.innerHTML =
      '<span class="token-placeholder">生成后可逐个回看</span>';
    elements.tokenCount.textContent = "0 token";
    return;
  }
  elements.tokenTrack.innerHTML = state.tokens
    .map((token, index) => {
      const active = index === state.selectedToken ? "active" : "";
      const newest = latest && index === state.tokens.length - 1 ? "latest" : "";
      const label = token.text.replaceAll("\n", "↵") || `#${token.id}`;
      return `<button class="token-pill ${token.phase || "decode"} ${active} ${newest}" data-token="${index}" title="${token.phase === "prefill" ? "Prefill" : "Decode"} · token ${token.id}">${escapeHtml(label)}</button>`;
    })
    .join("");
  const prefillCount = state.tokens.filter((token) => token.phase === "prefill").length;
  const decodeCount = state.tokens.length - prefillCount;
  elements.tokenCount.textContent = `${prefillCount} prefill · ${decodeCount} decode`;
  const active = elements.tokenTrack.querySelector(".active");
  active?.scrollIntoView({ block: "nearest", inline: "center" });
}

function selectedTrace() {
  return state.tokens[state.selectedToken] || null;
}

function selectedLayerData() {
  const trace = selectedTrace();
  return trace?.layers?.find((item) => item.layer === state.selectedLayer) || null;
}

function tokenPositionLookup() {
  return new Map(
    state.tokens
      .map((token) => [
        token.phase === "prefill"
          ? token.promptIndex
          : token.generated_position,
        token.text || `#${token.id}`,
      ])
      .filter(([position]) => Number.isInteger(position)),
  );
}

function tokenLabelAtPosition(position) {
  const text = tokenPositionLookup().get(position);
  if (!text) return `t${position}`;
  const visible = text.replaceAll("\n", "↵").replaceAll(" ", "·");
  const label = visible.length > 12 ? `${visible.slice(0, 11)}…` : visible;
  return `t${position} · ${label}`;
}

function activationIntensity(layer) {
  const norm = layer?.modules?.residual_out?.rms || 0;
  return Math.min(1, Math.log10(1 + Math.abs(norm)) / 1.3);
}

function renderLayerGrid(flash = false) {
  const count = state.model?.layers || 28;
  const trace = selectedTrace();
  elements.layerGrid.innerHTML = Array.from({ length: count }, (_, index) => {
    const layer = trace?.layers?.find((item) => item.layer === index);
    const intensity = activationIntensity(layer);
    const hot = intensity > 0.72 ? "hot" : "";
    const active = index === state.selectedLayer ? "active" : "";
    const updated = flash && trace && state.selectedToken === state.tokens.length - 1
      ? "updated"
      : "";
    const norm = layer?.modules?.residual_out?.rms;
    return `
      <button class="layer-cell ${hot} ${active} ${updated}" data-layer="${index}">
        <span class="layer-number">L${String(index).padStart(2, "0")}</span>
        <span class="layer-norm">${norm === undefined ? "—" : formatNumber(norm, 2)}</span>
        <i class="layer-fill" style="height:${Math.max(4, intensity * 100)}%"></i>
      </button>`;
  }).join("");
  modelNetworkGraph.update(
    trace?.layers || [],
    state.selectedLayer,
    flash,
    tokenPositionLookup(),
    count,
  );
}

function renderCandidates(token) {
  if (!token?.candidates?.length) return "";
  const maximum = token.candidates[0].probability || 1;
  return `
    <div class="candidates">
      <h3>Top-5 下一个 token 概率</h3>
      ${token.candidates
        .map(
          (candidate) => `
          <div class="candidate">
            <span>${escapeHtml(candidate.token.replaceAll("\n", "↵"))}</span>
            <span class="candidate-bar"><i style="width:${(candidate.probability / maximum) * 100}%"></i></span>
            <span>${(candidate.probability * 100).toFixed(1)}%</span>
          </div>`,
        )
        .join("")}
    </div>`;
}

function renderTokenRuntime(token) {
  const cache = token.kvCache || {};
  const logits = token.logits || {};
  return `
    <div class="token-runtime">
      <div><span>PHASE</span><strong>${token.phase === "prefill" ? "PREFILL" : "DECODE"}</strong></div>
      <div><span>QUERY POS</span><strong>${token.phase === "prefill" ? token.promptIndex : token.decision_position ?? "—"}</strong></div>
      <div><span>OUTPUT POS</span><strong>${token.phase === "prefill" ? "—" : token.generated_position ?? "—"}</strong></div>
      <div><span>KV LENGTH</span><strong>${cache.sequence_length ?? "—"}</strong></div>
      <div><span>KV MEMORY</span><strong>${cache.bytes ? `${(cache.bytes / 1048576).toFixed(2)} MB` : "—"}</strong></div>
      <div><span>LOGITS NORM</span><strong>${logits.norm ? formatNumber(logits.norm, 2) : "—"}</strong></div>
    </div>`;
}

function renderOutputReadout(token) {
  const summary = token.outputModules?.final_norm;
  const logits = token.logits || {};
  if (!summary && !logits.shape) return "";
  return `
    <article class="module-card output-readout">
      <header>
        <h3>Final RMSNorm → tied LM Head</h3>
        <span class="shape">${summary ? escapeHtml(summary.shape.join(" × ")) : "—"}</span>
      </header>
      <div class="metric-row">
        <div class="metric"><span>FINAL RMS</span><strong>${summary ? formatNumber(summary.rms) : "—"}</strong></div>
        <div class="metric"><span>FINAL MEAN</span><strong>${summary ? formatNumber(summary.mean) : "—"}</strong></div>
        <div class="metric"><span>VOCAB LOGITS</span><strong>${logits.shape?.at(-1) ?? "—"}</strong></div>
      </div>
      ${summary ? renderSampleBars(summary.sample) : ""}
    </article>`;
}

function renderSampleBars(sample) {
  const max = Math.max(...sample.map((value) => Math.abs(value)), 0.00001);
  return `<div class="sample-bars">${sample
    .map((value) => {
      const height = 12 + (Math.abs(value) / max) * 30;
      return `<i class="${value < 0 ? "negative" : ""}" style="height:${height}px" title="${value}"></i>`;
    })
    .join("")}</div>`;
}

function renderAttentionPattern(summary, flash) {
  const sources = summary.top_sources
    .map(
      (source) =>
        `<div class="candidate"><span title="sequence position ${source.position}">${escapeHtml(tokenLabelAtPosition(source.position))}</span><span class="candidate-bar"><i style="width:${source.weight * 100}%"></i></span><span>${(source.weight * 100).toFixed(1)}%</span></div>`,
    )
    .join("");
  return `
    <article class="module-card ${flash ? "updated" : ""}">
      <header>
        <h3>Attention pattern</h3>
        <span class="shape">${summary.head_entropy.length} heads · KV ${summary.key_value_length}</span>
      </header>
      <div class="metric-row">
        <div class="metric"><span>ENTROPY</span><strong>${formatNumber(summary.mean_entropy)}</strong></div>
        <div class="metric"><span>QUERY POS</span><strong>${summary.query_position}</strong></div>
        <div class="metric"><span>HEADS</span><strong>${summary.head_entropy.length}</strong></div>
      </div>
      ${sources}
    </article>`;
}

function readableModuleName(name) {
  const names = {
    residual_in: "Residual · in",
    attention: "Self Attention",
    mlp: "MLP / SwiGLU",
    residual_out: "Residual · out",
    q_proj: "Q projection",
    q_norm: "Q head RMSNorm",
    k_proj: "K projection",
    k_norm: "K head RMSNorm",
    v_proj: "V projection",
    o_proj: "O projection",
    gate_proj: "Gate projection",
    up_proj: "Up projection",
    down_proj: "Down projection",
  };
  return names[name] || name;
}

function renderInspector(flash = false) {
  const token = selectedTrace();
  const layer = selectedLayerData();
  elements.selectedLayerChip.textContent = `L${String(state.selectedLayer).padStart(2, "0")}`;
  elements.inspectorTitle.textContent = `第 ${state.selectedLayer} 层`;
  elements.networkTitle.textContent =
    `L${String(state.selectedLayer).padStart(2, "0")} · Residual → Attention → MLP`;
  computationGraph.update(layer?.modules || {}, flash);

  if (!token || !layer) {
    elements.inspector.innerHTML = `
      <div class="empty-inspector">
        <div class="orbit"><span></span><span></span><span></span></div>
        <h3>等待一次前向传播</h3>
        <p>生成 token 后，这里会显示所选层的激活统计与数值切片。</p>
      </div>`;
    return;
  }

  const modules = Object.entries(layer.modules);
  elements.inspector.innerHTML =
    renderTokenRuntime(token) +
    renderOutputReadout(token) +
    renderCandidates(token) +
    modules
      .map(
        ([name, summary]) =>
          name === "attention_pattern"
            ? renderAttentionPattern(summary, flash)
            : `
        <article class="module-card ${flash ? "updated" : ""}">
          <header>
            <h3>${escapeHtml(readableModuleName(name))}</h3>
            <span class="shape">${escapeHtml(summary.shape.join(" × "))}</span>
          </header>
          <div class="metric-row">
            <div class="metric"><span>RMS</span><strong>${formatNumber(summary.rms)}</strong></div>
            <div class="metric"><span>MEAN</span><strong>${formatNumber(summary.mean)}</strong></div>
            <div class="metric"><span>STD</span><strong>${formatNumber(summary.std)}</strong></div>
          </div>
          ${renderSampleBars(summary.sample)}
        </article>`,
      )
      .join("");
}

function selectToken(index, flash = false) {
  if (index < 0 || index >= state.tokens.length) return;
  state.selectedToken = index;
  const token = state.tokens[index];
  elements.currentToken.textContent = token.text.replaceAll("\n", "↵") || `#${token.id}`;
  const phase = token.phase === "prefill" ? "PREFILL" : "DECODE";
  const phaseTokens = state.tokens.filter((item) => item.phase === token.phase);
  const phaseIndex = phaseTokens.indexOf(token) + 1;
  elements.currentStep.textContent = `${phase} ${phaseIndex} / ${phaseTokens.length}`;
  renderTokenTrack(flash);
  renderLayerGrid(flash);
  renderInspector(flash);
}

function selectLayer(index, flash = false) {
  state.selectedLayer = index;
  renderLayerGrid(flash);
  renderInspector(flash);
  if (window.innerWidth <= 1050 && window.innerWidth > 740) {
    $(".inspector-panel").classList.add("peek");
  }
}

function setMode(mode) {
  state.mode = mode;
  $$(".mode").forEach((button) =>
    button.classList.toggle("active", button.dataset.mode === mode),
  );
  const isWeights = mode === "weights";
  elements.traceView.classList.toggle("hidden", isWeights);
  elements.weightView.classList.toggle("hidden", !isWeights);
  if (!isWeights && state.tokens.length) selectToken(state.selectedToken);
  if (mode === "detailed" && state.tokens.length) {
    showToast("详细模式将在下一次生成时采集 Q/K/V 与 MLP 投影。");
  }
}

async function runGeneration() {
  const text = elements.prompt.value.trim();
  if (!text || state.running) return;
  if (!state.model) {
    showToast("模型仍在加载，请稍候。");
    return;
  }

  const maxNewTokens = Math.min(
    4096,
    Math.max(1, Number.parseInt(elements.maxTokens.value, 10) || 2048),
  );
  elements.maxTokens.value = String(maxNewTokens);
  state.running = true;
  elements.send.disabled = true;
  elements.send.querySelector("span").textContent = "计算中";
  elements.traceStatus.textContent = "GPU 推理中";
  state.messages.push({ role: "user", content: text });
  state.messages.push({ role: "assistant", content: "", pending: true });
  const pendingIndex = state.messages.length - 1;
  elements.prompt.value = "";
  renderConversation();

  const requestMessages = state.messages
    .filter((message) => !message.pending)
    .map(({ role, content }) => ({ role, content }));
  let prefillTokens = [];
  const decodeTokens = [];
  let finalText = "";

  try {
    await generate(
      {
        messages: requestMessages,
        max_new_tokens: maxNewTokens,
        temperature: 0,
        top_p: 0.8,
        seed: 42,
        record_full_logits: elements.fullLogits.checked,
        thinking: elements.thinking.checked,
        trace_mode: state.mode === "detailed" ? "detailed" : "compact",
      },
      (event, payload) => {
      if (event === "start") {
        state.runId = payload.run_id;
        state.lastRun = payload;
        renderRunMetadata(payload);
      } else if (event === "prefill") {
        prefillTokens = expandPrefill(payload);
        if (payload.truncated) {
          showToast(`Prompt 共 ${payload.total_tokens} tokens；可视化保留最近 128 个。`);
        }
      } else if (event === "token") {
        decodeTokens.push(decodeToken(payload));
      } else if (event === "done") {
        state.runId = payload.run_id;
        finalText = payload.text;
      } else if (event === "error") {
        throw new Error(payload.message);
      }
      },
    );
    state.tokens = [...prefillTokens, ...decodeTokens];
    state.selectedToken = state.tokens.length - 1;
    state.messages[pendingIndex].content = finalText;
    state.messages[pendingIndex].pending = false;
    elements.traceStatus.textContent = "记录就绪";
    elements.replay.disabled = false;
    renderConversation();
    renderTokenTrack();
    renderLayerGrid(false);
    if (state.tokens.length) selectToken(state.selectedToken, false);
  } catch (error) {
    state.messages[pendingIndex].pending = false;
    state.messages[pendingIndex].content ||= `运行失败：${error.message}`;
    elements.traceStatus.textContent = "错误";
    showToast(error.message);
    renderConversation();
  } finally {
    state.running = false;
    elements.send.disabled = false;
    elements.send.querySelector("span").textContent = "运行";
    elements.play.disabled = state.tokens.length < 2;
  }
}

async function replayLastRun() {
  if (!state.runId || state.running) return;
  state.tokens = [];
  state.selectedToken = -1;
  elements.replay.disabled = true;
  elements.traceStatus.textContent = "Replay";
  try {
    await replay(state.runId, (event, payload) => {
      if (event === "prefill") {
        state.tokens = expandPrefill(payload);
      } else if (event === "token") {
        state.tokens.push(decodeToken(payload));
      } else if (event === "done") {
        renderTokenTrack();
        renderLayerGrid();
      } else if (event === "error") {
        throw new Error(payload.message);
      }
    });
    elements.traceStatus.textContent = "Replay ready";
    elements.play.disabled = state.tokens.length < 2;
    if (state.tokens.length) {
      selectToken(state.tokens.length - 1, false);
    }
  } catch (error) {
    elements.traceStatus.textContent = "Replay error";
    showToast(error.message);
  } finally {
    elements.replay.disabled = false;
  }
}

async function auditCurrentRun() {
  const messages = state.messages
    .filter((message) => !message.pending)
    .map(({ role, content }) => ({ role, content }));
  const auditMessages = messages.length
    ? messages
    : [{ role: "user", content: "Audit passive hooks." }];
  elements.audit.disabled = true;
  elements.audit.textContent = "Auditing…";
  try {
    const result = await runAudit(auditMessages, elements.thinking.checked);
    elements.auditResult.textContent =
      `${result.passed ? "PASS" : "FAIL"} · max |Δlogit| ${result.max_abs_difference} · cosine ${result.cosine_similarity.toFixed(8)} · ${result.attention_backend}`;
  } catch (error) {
    elements.auditResult.textContent = `Audit failed: ${error.message}`;
  } finally {
    elements.audit.disabled = false;
    elements.audit.textContent = "运行 Hook Neutrality Audit";
  }
}

function togglePlayback() {
  if (state.tokens.length < 2) return;
  state.playing = !state.playing;
  elements.play.textContent = state.playing ? "Ⅱ" : "▶";
  clearInterval(state.playTimer);
  if (!state.playing) return;
  state.selectedToken = -1;
  state.playTimer = setInterval(() => {
    if (state.selectedToken >= state.tokens.length - 1) {
      state.playing = false;
      elements.play.textContent = "▶";
      clearInterval(state.playTimer);
      return;
    }
    selectToken(state.selectedToken + 1, false);
  }, 650);
}

function filteredWeights() {
  if (!state.model) return [];
  const query = elements.weightSearch.value.trim().toLowerCase();
  return state.model.parameters
    .filter((parameter) => parameter.name.toLowerCase().includes(query))
    .slice(0, 240);
}

function renderWeights() {
  const weights = filteredWeights();
  elements.weightResultCount.textContent = `${weights.length} 项`;
  elements.weightList.innerHTML = weights
    .map(
      (parameter) => `
      <button class="weight-item ${state.selectedWeight === parameter.name ? "active" : ""}" data-weight="${escapeHtml(parameter.name)}">
        <strong>${escapeHtml(parameter.name)}</strong>
        <span>${parameter.shape.join(" × ")} · ${(parameter.count / 1e6).toFixed(2)}m · ${parameter.dtype}</span>
      </button>`,
    )
    .join("");
}

async function loadWeight(name, offset = 0) {
  state.selectedWeight = name;
  renderWeights();
  elements.weightDetail.innerHTML =
    '<div class="empty-detail"><p>正在从 GPU 读取权重切片…</p></div>';
  try {
    const data = await fetchWeight(name, offset, 128);
    elements.weightDetail.innerHTML = `
      <p class="eyebrow">EXACT PARAMETER VALUES</p>
      <h3 class="weight-title">${escapeHtml(data.name)}</h3>
      <div class="metric-row">
        <div class="metric"><span>MEAN</span><strong>${formatNumber(data.stats.mean)}</strong></div>
        <div class="metric"><span>STD</span><strong>${formatNumber(data.stats.std)}</strong></div>
        <div class="metric"><span>NORM</span><strong>${formatNumber(data.stats.norm)}</strong></div>
      </div>
      <span class="summary-label">FLAT OFFSET ${data.offset} · ${data.shape.join(" × ")}</span>
      <div class="value-grid">
        ${data.values
          .map(
            (value) =>
              `<span class="value-cell ${value < 0 ? "negative" : ""}" title="${value}">${formatNumber(value, 4)}</span>`,
          )
          .join("")}
      </div>
      ${
        data.next_offset !== null
          ? `<button class="load-more" data-more="${data.next_offset}">查看下一段 128 个值</button>`
          : ""
      }`;
  } catch (error) {
    elements.weightDetail.innerHTML = `<div class="empty-detail"><p>${escapeHtml(error.message)}</p></div>`;
  }
}

elements.send.addEventListener("click", runGeneration);
elements.prompt.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    runGeneration();
  }
});
elements.clear.addEventListener("click", () => {
  state.messages = [];
  state.tokens = [];
  state.selectedToken = -1;
  renderConversation();
  renderTokenTrack();
  renderLayerGrid();
  renderInspector();
  showToast("对话与本地 trace 已清空。");
});
elements.play.addEventListener("click", togglePlayback);
elements.replay.addEventListener("click", replayLastRun);
elements.audit.addEventListener("click", auditCurrentRun);
$("#graphZoomIn").addEventListener("click", () => computationGraph.zoom(1.18));
$("#graphZoomOut").addEventListener("click", () => computationGraph.zoom(0.84));
$("#graphFit").addEventListener("click", () => computationGraph.fit());
elements.tokenTrack.addEventListener("click", (event) => {
  const button = event.target.closest("[data-token]");
  if (button) selectToken(Number(button.dataset.token));
});
elements.layerGrid.addEventListener("click", (event) => {
  const button = event.target.closest("[data-layer]");
  if (!button) return;
  selectLayer(Number(button.dataset.layer));
});
$$(".mode").forEach((button) =>
  button.addEventListener("click", () => setMode(button.dataset.mode)),
);
elements.weightSearch.addEventListener("input", renderWeights);
elements.weightList.addEventListener("click", (event) => {
  const button = event.target.closest("[data-weight]");
  if (button) loadWeight(button.dataset.weight);
});
elements.weightDetail.addEventListener("click", (event) => {
  const button = event.target.closest("[data-more]");
  if (button && state.selectedWeight) {
    loadWeight(state.selectedWeight, Number(button.dataset.more));
  }
});
$("#infoButton").addEventListener("click", () => elements.modelDialog.showModal());
$("#closeDialog").addEventListener("click", () => elements.modelDialog.close());
elements.modelDialog.addEventListener("click", (event) => {
  if (event.target === elements.modelDialog) elements.modelDialog.close();
});
$$("[data-workspace-mode]").forEach((button) =>
  button.addEventListener("click", () =>
    showWorkspaceCapability(button.dataset.workspaceMode)
  ),
);
$("#closeWorkspaceDialog").addEventListener(
  "click",
  () => elements.workspaceDialog.close(),
);
elements.workspaceDialog.addEventListener("click", (event) => {
  if (event.target === elements.workspaceDialog) {
    elements.workspaceDialog.close();
  }
});
$$(".mobile-nav button").forEach((button) =>
  button.addEventListener("click", () => {
    const view = button.dataset.view;
    $$(".mobile-nav button").forEach((item) =>
      item.classList.toggle("active", item === button),
    );
    $$("[data-mobile-view]").forEach((panel) =>
      panel.classList.toggle("active-mobile", panel.dataset.mobileView === view),
    );
  }),
);

renderLayerGrid();
loadModelInfo();
