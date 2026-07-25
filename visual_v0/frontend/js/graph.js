const SVG_NS = "http://www.w3.org/2000/svg";
const WORLD = { x: 0, y: 0, width: 1180, height: 650 };

const MATH = {
  residualIn:
    "<math><msub><mi>r</mi><mi>l</mi></msub></math>",
  normAttention:
    "<math><mi>x</mi><mo>=</mo><mi>RMSNorm</mi><mo>(</mo><msub><mi>r</mi><mi>l</mi></msub><mo>)</mo></math>",
  q:
    "<math><mi>Q</mi><mo>=</mo><mi>x</mi><msub><mi>W</mi><mi>Q</mi></msub><mo>∈</mo><msup><mi>ℝ</mi><mn>2048</mn></msup></math>",
  k:
    "<math><mi>K</mi><mo>=</mo><mi>x</mi><msub><mi>W</mi><mi>K</mi></msub><mo>∈</mo><msup><mi>ℝ</mi><mn>1024</mn></msup></math>",
  v:
    "<math><mi>V</mi><mo>=</mo><mi>x</mi><msub><mi>W</mi><mi>V</mi></msub><mo>∈</mo><msup><mi>ℝ</mi><mn>1024</mn></msup></math>",
  qNorm:
    "<math><mover><mi>Q</mi><mo>^</mo></mover><mo>=</mo><mi>RMSNorm</mi><mo>(</mo><mi>Q</mi><mo>)</mo></math>",
  kNorm:
    "<math><mover><mi>K</mi><mo>^</mo></mover><mo>=</mo><mi>RMSNorm</mi><mo>(</mo><mi>K</mi><mo>)</mo></math>",
  ropeQ:
    "<math><mover><mi>Q</mi><mo>~</mo></mover><mo>=</mo><mi>RoPE</mi><mo>(</mo><mover><mi>Q</mi><mo>^</mo></mover><mo>)</mo></math>",
  ropeK:
    "<math><mover><mi>K</mi><mo>~</mo></mover><mo>=</mo><mi>RoPE</mi><mo>(</mo><mover><mi>K</mi><mo>^</mo></mover><mo>)</mo></math>",
  score:
    "<math><mi>S</mi><mo>=</mo><mfrac><mrow><mover><mi>Q</mi><mo>~</mo></mover><msup><mover><mi>K</mi><mo>~</mo></mover><mi>T</mi></msup></mrow><msqrt><msub><mi>d</mi><mi>h</mi></msub></msqrt></mfrac></math>",
  softmax:
    "<math><mi>A</mi><mo>=</mo><mi>softmax</mi><mo>(</mo><mi>S</mi><mo>+</mo><mi>M</mi><mo>)</mo></math>",
  mix:
    "<math><msub><mi>O</mi><mi>h</mi></msub><mo>=</mo><msub><mi>A</mi><mi>h</mi></msub><msub><mi>V</mi><mi>g</mi></msub></math>",
  gqa:
    "<math><mn>16</mn><mi>Q</mi><mo>←</mo><mn>8</mn><mi>K</mi><mo>/</mo><mi>V</mi></math>",
  concat:
    "<math><msub><mi>O</mi><mi>cat</mi></msub><mo>=</mo><msub><mi>Concat</mi><mi>h</mi></msub><mo>(</mo><msub><mi>O</mi><mi>h</mi></msub><mo>)</mo></math>",
  output:
    "<math><msub><mi>Δ</mi><mi>attn</mi></msub><mo>=</mo><msub><mi>O</mi><mi>cat</mi></msub><msub><mi>W</mi><mi>O</mi></msub></math>",
  attentionWrite:
    "<math><msub><mi>Δ</mi><mi>attn</mi></msub></math>",
  residualMid:
    "<math><msup><mi>r</mi><mo>′</mo></msup><mo>=</mo><msub><mi>r</mi><mi>l</mi></msub><mo>+</mo><msub><mi>Δ</mi><mi>attn</mi></msub></math>",
  normMlp:
    "<math><mi>y</mi><mo>=</mo><mi>RMSNorm</mi><mo>(</mo><msup><mi>r</mi><mo>′</mo></msup><mo>)</mo></math>",
  gate:
    "<math><mi>g</mi><mo>=</mo><mi>y</mi><msub><mi>W</mi><mi>g</mi></msub></math>",
  up:
    "<math><mi>u</mi><mo>=</mo><mi>y</mi><msub><mi>W</mi><mi>u</mi></msub></math>",
  silu:
    "<math><mover><mi>g</mi><mo>^</mo></mover><mo>=</mo><mi>SiLU</mi><mo>(</mo><mi>g</mi><mo>)</mo></math>",
  multiply:
    "<math><mi>m</mi><mo>=</mo><mover><mi>g</mi><mo>^</mo></mover><mo>⊙</mo><mi>u</mi></math>",
  down:
    "<math><msub><mi>Δ</mi><mi>mlp</mi></msub><mo>=</mo><mi>m</mi><msub><mi>W</mi><mi>d</mi></msub></math>",
  mlpWrite:
    "<math><msub><mi>Δ</mi><mi>mlp</mi></msub></math>",
  residualOut:
    "<math><msub><mi>r</mi><mrow><mi>l</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>=</mo><msup><mi>r</mi><mo>′</mo></msup><mo>+</mo><msub><mi>Δ</mi><mi>mlp</mi></msub></math>",
};

const NODE_DEFINITIONS = [
  {
    id: "residual_in",
    title: "Residual · pre",
    formula: MATH.residualIn,
    x: 82,
    y: 70,
    width: 132,
    height: 66,
    group: "residual",
  },
  {
    id: "attention_norm",
    title: "RMSNorm · attn",
    formula: MATH.normAttention,
    x: 240,
    y: 95,
    width: 148,
    height: 62,
    group: "norm",
  },
  {
    id: "q_proj",
    title: "Q projection · 16 heads",
    formula: MATH.q,
    formulaSize: 13,
    x: 390,
    y: 30,
    width: 142,
    height: 58,
    group: "qk",
  },
  {
    id: "k_proj",
    title: "K projection · 8 heads",
    formula: MATH.k,
    formulaSize: 13,
    x: 390,
    y: 100,
    width: 142,
    height: 58,
    group: "qk",
  },
  {
    id: "v_proj",
    title: "V projection · 8 heads",
    formula: MATH.v,
    formulaSize: 13,
    x: 390,
    y: 205,
    width: 142,
    height: 58,
    group: "ov",
  },
  {
    id: "q_norm",
    title: "Q head RMSNorm",
    formula: MATH.qNorm,
    formulaSize: 13,
    x: 535,
    y: 30,
    width: 126,
    height: 58,
    group: "norm",
  },
  {
    id: "k_norm",
    title: "K head RMSNorm",
    formula: MATH.kNorm,
    formulaSize: 13,
    x: 535,
    y: 100,
    width: 126,
    height: 58,
    group: "norm",
  },
  {
    id: "rope_q",
    title: "Rotary position",
    formula: MATH.ropeQ,
    x: 670,
    y: 30,
    width: 114,
    height: 58,
    group: "qk",
    derived: true,
  },
  {
    id: "rope_k",
    title: "Rotary position",
    formula: MATH.ropeK,
    x: 670,
    y: 100,
    width: 114,
    height: 58,
    group: "qk",
    derived: true,
  },
  {
    id: "qk_score",
    title: "Attention score",
    formula: MATH.score,
    formulaSize: 14,
    x: 810,
    y: 65,
    width: 122,
    height: 64,
    group: "qk",
    derived: true,
  },
  {
    id: "softmax",
    module: "attention_pattern",
    title: "Masked softmax",
    formula: MATH.softmax,
    formulaSize: 14,
    x: 965,
    y: 65,
    width: 142,
    height: 64,
    group: "attention",
    derived: true,
  },
  {
    id: "gqa",
    title: "GQA head sharing",
    formula: MATH.gqa,
    x: 645,
    y: 205,
    width: 126,
    height: 60,
    group: "attention",
    derived: true,
  },
  {
    id: "ov_mix",
    title: "Value aggregation",
    formula: MATH.mix,
    x: 790,
    y: 205,
    width: 116,
    height: 60,
    group: "ov",
    derived: true,
  },
  {
    id: "head_concat",
    title: "Concat 16 heads",
    formula: MATH.concat,
    formulaSize: 12,
    x: 925,
    y: 205,
    width: 126,
    height: 60,
    group: "ov",
    derived: true,
  },
  {
    id: "o_proj",
    title: "Output projection",
    formula: MATH.output,
    x: 1065,
    y: 205,
    width: 130,
    height: 60,
    group: "ov",
  },
  {
    id: "attention",
    title: "Attention write",
    formula: MATH.attentionWrite,
    x: 1100,
    y: 285,
    width: 118,
    height: 58,
    group: "write",
  },
  {
    id: "residual_mid",
    title: "Residual · mid",
    formula: MATH.residualMid,
    formulaSize: 14,
    x: 82,
    y: 330,
    width: 152,
    height: 66,
    group: "residual",
  },
  {
    id: "mlp_norm",
    title: "RMSNorm · MLP",
    formula: MATH.normMlp,
    x: 240,
    y: 410,
    width: 148,
    height: 62,
    group: "norm",
  },
  {
    id: "gate_proj",
    title: "Gate projection",
    formula: MATH.gate,
    x: 410,
    y: 375,
    width: 112,
    height: 58,
    group: "mlp",
  },
  {
    id: "up_proj",
    title: "Up projection",
    formula: MATH.up,
    x: 410,
    y: 475,
    width: 112,
    height: 58,
    group: "mlp",
  },
  {
    id: "silu",
    title: "SiLU gate",
    formula: MATH.silu,
    x: 560,
    y: 375,
    width: 106,
    height: 58,
    group: "mlp",
    derived: true,
  },
  {
    id: "multiply",
    title: "SwiGLU product",
    formula: MATH.multiply,
    x: 590,
    y: 475,
    width: 112,
    height: 58,
    group: "mlp",
    derived: true,
  },
  {
    id: "down_proj",
    title: "Down projection",
    formula: MATH.down,
    x: 745,
    y: 475,
    width: 122,
    height: 60,
    group: "mlp",
  },
  {
    id: "mlp",
    title: "MLP write",
    formula: MATH.mlpWrite,
    x: 920,
    y: 520,
    width: 112,
    height: 58,
    group: "write",
  },
  {
    id: "residual_out",
    title: "Residual · post",
    formula: MATH.residualOut,
    formulaSize: 14,
    x: 82,
    y: 590,
    width: 140,
    height: 66,
    group: "residual",
  },
];

const EDGE_DEFINITIONS = [
  {
    from: "residual_in",
    to: "residual_mid",
    type: "residual",
    sourcePort: "bottom",
    targetPort: "top",
  },
  {
    from: "residual_in",
    to: "attention_norm",
    type: "read",
    sourcePort: "right",
    targetPort: "left",
  },
  { from: "attention_norm", to: "q_proj", type: "qk", arrow: false },
  { from: "attention_norm", to: "k_proj", type: "qk", arrow: false },
  { from: "attention_norm", to: "v_proj", type: "ov", arrow: false },
  { from: "q_proj", to: "q_norm", type: "qk", arrow: false },
  { from: "k_proj", to: "k_norm", type: "qk", arrow: false },
  { from: "q_norm", to: "rope_q", type: "qk", arrow: false },
  { from: "k_norm", to: "rope_k", type: "qk", arrow: false },
  {
    from: "rope_q",
    to: "qk_score",
    type: "qk",
    targetPort: "left-top",
  },
  {
    from: "rope_k",
    to: "gqa",
    type: "qk",
    sourcePort: "bottom",
    targetPort: "top",
    arrow: false,
  },
  {
    from: "gqa",
    to: "qk_score",
    type: "qk",
    sourcePort: "right-top",
    targetPort: "left-bottom",
  },
  { from: "qk_score", to: "softmax", type: "attention" },
  {
    from: "softmax",
    to: "ov_mix",
    type: "attention",
    sourcePort: "bottom",
    targetPort: "top",
  },
  { from: "v_proj", to: "gqa", type: "ov", arrow: false },
  { from: "gqa", to: "ov_mix", type: "ov" },
  { from: "ov_mix", to: "head_concat", type: "ov", arrow: false },
  { from: "head_concat", to: "o_proj", type: "ov" },
  {
    from: "o_proj",
    to: "attention",
    type: "write",
    sourcePort: "bottom",
    targetPort: "top",
  },
  {
    from: "attention",
    to: "residual_mid",
    type: "write",
    sourcePort: "bottom",
    targetPort: "right",
  },
  {
    from: "residual_mid",
    to: "residual_out",
    type: "residual",
    sourcePort: "bottom",
    targetPort: "top",
  },
  {
    from: "residual_mid",
    to: "mlp_norm",
    type: "read",
    sourcePort: "right",
    targetPort: "left",
  },
  { from: "mlp_norm", to: "gate_proj", type: "mlp", arrow: false },
  { from: "mlp_norm", to: "up_proj", type: "mlp", arrow: false },
  { from: "gate_proj", to: "silu", type: "mlp", arrow: false },
  {
    from: "silu",
    to: "multiply",
    type: "mlp",
    sourcePort: "bottom",
    targetPort: "top",
    arrow: false,
  },
  { from: "up_proj", to: "multiply", type: "mlp", arrow: false },
  { from: "multiply", to: "down_proj", type: "mlp" },
  {
    from: "down_proj",
    to: "mlp",
    type: "write",
    sourcePort: "right",
    targetPort: "left",
  },
  {
    from: "mlp",
    to: "residual_out",
    type: "write",
    sourcePort: "bottom",
    targetPort: "right",
  },
];

const NODE_BY_ID = new Map(NODE_DEFINITIONS.map((node) => [node.id, node]));
const USED_PORTS = new Map(
  NODE_DEFINITIONS.map((node) => [node.id, new Set()]),
);
for (const edge of EDGE_DEFINITIONS) {
  USED_PORTS.get(edge.from)?.add(edge.sourcePort || "right");
  USED_PORTS.get(edge.to)?.add(edge.targetPort || "left");
}

function port(node, side = "right") {
  const halfWidth = node.width / 2;
  const halfHeight = node.height / 2;
  const ports = {
    left: [node.x - halfWidth, node.y],
    "left-top": [node.x - halfWidth, node.y - halfHeight * 0.34],
    "left-bottom": [node.x - halfWidth, node.y + halfHeight * 0.34],
    right: [node.x + halfWidth, node.y],
    "right-top": [node.x + halfWidth, node.y - halfHeight * 0.34],
    "right-bottom": [node.x + halfWidth, node.y + halfHeight * 0.34],
    top: [node.x, node.y - halfHeight],
    bottom: [node.x, node.y + halfHeight],
  };
  return ports[side] || ports.right;
}

function tangent(side = "right", distance = 54) {
  const vectors = {
    left: [-distance, 0],
    "left-top": [-distance, 0],
    "left-bottom": [-distance, 0],
    right: [distance, 0],
    "right-top": [distance, 0],
    "right-bottom": [distance, 0],
    top: [0, -distance],
    bottom: [0, distance],
  };
  return vectors[side] || vectors.right;
}

function edgePath(edge) {
  const source = NODE_BY_ID.get(edge.from);
  const target = NODE_BY_ID.get(edge.to);
  const sourceSide = edge.sourcePort || "right";
  const targetSide = edge.targetPort || "left";
  const [sourceX, sourceY] = port(source, sourceSide);
  const [targetX, targetY] = port(target, targetSide);
  const distance = Math.max(
    34,
    Math.min(92, Math.hypot(targetX - sourceX, targetY - sourceY) * 0.38),
  );
  const [sourceDx, sourceDy] = tangent(sourceSide, distance);
  const [targetDx, targetDy] = tangent(targetSide, distance);
  return [
    `M ${sourceX} ${sourceY}`,
    `C ${sourceX + sourceDx} ${sourceY + sourceDy}`,
    `${targetX + targetDx} ${targetY + targetDy}`,
    `${targetX} ${targetY}`,
  ].join(" ");
}

function number(value, digits = 3) {
  if (value === undefined || value === null) return "—";
  return Number(value).toFixed(digits);
}

export class ComputationGraph {
  constructor(svg, detailElement) {
    this.svg = svg;
    this.detailElement = detailElement;
    this.modules = {};
    this.selected = "residual_in";
    this.view = { ...WORLD };
    this.flashUntil = 0;
    this.dragging = false;
    this.pointer = null;
    this.bind();
    this.render();
    this.fit();
  }

  bind() {
    this.svg.addEventListener(
      "wheel",
      (event) => {
        event.preventDefault();
        this.zoom(
          event.deltaY < 0 ? 1.14 : 0.88,
          event.offsetX,
          event.offsetY,
        );
      },
      { passive: false },
    );
    this.svg.addEventListener("pointerdown", (event) => {
      if (event.target.closest(".graph-node")) return;
      this.dragging = true;
      this.pointer = [event.clientX, event.clientY];
      this.svg.setPointerCapture(event.pointerId);
      this.svg.classList.add("is-panning");
    });
    this.svg.addEventListener("pointermove", (event) => {
      if (!this.dragging) return;
      const rectangle = this.svg.getBoundingClientRect();
      const deltaX = event.clientX - this.pointer[0];
      const deltaY = event.clientY - this.pointer[1];
      this.view.x -= (deltaX / rectangle.width) * this.view.width;
      this.view.y -= (deltaY / rectangle.height) * this.view.height;
      this.pointer = [event.clientX, event.clientY];
      this.applyViewBox();
    });
    this.svg.addEventListener("pointerup", (event) => {
      if (!this.dragging) return;
      this.dragging = false;
      this.svg.releasePointerCapture(event.pointerId);
      this.svg.classList.remove("is-panning");
    });
    this.svg.addEventListener("click", (event) => {
      const group = event.target.closest(".graph-node");
      if (group) this.select(group.dataset.node);
    });
    this.svg.addEventListener("keydown", (event) => {
      if (!["Enter", " "].includes(event.key)) return;
      const group = event.target.closest(".graph-node");
      if (!group) return;
      event.preventDefault();
      this.select(group.dataset.node);
    });
  }

  activation(id) {
    const node = NODE_BY_ID.get(id);
    return this.modules[node?.module || id] || null;
  }

  intensity(id) {
    const rms = Math.abs(this.activation(id)?.rms || 0);
    return Math.min(1, Math.log10(1 + rms) / 1.25);
  }

  edgeStrength(edge) {
    if (edge.type === "residual") return 1;
    const sourceNorm = this.activation(edge.from)?.norm || 0;
    const targetNorm = this.activation(edge.to)?.norm || 0;
    if (!sourceNorm && !targetNorm) return 0;
    return Math.min(1, Math.log10(1 + Math.max(sourceNorm, targetNorm)) / 2.5);
  }

  update(modules, flash = false) {
    this.modules = modules || {};
    if (flash) this.flashUntil = performance.now() + 680;
    this.render();
    this.renderDetail();
  }

  select(id) {
    if (!NODE_BY_ID.has(id)) return;
    this.selected = id;
    this.render();
    this.renderDetail();
    this.svg
      .querySelector(`[data-node="${id}"]`)
      ?.focus({ preventScroll: true });
  }

  fit() {
    this.view = { ...WORLD };
    this.applyViewBox();
  }

  zoom(factor, centerX = this.svg.clientWidth / 2, centerY = this.svg.clientHeight / 2) {
    const rectangle = this.svg.getBoundingClientRect();
    const worldX = this.view.x + (centerX / rectangle.width) * this.view.width;
    const worldY = this.view.y + (centerY / rectangle.height) * this.view.height;
    const nextWidth = Math.max(
      WORLD.width * 0.36,
      Math.min(WORLD.width * 1.15, this.view.width / factor),
    );
    const nextHeight = nextWidth * (WORLD.height / WORLD.width);
    const ratioX = centerX / rectangle.width;
    const ratioY = centerY / rectangle.height;
    this.view = {
      x: worldX - nextWidth * ratioX,
      y: worldY - nextHeight * ratioY,
      width: nextWidth,
      height: nextHeight,
    };
    this.applyViewBox();
  }

  applyViewBox() {
    this.svg.setAttribute(
      "viewBox",
      `${this.view.x} ${this.view.y} ${this.view.width} ${this.view.height}`,
    );
  }

  render() {
    const flashing = performance.now() < this.flashUntil;
    const edges = EDGE_DEFINITIONS.map((edge, index) => {
      const strength = this.edgeStrength(edge);
      return `
        <path
          class="graph-edge graph-edge-${edge.type}"
          d="${edgePath(edge)}"
          ${edge.arrow === false ? "" : `marker-end="url(#graph-arrow-${edge.type})"`}
          style="--edge-strength:${strength}"
          aria-hidden="true"
        />`;
    }).join("");
    const nodes = NODE_DEFINITIONS.map((node) => {
      const summary = this.activation(node.id);
      const intensity = this.intensity(node.id);
      const selected = node.id === this.selected ? "is-selected" : "";
      const updated = flashing && summary ? "is-updated" : "";
      const derived = node.derived ? "is-derived" : "";
      const x = node.x - node.width / 2;
      const y = node.y - node.height / 2;
      const rms = summary?.rms;
      const ports = [...(USED_PORTS.get(node.id) || [])]
        .map((side) => {
          const [portX, portY] = port(node, side);
          return `<circle class="graph-port" cx="${portX}" cy="${portY}" r="2.6" />`;
        })
        .join("");
      return `
        <g
          class="graph-node graph-node-${node.group} ${selected} ${updated} ${derived}"
          data-node="${node.id}"
          tabindex="0"
          role="button"
          aria-label="${node.title}${rms === undefined ? "" : `, RMS ${number(rms)}`}"
        >
          <title>${node.title}${rms === undefined ? "" : ` · RMS ${number(rms)}`}</title>
          <rect class="graph-node-box" x="${x}" y="${y}" width="${node.width}" height="${node.height}" rx="12" />
          <rect
            class="graph-node-heat"
            x="${x}"
            y="${y}"
            width="${node.width}"
            height="${node.height}"
            rx="12"
            style="opacity:${0.08 + intensity * 0.48}"
          />
          ${ports}
          <foreignObject
            x="${x + 5}"
            y="${y + 5}"
            width="${node.width - 10}"
            height="${node.height - 10}"
            pointer-events="none"
          >
            <div
              xmlns="http://www.w3.org/1999/xhtml"
              class="graph-node-copy"
              style="--formula-size:${node.formulaSize || 16}px"
            >
              <span class="graph-node-title">${node.title}</span>
              <span class="graph-node-formula">${node.formula}</span>
              ${rms === undefined ? "" : `<span class="graph-node-value">rms ${number(rms)}</span>`}
            </div>
          </foreignObject>
        </g>`;
    }).join("");

    const markerTypes = [
      "residual",
      "read",
      "qk",
      "ov",
      "attention",
      "mlp",
      "write",
    ];
    const markers = markerTypes
      .map(
        (type) => `
          <marker
            id="graph-arrow-${type}"
            class="graph-arrow graph-arrow-${type}"
            viewBox="0 0 10 10"
            refX="9"
            refY="5"
            markerUnits="userSpaceOnUse"
            markerWidth="8"
            markerHeight="8"
            orient="auto-start-reverse"
          >
            <path d="M 0 0 L 10 5 L 0 10 z" />
          </marker>`,
      )
      .join("");

    this.svg.innerHTML = `
      <title>Transformer layer computation graph</title>
      <desc>Interactive residual, attention, QKVO and SwiGLU computation network. Select a node to inspect its captured activation.</desc>
      <defs>${markers}</defs>
      <g class="graph-zones" aria-hidden="true">
        <rect class="graph-zone graph-zone-attention" x="160" y="8" width="1000" height="315" rx="18" />
        <rect class="graph-zone graph-zone-mlp" x="160" y="342" width="1000" height="294" rx="18" />
      </g>
      <g class="graph-lane-labels" aria-hidden="true">
        <text x="176" y="27">ATTENTION SUBLAYER</text>
        <text x="176" y="625">MLP / SWIGLU SUBLAYER</text>
      </g>
      <g class="graph-edges">${edges}</g>
      <g class="graph-nodes">${nodes}</g>`;
    this.applyViewBox();
  }

  renderDetail() {
    const node = NODE_BY_ID.get(this.selected);
    const summary = this.activation(this.selected);
    if (!node) return;
    if (!summary) {
      this.detailElement.innerHTML = `
        <strong>${node.title}</strong>
        <span>${node.derived
          ? "公式节点由相邻张量计算得到；当前版本不复制这份中间张量。"
          : "当前模式尚未捕获此节点。切换“详细”模式并重新运行。"
        }</span>`;
      return;
    }
    if (summary.top_sources) {
      const sources = summary.top_sources
        .map((item) => `t${item.position}: ${item.weight}`)
        .join(" · ");
      this.detailElement.innerHTML = `
        <strong>${node.title}</strong>
        <span>mean entropy ${summary.mean_entropy} · ${summary.head_entropy.length} heads · top sources ${sources}</span>`;
      return;
    }
    this.detailElement.innerHTML = `
      <strong>${node.title}</strong>
      <span>shape ${summary.shape.join(" × ")} · RMS ${summary.rms} · norm ${summary.norm} · mean ${summary.mean} · std ${summary.std}</span>`;
  }
}

export const graphTopology = {
  nodes: NODE_DEFINITIONS,
  edges: EDGE_DEFINITIONS,
};
