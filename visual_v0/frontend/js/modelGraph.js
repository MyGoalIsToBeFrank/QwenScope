const PAPER = {
  ink: "#252525",
  muted: "#8d8a81",
  faint: "#deddd6",
  active: "#6b3c3c",
  accent: "#d16000",
  blue: "#2455d6",
  violet: "#8564c9",
  surface: "#f5f3ec",
  white: "#fffefb",
};

const GROUPS = [
  { start: 0, end: 6, label: "EARLY", range: "L01–07" },
  { start: 7, end: 13, label: "MIDDLE", range: "L08–14" },
  { start: 14, end: 20, label: "LATE", range: "L15–21" },
  { start: 21, end: 27, label: "OUTPUT", range: "L22–28" },
];

export class ModelNetworkGraph {
  constructor(canvas, onSelectLayer) {
    this.canvas = canvas;
    this.context = canvas.getContext("2d");
    this.onSelectLayer = onSelectLayer;
    this.layers = [];
    this.selectedLayer = 0;
    this.layerCount = 28;
    this.tokenLookup = new Map();
    this.canvasHeight = 920;
    this.flashUntil = 0;
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas.parentElement);
    this.canvas.addEventListener("click", (event) => this.selectAt(event));
    this.resize();
  }

  resize() {
    const width = Math.max(560, this.canvas.parentElement.clientWidth);
    const ratio = window.devicePixelRatio || 1;
    this.canvas.width = width * ratio;
    this.canvas.height = this.canvasHeight * ratio;
    this.canvas.style.width = `${width}px`;
    this.canvas.style.height = `${this.canvasHeight}px`;
    this.context.setTransform(ratio, 0, 0, ratio, 0, 0);
    this.draw();
  }

  update(
    layers,
    selectedLayer,
    flash = false,
    tokenLookup = new Map(),
    layerCount = 28,
  ) {
    this.layers = layers || [];
    this.selectedLayer = selectedLayer;
    this.tokenLookup = tokenLookup;
    this.layerCount = Math.max(1, layerCount);
    if (flash) this.flashUntil = performance.now() + 700;
    this.draw();
    if (flash) requestAnimationFrame(() => this.animate());
  }

  animate() {
    this.draw();
    if (performance.now() < this.flashUntil) {
      requestAnimationFrame(() => this.animate());
    }
  }

  layerData(index) {
    return this.layers.find((item) => item.layer === index)?.modules || {};
  }

  rowY(layer) {
    const top = 125;
    const bottom = 800;
    const interval = this.layerCount > 1
      ? (bottom - top) / (this.layerCount - 1)
      : 0;
    return bottom - layer * interval;
  }

  intensity(layer, module) {
    const rms = Math.abs(this.layerData(layer)[module]?.rms || 0);
    return Math.min(1, Math.log10(1 + rms) / 1.25);
  }

  arrow(context, x, y, angle, color, size = 4.5) {
    context.save();
    context.translate(x, y);
    context.rotate(angle);
    context.beginPath();
    context.moveTo(0, 0);
    context.lineTo(-size, -size * 0.68);
    context.lineTo(-size, size * 0.68);
    context.closePath();
    context.fillStyle = color;
    context.fill();
    context.restore();
  }

  flow(
    context,
    fromX,
    fromY,
    toX,
    toY,
    active,
    strength,
    color,
  ) {
    const midpoint = (fromX + toX) / 2;
    context.beginPath();
    context.moveTo(fromX, fromY);
    context.bezierCurveTo(midpoint, fromY, midpoint, toY, toX, toY);
    context.strokeStyle = active ? color : "#d8d6ce";
    context.lineWidth = active ? 1.5 + strength * 2.8 : 0.75;
    context.globalAlpha = active ? 0.88 : 0.52;
    context.stroke();
    context.globalAlpha = 1;
    if (active) {
      this.arrow(
        context,
        toX,
        toY,
        Math.atan2(toY - fromY, toX - fromX),
        color,
      );
    }
  }

  residualNode(context, x, y, active, intensity) {
    context.beginPath();
    context.arc(x, y, active ? 7.5 : 6.5, 0, Math.PI * 2);
    context.fillStyle = active
      ? PAPER.active
      : intensity > 0
        ? `rgba(209, 96, 0, ${0.12 + intensity * 0.5})`
        : PAPER.white;
    context.fill();
    context.strokeStyle = active ? PAPER.active : "#aaa79d";
    context.lineWidth = active ? 2.2 : 1.15;
    context.stroke();
  }

  moduleBlock(
    context,
    x,
    y,
    label,
    active,
    intensity,
    color,
  ) {
    const width = 112;
    const height = 19;
    context.beginPath();
    context.roundRect(x - width / 2, y - height / 2, width, height, 6);
    context.fillStyle = active
      ? `rgba(${color === PAPER.accent ? "209,96,0" : "133,100,201"}, ${0.1 + intensity * 0.28})`
      : PAPER.surface;
    context.fill();
    context.strokeStyle = active ? color : "#bbb8ae";
    context.lineWidth = active ? 1.7 : 1;
    context.stroke();

    context.fillStyle = active ? PAPER.ink : "#76736c";
    context.font = "700 8px system-ui";
    context.textAlign = "left";
    context.fillText(label, x - 47, y + 0.5);
    for (let index = 0; index < 4; index += 1) {
      const circleX = x + 5 + index * 16;
      context.beginPath();
      context.arc(circleX, y, 3.3, 0, Math.PI * 2);
      context.fillStyle =
        active && index === 0 ? color : PAPER.white;
      context.fill();
      context.strokeStyle = active ? color : "#aaa79d";
      context.lineWidth = 1;
      context.stroke();
    }
  }

  sourceNodes() {
    const scores = new Map();
    for (const layer of this.layers) {
      const sources = layer.modules?.attention_pattern?.top_sources || [];
      for (const source of sources) {
        const score = scores.get(source.position) || {
          position: source.position,
          total: 0,
          selected: 0,
        };
        score.total += source.weight;
        if (layer.layer === this.selectedLayer) {
          score.selected = Math.max(score.selected, source.weight);
        }
        scores.set(source.position, score);
      }
    }
    return [...scores.values()]
      .sort((left, right) =>
        right.selected - left.selected || right.total - left.total
      )
      .slice(0, 8)
      .sort((left, right) => left.position - right.position);
  }

  drawTokenRouting(context, attentionX, width) {
    const sourceNodes = this.sourceNodes();
    if (!sourceNodes.length) return;
    const tokenY = 886;
    const left = 86;
    const right = width - 44;
    const spacing = sourceNodes.length > 1
      ? (right - left) / (sourceNodes.length - 1)
      : 0;
    const xByPosition = new Map(
      sourceNodes.map((source, index) => [
        source.position,
        sourceNodes.length === 1 ? width / 2 : left + index * spacing,
      ]),
    );

    for (const layer of this.layers) {
      const pattern = layer.modules?.attention_pattern;
      if (!pattern) continue;
      const active = layer.layer === this.selectedLayer;
      const sources = (pattern.top_sources || []).slice(0, active ? 4 : 1);
      for (const source of sources) {
        const sourceX = xByPosition.get(source.position);
        if (sourceX === undefined) continue;
        const targetY = this.rowY(layer.layer);
        context.beginPath();
        context.moveTo(sourceX, tokenY - 15);
        const bendY = tokenY - (tokenY - targetY) * 0.38;
        context.bezierCurveTo(
          sourceX,
          bendY,
          attentionX - 48,
          bendY,
          attentionX,
          targetY,
        );
        context.strokeStyle = active ? PAPER.active : "#c8c4bb";
        context.globalAlpha = active ? 0.7 : 0.06;
        context.lineWidth = active
          ? 1.1 + source.weight * 4.5
          : 0.55;
        context.stroke();
      }
    }
    context.globalAlpha = 1;

    for (const source of sourceNodes) {
      const x = xByPosition.get(source.position);
      const raw = this.tokenLookup.get(source.position) || `t${source.position}`;
      const clean = String(raw).replaceAll("\n", "↵").replaceAll(" ", "·");
      const label = clean.length > 8 ? `${clean.slice(0, 7)}…` : clean;
      context.fillStyle = source.selected > 0 ? "#f4e3d6" : PAPER.surface;
      context.strokeStyle = source.selected > 0 ? PAPER.accent : "#aaa79d";
      context.lineWidth = source.selected > 0 ? 1.5 : 1;
      context.beginPath();
      context.roundRect(x - 28, tokenY - 13, 56, 26, 5);
      context.fill();
      context.stroke();
      context.fillStyle = PAPER.ink;
      context.textAlign = "center";
      context.font = "9px ui-monospace, monospace";
      context.fillText(label, x, tokenY - 1);
      context.fillStyle = "#77746e";
      context.font = "7px ui-monospace, monospace";
      context.fillText(`t${source.position}`, x, tokenY + 8);
    }
  }

  draw() {
    const context = this.context;
    const width = this.canvas.clientWidth;
    context.clearRect(0, 0, width, this.canvasHeight);
    context.fillStyle = PAPER.white;
    context.fillRect(0, 0, width, this.canvasHeight);

    const residualX = Math.max(122, width * 0.2);
    const attentionX = Math.max(280, width * 0.5);
    const mlpX = Math.min(width - 78, Math.max(440, width * 0.78));
    const chartLeft = 76;
    const chartRight = width - 18;
    const flashing = performance.now() < this.flashUntil;

    const columns = [
      {
        x: residualX,
        width: 96,
        fill: "rgba(36, 85, 214, 0.025)",
        label: "RESIDUAL STREAM",
        color: PAPER.blue,
      },
      {
        x: attentionX,
        width: 132,
        fill: "rgba(209, 96, 0, 0.035)",
        label: "ATTENTION",
        color: PAPER.accent,
      },
      {
        x: mlpX,
        width: 132,
        fill: "rgba(133, 100, 201, 0.035)",
        label: "MLP / SWIGLU",
        color: PAPER.violet,
      },
    ];
    for (const column of columns) {
      context.fillStyle = column.fill;
      context.fillRect(column.x - column.width / 2, 100, column.width, 720);
      context.fillStyle = column.color;
      context.font = "700 9px system-ui";
      context.textAlign = "center";
      context.fillText(column.label, column.x, 38);
    }

    context.fillStyle = "#6f6c65";
    context.font = "600 8px system-ui";
    context.textAlign = "center";
    context.fillText("accumulate", residualX, 53);
    context.fillText("read → route → write", attentionX, 53);
    context.fillText("read → transform → write", mlpX, 53);

    for (const group of GROUPS) {
      if (group.start >= this.layerCount) continue;
      const start = this.rowY(group.start);
      const end = this.rowY(Math.min(group.end, this.layerCount - 1));
      const middle = (start + end) / 2;
      context.fillStyle = "#8b887f";
      context.font = "700 8px system-ui";
      context.textAlign = "right";
      context.fillText(group.label, chartRight, middle - 4);
      context.font = "7px ui-monospace, monospace";
      context.fillText(group.range, chartRight, middle + 7);
      if (group.start > 0) {
        const separator = this.rowY(group.start) + 12;
        context.beginPath();
        context.moveTo(chartLeft, separator);
        context.lineTo(chartRight, separator);
        context.strokeStyle = "#cac7bf";
        context.lineWidth = 1.15;
        context.stroke();
      }
    }

    const selectedY = this.rowY(this.selectedLayer);
    context.fillStyle = "rgba(209, 96, 0, 0.065)";
    context.fillRect(
      chartLeft - 8,
      selectedY - 11.5,
      chartRight - chartLeft + 8,
      23,
    );

    this.drawTokenRouting(context, attentionX, width);

    context.textBaseline = "middle";
    for (let layer = 0; layer < this.layerCount; layer += 1) {
      const y = this.rowY(layer);
      const nextY = layer === this.layerCount - 1
        ? 82
        : this.rowY(layer + 1);
      const selected = layer === this.selectedLayer;
      const residualStrength = this.intensity(layer, "residual_out");
      const attentionStrength = this.intensity(layer, "attention");
      const mlpStrength = this.intensity(layer, "mlp");

      context.beginPath();
      context.moveTo(chartLeft, y);
      context.lineTo(chartRight, y);
      context.strokeStyle = selected ? "#b79a86" : "#e3e1db";
      context.lineWidth = selected ? 1.1 : 0.7;
      context.setLineDash(selected ? [3, 3] : [2, 5]);
      context.stroke();
      context.setLineDash([]);

      context.fillStyle = selected ? PAPER.ink : "#68665f";
      context.textAlign = "left";
      context.font = `${selected ? "750" : "600"} 9px system-ui`;
      context.fillText(
        `Layer ${String(layer + 1).padStart(2, "0")}`,
        12,
        y,
      );

      context.beginPath();
      context.moveTo(residualX, y - 7);
      context.lineTo(residualX, nextY + 7);
      const residualActive = selected || residualStrength > 0.72;
      context.strokeStyle = residualActive ? PAPER.active : "#bdbab1";
      context.lineWidth = residualActive
        ? 1.7 + residualStrength * 2
        : 1.05;
      context.stroke();
      if (selected) {
        this.arrow(context, residualX, nextY + 7, -Math.PI / 2, PAPER.active);
      }

      this.flow(
        context,
        residualX + 7,
        y,
        attentionX - 56,
        y,
        selected,
        attentionStrength,
        PAPER.accent,
      );
      this.flow(
        context,
        attentionX - 56,
        y,
        residualX + 7,
        nextY,
        selected || attentionStrength > 0.8,
        attentionStrength,
        PAPER.accent,
      );
      this.flow(
        context,
        residualX + 7,
        y,
        mlpX - 56,
        y,
        selected,
        mlpStrength,
        PAPER.violet,
      );
      this.flow(
        context,
        mlpX - 56,
        y,
        residualX + 7,
        nextY,
        selected || mlpStrength > 0.8,
        mlpStrength,
        PAPER.violet,
      );

      if (flashing && selected) {
        context.shadowColor = PAPER.accent;
        context.shadowBlur = 12;
      }
      this.residualNode(
        context,
        residualX,
        y,
        selected,
        residualStrength,
      );
      context.shadowBlur = 0;
      this.moduleBlock(
        context,
        attentionX,
        y,
        "ATTN",
        selected,
        attentionStrength,
        PAPER.accent,
      );
      this.moduleBlock(
        context,
        mlpX,
        y,
        "MLP",
        selected,
        mlpStrength,
        PAPER.violet,
      );
    }

    const inputY = 840;
    const outputY = 76;
    for (const [label, y] of [["embedding", inputY], ["output", outputY]]) {
      context.fillStyle = "#e8e5dc";
      context.fillRect(residualX - 61, y - 14, 122, 28);
      context.strokeStyle = "#c5c1b6";
      context.lineWidth = 0.8;
      context.strokeRect(residualX - 61, y - 14, 122, 28);
      context.fillStyle = PAPER.ink;
      context.textAlign = "center";
      context.font = "10px ui-monospace, monospace";
      context.fillText(label, residualX, y);
    }

    if (this.sourceNodes().length) {
      context.fillStyle = "#686868";
      context.textAlign = "left";
      context.font = "700 8px system-ui";
      context.fillText(
        "TOKEN SOURCES · OBSERVED ATTENTION ROUTING",
        10,
        914,
      );
    }
  }

  selectAt(event) {
    const rectangle = this.canvas.getBoundingClientRect();
    const y = event.clientY - rectangle.top;
    let nearest = 0;
    let distance = Number.POSITIVE_INFINITY;
    for (let layer = 0; layer < this.layerCount; layer += 1) {
      const current = Math.abs(this.rowY(layer) - y);
      if (current < distance) {
        nearest = layer;
        distance = current;
      }
    }
    if (distance <= 13) this.onSelectLayer(nearest);
  }
}
