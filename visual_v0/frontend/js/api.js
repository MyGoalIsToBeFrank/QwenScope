export async function fetchJson(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let message = `请求失败：${response.status}`;
    try {
      message = (await response.json()).detail || message;
    } catch {
      // Keep the HTTP status message.
    }
    throw new Error(message);
  }
  return response.json();
}

function parseEventBlock(block) {
  let event = "message";
  const data = [];
  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    if (line.startsWith("data:")) data.push(line.slice(5).trim());
  }
  if (!data.length) return null;
  return { event, payload: JSON.parse(data.join("\n")) };
}

export async function readEventStream(response, callback) {
  if (!response.ok) throw new Error(`请求失败：${response.status}`);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() || "";
    for (const block of blocks) {
      const parsed = parseEventBlock(block);
      if (parsed) callback(parsed.event, parsed.payload);
    }
    if (done) break;
  }
  if (buffer.trim()) {
    const parsed = parseEventBlock(buffer);
    if (parsed) callback(parsed.event, parsed.payload);
  }
}

export function generate(request, callback) {
  return fetch("/api/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  }).then((response) => readEventStream(response, callback));
}

export function replay(runId, callback) {
  return fetch(`/api/runs/${encodeURIComponent(runId)}/replay`).then(
    (response) => readEventStream(response, callback),
  );
}

export function loadWeight(name, offset = 0, limit = 128) {
  return fetchJson(
    `/api/weights?name=${encodeURIComponent(name)}&offset=${offset}&limit=${limit}`,
  );
}

export function runAudit(messages, thinking = false) {
  return fetchJson("/api/audit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      messages,
      thinking,
      tolerance: 0.00001,
    }),
  });
}
