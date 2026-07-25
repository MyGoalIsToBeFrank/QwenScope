export function expandPrefill(payload) {
  return payload.tokens.map((token, tokenIndex) => ({
    ...token,
    phase: "prefill",
    promptIndex: payload.start_index + tokenIndex,
    kvCache: payload.kv_cache,
    outputModules: Object.fromEntries(
      Object.entries(payload.output_modules || {})
        .filter(([, series]) => series.tokens?.[tokenIndex])
        .map(([name, series]) => [name, series.tokens[tokenIndex]]),
    ),
    layers: payload.layers.map((layer) => ({
      layer: layer.layer,
      modules: Object.fromEntries(
        Object.entries(layer.modules)
          .filter(([, series]) => series.tokens?.[tokenIndex])
          .map(([name, series]) => [name, series.tokens[tokenIndex]]),
      ),
    })),
  }));
}

export function decodeToken(payload) {
  return {
    ...payload,
    phase: "decode",
    kvCache: payload.kv_cache,
    outputModules: payload.output_modules || {},
  };
}
