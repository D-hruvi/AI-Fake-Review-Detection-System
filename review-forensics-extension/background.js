// Review Forensics — background service worker.
// All network calls to the detector API happen here: extension host permissions
// bypass the host page's CORS/CSP, and results are cached by review-text hash.

const DEFAULTS = { apiBase: "https://verdict-review-detector.onrender.com", autoScan: true, autoExpand: true };
const CHUNK = 100;
const cache = new Map(); // hash -> result (survives while the worker is alive)

async function settings() {
  return { ...DEFAULTS, ...(await chrome.storage.sync.get(Object.keys(DEFAULTS))) };
}

async function hash(text) {
  const buf = await crypto.subtle.digest("SHA-1", new TextEncoder().encode(text));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function api(path, body, timeoutMs = 75000) {
  const { apiBase } = await settings();
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeoutMs); // Render free tier can take ~50s to wake
  try {
    const res = await fetch(apiBase.replace(/\/+$/, "") + path, {
      method: body ? "POST" : "GET",
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: ctrl.signal,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `API error ${res.status}`);
    return data;
  } catch (e) {
    if (e.name === "AbortError") throw new Error("The detector API did not respond in time.");
    if (e instanceof TypeError) throw new Error(`Cannot reach the detector API at ${apiBase}. Is it running?`);
    throw e;
  } finally {
    clearTimeout(t);
  }
}

async function analyze(reviews) {
  // reviews: [{id, text, rating}] -> [{id, ...result}]
  const out = [];
  const todo = [];
  for (const r of reviews) {
    const h = await hash(r.text);
    if (cache.has(h)) out.push({ ...cache.get(h), id: r.id, rating: r.rating ?? null });
    else todo.push({ ...r, _h: h });
  }
  for (let i = 0; i < todo.length; i += CHUNK) {
    const chunk = todo.slice(i, i + CHUNK);
    const data = await api("/api/analyze_batch", {
      summarize: false,
      reviews: chunk.map(({ id, text, rating }) => ({ id, text, rating })),
    });
    const byId = new Map(data.results.map((r) => [r.id, r]));
    for (const r of chunk) {
      const res = byId.get(String(r.id));
      if (!res) continue;
      cache.set(r._h, res);
      out.push(res);
    }
  }
  return out;
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  (async () => {
    switch (msg.type) {
      case "analyze":
        return { ok: true, results: await analyze(msg.reviews) };
      case "summarize":
        return { ok: true, summary: await api("/api/summarize", msg.payload, msg.payload.use_llm ? 45000 : 20000) };
      case "health":
        return { ok: true, health: await api("/health", null, 75000) };
      case "settings":
        return { ok: true, settings: await settings() };
      default:
        return { ok: false, error: "unknown message" };
    }
  })()
    .then(sendResponse)
    .catch((e) => sendResponse({ ok: false, error: e.message || String(e) }));
  return true; // async response
});

chrome.runtime.onInstalled.addListener(async ({ reason }) => {
  if (reason === "install") {
    await chrome.storage.sync.set(DEFAULTS);
    chrome.runtime.openOptionsPage();
  }
});
