// Review Forensics — content script: scan loop, in-page badges, summary panel.
(() => {
  if (window.__rfLoaded) return;
  window.__rfLoaded = true;

  const S = window.RFScraper;
  const UI = S.UI_ATTR;
  const IS_MMT = /(^|\.)makemytrip\.com$/.test(location.hostname);

  const state = {
    items: new Map(), // id -> { card, text, rating, res }
    nextId: 1,
    summary: null,
    status: "idle", // idle | scanning | done | error | waking
    error: "",
    method: "",
    hideFakes: false,
    autoExpand: true,
    llmAvailable: false,
    llmLoading: false,
    open: false,
    activated: false,
    url: location.href,
  };

  const send = (msg) =>
    new Promise((resolve) => {
      try {
        chrome.runtime.sendMessage(msg, (r) => resolve(r || { ok: false, error: chrome.runtime.lastError?.message || "No response" }));
      } catch (e) {
        resolve({ ok: false, error: "Extension was reloaded — refresh this page." });
      }
    });

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (x) => `${Math.round(x * 100)}%`;

  // On MakeMyTrip, only hotel detail / review pages are relevant.
  const isTargetPage = () => !IS_MMT || /hotel-details|hotel_details|\/reviews|hotelId=/i.test(location.href);

  // ============================== SCAN ==============================
  let scanning = false;
  let rescanQueued = false;

  async function scan() {
    if (scanning) { rescanQueued = true; return; }
    scanning = true;
    try {
      const { cards, method } = await S.findReviewCards();
      state.method = method;
      if (!cards.length) {
        if (!state.items.size) {
          state.status = "error";
          state.error = "No reviews found on this page yet. Scroll to the reviews section or open “All reviews”, then press Rescan. If it still fails, use “Pick a review”.";
        }
        render();
        return;
      }
      if (state.autoExpand) await S.expandTruncated(cards);

      const fresh = [];
      for (const card of cards) {
        let id = card.dataset.rfId;
        const { text, rating } = S.extractReview(card);
        if (!id) {
          // Same review re-rendered by the site's framework -> reuse its id.
          const dup = [...state.items.values()].find((it) => it.text === text);
          id = dup ? dup.id : String(state.nextId++);
          card.dataset.rfId = id;
        }
        const prev = state.items.get(id);
        if (prev && prev.text === text) {
          prev.card = card;
          continue;
        }
        state.items.set(id, { id, card, text, rating, res: null });
        fresh.push({ id, text, rating });
      }

      if (fresh.length) {
        state.status = state.items.size === fresh.length ? "waking" : "scanning";
        render();
        const r = await send({ type: "analyze", reviews: fresh });
        if (!r.ok) throw new Error(r.error);
        for (const res of r.results) {
          const it = state.items.get(String(res.id));
          if (it) it.res = res;
        }
        await refreshSummary(false);
      }
      state.status = "done";
      state.error = "";
    } catch (e) {
      state.status = "error";
      state.error = e.message || String(e);
    } finally {
      for (const it of state.items.values()) decorate(it);
      render();
      scanning = false;
      if (rescanQueued) { rescanQueued = false; setTimeout(scan, 300); }
    }
  }

  async function refreshSummary(useLlm) {
    const reviews = [...state.items.values()]
      .filter((it) => it.res)
      .map((it) => ({ text: it.text, prediction: it.res.prediction, rating: it.rating }));
    if (!reviews.length) return;
    const r = await send({ type: "summarize", payload: { hotel_name: S.getHotelName(), use_llm: useLlm, reviews } });
    if (!r.ok) throw new Error(r.error);
    state.summary = r.summary;
  }

  // ============================== BADGES ==============================
  const BADGE_CSS = `
    :host { all: initial; display: block; margin: 0 0 8px; font-family: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif; }
    .pill { display: inline-flex; align-items: center; gap: 7px; padding: 4px 10px; border-radius: 3px; font-size: 12px;
            font-weight: 600; letter-spacing: .02em; cursor: pointer; border: 1.5px solid currentColor; user-select: none; }
    .pill .p { font-weight: 500; opacity: .85; font-family: "IBM Plex Mono", ui-monospace, monospace; }
    .fake { color: #a3402c; background: #f4e2dc; }
    .real { color: #2f5d43; background: #dfe9de; }
    .uncertain { color: #8a5a18; background: #f4ebd9; }
    .too_short { color: #565348; background: #ece9e1; }
    .why { display: none; margin-top: 6px; padding: 9px 11px; background: #fbfaf7; border: 1px solid #d8d4c8; border-radius: 3px;
           color: #1b2027; font-size: 12px; line-height: 1.5; max-width: 520px; }
    .open .why { display: block; }
    .row { display: flex; gap: 10px; align-items: center; margin: 3px 0; font-family: "IBM Plex Mono", ui-monospace, monospace; font-size: 11px; color: #565348; }
    .track { flex: 1; height: 5px; background: #d8d4c8; border-radius: 2px; overflow: hidden; max-width: 160px; }
    .fill { height: 100%; }
    ul { margin: 6px 0 0; padding-left: 16px; } li { margin: 2px 0; }
    .note { color: #565348; font-size: 11px; margin-top: 6px; }
  `;
  const LABEL = { fake: "⚠ Likely fake", real: "✓ Likely genuine", uncertain: "? Mixed signals", too_short: "– Too short to judge" };
  const color = (p) => (p >= 0.6 ? "#a3402c" : p <= 0.4 ? "#2f5d43" : "#8a5a18");

  function decorate(it) {
    const { card, res } = it;
    if (!card || !res || !card.isConnected) return;
    let host = card.querySelector(`:scope > [${UI}="badge"]`);
    if (!host) {
      host = document.createElement("div");
      host.setAttribute(UI, "badge");
      host.attachShadow({ mode: "open" });
      card.prepend(host);
      host.addEventListener("click", (e) => { e.stopPropagation(); e.preventDefault(); host.shadowRoot.querySelector(".wrap").classList.toggle("open"); });
    }
    if (host.dataset.pred === res.prediction + res.p_fake) return;
    host.dataset.pred = res.prediction + res.p_fake;

    const pred = res.prediction;
    const meta = pred === "too_short" ? "" : `<span class="p">${pct(res.p_fake)} fake risk</span>`;
    const why = pred === "too_short"
      ? `<div class="note">Reviews under ${S.MIN_WORDS} words don't carry enough signal for a reliable call.</div>`
      : `
        <div class="row">Discourse/bot <div class="track"><div class="fill" style="width:${pct(res.signals_breakdown.traditional_bot)};background:${color(res.signals_breakdown.traditional_bot)}"></div></div>${pct(res.signals_breakdown.traditional_bot)}</div>
        <div class="row">LLM style&nbsp;&nbsp;&nbsp; <div class="track"><div class="fill" style="width:${pct(res.signals_breakdown.llm_style)};background:${color(res.signals_breakdown.llm_style)}"></div></div>${pct(res.signals_breakdown.llm_style)}</div>
        ${res.reasons?.length ? `<ul>${res.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>` : ""}
        <div class="note">Forensic signal, not proof. Click to collapse.</div>`;
    host.shadowRoot.innerHTML = `<style>${BADGE_CSS}</style>
      <div class="wrap"><span class="pill ${pred}" title="Click for details">${LABEL[pred]} ${meta}</span><div class="why">${why}</div></div>`;

    card.style.outline = pred === "fake" ? "2px dashed rgba(163,64,44,.55)" : "";
    card.style.outlineOffset = pred === "fake" ? "3px" : "";
    applyHide(it);
  }

  function applyHide(it) {
    if (!it.card) return;
    const hide = state.hideFakes && it.res?.prediction === "fake";
    if (hide && it.card.dataset.rfHidden !== "1") {
      it.card.dataset.rfHidden = "1";
      it.card.dataset.rfPrevDisplay = it.card.style.display || "";
      it.card.style.display = "none";
    } else if (!hide && it.card.dataset.rfHidden === "1") {
      it.card.dataset.rfHidden = "0";
      it.card.style.display = it.card.dataset.rfPrevDisplay || "";
    }
  }

  // ============================== PANEL ==============================
  const PANEL_CSS = `
    :host { all: initial; position: fixed; right: 18px; bottom: 18px; z-index: 2147483000;
            font-family: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif; color: #1b2027; }
    * { box-sizing: border-box; }
    .mono { font-family: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace; }
    .serif { font-family: "Newsreader", Georgia, "Times New Roman", serif; }
    .launcher { display: flex; align-items: center; gap: 10px; background: #1b2027; color: #fbfaf7; border: none; border-radius: 3px;
                padding: 10px 14px; cursor: pointer; box-shadow: 0 6px 24px rgba(0,0,0,.22); font-size: 12px; letter-spacing: .06em; text-transform: uppercase; }
    .launcher .score { background: #fbfaf7; color: #1b2027; border-radius: 2px; padding: 2px 7px; font-weight: 600; letter-spacing: 0; }
    .launcher .dot { width: 8px; height: 8px; border-radius: 50%; background: #8a6d3b; }
    .launcher .dot.busy { animation: pulse 1s infinite; } @keyframes pulse { 50% { opacity: .25 } }
    .panel { width: 380px; max-height: min(78vh, 720px); overflow: auto; background: #f1efe9; border: 1px solid #d8d4c8;
             border-radius: 3px; box-shadow: 0 10px 40px rgba(0,0,0,.25); }
    .head { position: sticky; top: 0; background: #f1efe9; padding: 14px 16px 10px; border-bottom: 1px solid #d8d4c8; z-index: 1; }
    .eyebrow { font-size: 10.5px; letter-spacing: .12em; text-transform: uppercase; color: #8a6d3b; display: flex; justify-content: space-between; align-items: center; }
    .x { background: none; border: none; font-size: 18px; color: #565348; cursor: pointer; padding: 0 2px; line-height: 1; }
    h2 { font-size: 19px; font-weight: 500; margin: 6px 0 0; line-height: 1.25; }
    .body { padding: 14px 16px 16px; }
    .status { font-size: 11.5px; color: #565348; margin-bottom: 12px; }
    .status.err { color: #a3402c; background: #f4e2dc; padding: 8px 10px; border-radius: 2px; line-height: 1.45; }
    .trust { display: flex; gap: 14px; align-items: center; margin-bottom: 12px; }
    .big { font-size: 40px; line-height: 1; font-weight: 600; }
    .stamp { display: inline-block; font-style: italic; font-weight: 600; font-size: 15px; padding: 2px 10px; border: 2px solid currentColor; border-radius: 3px; transform: rotate(-2deg); }
    .sub { font-size: 11.5px; color: #565348; margin-top: 4px; }
    .stack { display: flex; height: 8px; border-radius: 2px; overflow: hidden; background: #d8d4c8; margin: 4px 0 6px; }
    .legend { display: flex; gap: 12px; font-size: 11px; color: #565348; flex-wrap: wrap; }
    .sw { display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 4px; }
    .card { background: #fbfaf7; border: 1px solid #d8d4c8; border-radius: 2px; padding: 11px 12px; margin: 12px 0; }
    .label { font-size: 10.5px; letter-spacing: .09em; text-transform: uppercase; color: #565348; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }
    .ratings { display: flex; align-items: baseline; gap: 10px; font-size: 13px; }
    .ratings b { font-size: 20px; }
    .verdict { font-size: 14px; line-height: 1.55; }
    .tag { font-size: 10px; padding: 1px 6px; border-radius: 2px; background: #ece9e1; color: #565348; letter-spacing: .04em; text-transform: none; }
    details { border-bottom: 1px solid #d8d4c8; padding: 7px 0; } details:last-child { border-bottom: none; }
    summary { list-style: none; cursor: pointer; display: grid; grid-template-columns: 1fr 74px 40px; gap: 8px; align-items: center; font-size: 12.5px; }
    summary::-webkit-details-marker { display: none; }
    .bar { height: 5px; background: #f4e2dc; border-radius: 2px; overflow: hidden; } .bar > div { height: 100%; background: #2f5d43; }
    .snip { font-size: 12px; line-height: 1.45; margin: 6px 0 0; padding-left: 10px; border-left: 2px solid; }
    .snip.pro { border-color: #2f5d43; } .snip.con { border-color: #a3402c; }
    .controls { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
    button.b { font-size: 11px; letter-spacing: .05em; text-transform: uppercase; background: #1b2027; color: #fbfaf7; border: none;
               padding: 8px 11px; border-radius: 2px; cursor: pointer; }
    button.b.ghost { background: transparent; color: #1b2027; border: 1px solid #1b2027; }
    button.b:disabled { opacity: .4; cursor: default; }
    .toggle { display: flex; align-items: center; gap: 8px; font-size: 12px; margin-top: 12px; cursor: pointer; }
    .foot { font-size: 10.5px; color: #565348; margin-top: 14px; line-height: 1.5; border-top: 1px solid #d8d4c8; padding-top: 10px; }
    .muted { color: #565348; font-size: 12px; }
  `;

  const panelHost = document.createElement("div");
  panelHost.setAttribute(UI, "panel");
  const root = panelHost.attachShadow({ mode: "open" });

  function trustLabel(t) {
    if (t == null) return { text: "—", color: "#565348" };
    if (t >= 75) return { text: "High trust", color: "#2f5d43" };
    if (t >= 55) return { text: "Mixed", color: "#8a5a18" };
    return { text: "Low trust", color: "#a3402c" };
  }

  function statusLine() {
    const n = state.items.size;
    switch (state.status) {
      case "waking": return `<div class="status mono">Analysing ${n} reviews… (first request can take up to a minute if the server is waking)</div>`;
      case "scanning": return `<div class="status mono">Analysing new reviews… ${n} found so far</div>`;
      case "error": return `<div class="status err">${esc(state.error)}</div>`;
      case "done": return `<div class="status mono">${n} reviews on page · found via ${esc(state.method)}</div>`;
      default: return `<div class="status mono">Ready.</div>`;
    }
  }

  function render() {
    if (!state.activated) return;
    if (!panelHost.isConnected) document.documentElement.append(panelHost);
    const s = state.summary;
    const busy = state.status === "scanning" || state.status === "waking";

    if (!state.open) {
      const t = s?.stats?.trust_score;
      const tl = trustLabel(t);
      root.innerHTML = `<style>${PANEL_CSS}</style>
        <button class="launcher mono" id="launch" title="Open Review Forensics">
          <span class="dot ${busy ? "busy" : ""}" style="background:${state.status === "error" ? "#a3402c" : tl.color}"></span>
          Review Forensics ${t != null ? `<span class="score">Trust ${t}</span>` : ""}
        </button>`;
      root.getElementById("launch").onclick = () => { state.open = true; render(); };
      return;
    }

    const st = s?.stats;
    const tl = trustLabel(st?.trust_score);
    const total = st ? st.genuine + st.uncertain + st.fake : 0;
    const w = (k) => (total ? (100 * st[k]) / total : 0);
    const hiddenCount = [...state.items.values()].filter((it) => it.res?.prediction === "fake").length;

    const ratingsBlock = s?.ratings?.all_reviews_avg != null
      ? `<div class="card"><div class="label mono">Rating, adjusted for trust</div>
          <div class="ratings"><span>All reviews <b>${s.ratings.all_reviews_avg}</b></span><span>→</span>
          <span>Genuine only <b style="color:#2f5d43">${s.ratings.genuine_only_avg ?? "—"}</b></span></div>
          <div class="sub">Computed only from ratings visible on reviews on this page.</div></div>`
      : "";

    const aspects = (s?.aspects || []).map((a) => `
      <details><summary><span>${esc(a.aspect)} <span class="muted">· ${a.mentions}</span></span>
        <div class="bar" title="${pct(a.positive_share)} positive"><div style="width:${pct(a.positive_share)}"></div></div>
        <span class="mono" style="font-size:11px;color:${a.sentiment === "positive" ? "#2f5d43" : a.sentiment === "negative" ? "#a3402c" : "#8a5a18"}">${pct(a.positive_share)}</span></summary>
        ${a.top_pro.map((x) => `<p class="snip pro">${esc(x)}</p>`).join("")}
        ${a.top_con.map((x) => `<p class="snip con">${esc(x)}</p>`).join("")}
      </details>`).join("");

    root.innerHTML = `<style>${PANEL_CSS}</style>
      <div class="panel">
        <div class="head">
          <div class="eyebrow mono"><span>Review Forensics</span><button class="x" id="close" title="Minimise">×</button></div>
          <h2 class="serif">${esc(s?.hotel_name || S.getHotelName())}</h2>
        </div>
        <div class="body">
          ${statusLine()}
          ${st ? `
          <div class="trust">
            <div class="big serif" style="color:${tl.color}">${st.trust_score ?? "—"}</div>
            <div><span class="stamp serif" style="color:${tl.color}">${tl.text}</span>
              <div class="sub">Trust score out of 100 · ${st.analyzed} reviews analysed${st.skipped_short ? `, ${st.skipped_short} too short` : ""}</div></div>
          </div>
          <div class="stack"><div style="width:${w("genuine")}%;background:#2f5d43"></div><div style="width:${w("uncertain")}%;background:#c9a15a"></div><div style="width:${w("fake")}%;background:#a3402c"></div></div>
          <div class="legend mono"><span><i class="sw" style="background:#2f5d43"></i>${st.genuine} genuine</span><span><i class="sw" style="background:#c9a15a"></i>${st.uncertain} mixed</span><span><i class="sw" style="background:#a3402c"></i>${st.fake} likely fake</span></div>
          ${ratingsBlock}
          <div class="card"><div class="label mono"><span>What genuine guests say</span><span class="tag">${s.verdict_source === "llm" ? "AI summary" : "Extracted"}</span></div>
            <div class="verdict serif">${esc(s.verdict)}</div>
            ${state.llmAvailable && s.verdict_source !== "llm" ? `<div class="controls"><button class="b ghost" id="llm" ${state.llmLoading ? "disabled" : ""}>${state.llmLoading ? "Writing…" : "Write AI summary"}</button></div>` : ""}
          </div>
          ${aspects ? `<div class="card"><div class="label mono"><span>Aspects (genuine reviews)</span><span>% positive</span></div>${aspects}</div>` : ""}
          ` : ""}
          <label class="toggle"><input type="checkbox" id="hide" ${state.hideFakes ? "checked" : ""}> Hide likely-fake reviews on page${hiddenCount ? ` (${hiddenCount})` : ""}</label>
          <div class="controls">
            <button class="b" id="rescan" ${busy ? "disabled" : ""}>Rescan</button>
            <button class="b ghost" id="pick" ${busy ? "disabled" : ""}>Pick a review</button>
            ${state.method === "picked" ? `<button class="b ghost" id="unpick">Reset picker</button>` : ""}
          </div>
          <div class="foot">Only reviews loaded on this page are analysed. Open the full review list and scroll; new reviews are picked up automatically. Treat results as a forensic signal, not proof.</div>
        </div>
      </div>`;

    root.getElementById("close").onclick = () => { state.open = false; render(); };
    root.getElementById("rescan").onclick = () => scan();
    root.getElementById("hide").onchange = (e) => {
      state.hideFakes = e.target.checked;
      chrome.storage.sync.set({ hideFakes: state.hideFakes });
      for (const it of state.items.values()) applyHide(it);
      render();
    };
    root.getElementById("pick").onclick = pick;
    const un = root.getElementById("unpick");
    if (un) un.onclick = async () => { await S.clearPicked(); resetState(); scan(); };
    const llm = root.getElementById("llm");
    if (llm) llm.onclick = async () => {
      state.llmLoading = true; render();
      try { await refreshSummary(true); if (state.summary.verdict_source !== "llm") throw new Error("AI summary unavailable — showing the extracted summary."); }
      catch (e) { state.status = "error"; state.error = e.message; }
      state.llmLoading = false; render();
    };
  }

  async function pick() {
    state.open = false; render();
    panelHost.style.display = "none";
    const r = await S.startPicker();
    panelHost.style.display = "";
    state.open = true;
    if (r.ok) { resetState(); await scan(); }
    else if (r.error !== "cancelled") { state.status = "error"; state.error = r.error; render(); }
    else render();
  }

  function resetState() {
    for (const it of state.items.values()) {
      if (!it.card) continue;
      it.card.querySelector(`:scope > [${UI}="badge"]`)?.remove();
      it.card.style.outline = "";
      if (it.card.dataset.rfHidden === "1") it.card.style.display = it.card.dataset.rfPrevDisplay || "";
      delete it.card.dataset.rfId;
      delete it.card.dataset.rfHidden;
    }
    state.items.clear();
    state.summary = null;
    state.status = "idle";
  }

  // ============================== LIFECYCLE ==============================
  let moTimer = null;
  const observer = new MutationObserver((muts) => {
    if (muts.every((m) => m.target.closest?.(`[${UI}]`) || [...m.addedNodes].every((n) => n.nodeType !== 1 || n.hasAttribute?.(UI)))) return;
    clearTimeout(moTimer);
    moTimer = setTimeout(() => {
      // Re-attach badges the site's framework may have wiped, then look for new reviews.
      for (const it of state.items.values()) if (it.card?.isConnected) decorate(it);
      scan();
    }, 1500);
  });

  async function activate() {
    if (state.activated) { state.open = true; render(); return scan(); }
    state.activated = true;
    const cfg = await send({ type: "settings" });
    if (cfg.ok) { state.hideFakes = cfg.settings.hideFakes; state.autoExpand = cfg.settings.autoExpand; }
    send({ type: "health" }).then((h) => { if (h.ok) { state.llmAvailable = !!h.health.llm_summary; render(); } });
    render();
    observer.observe(document.body, { childList: true, subtree: true });
    await scan();
  }

  // SPA navigation: MakeMyTrip changes URL without full reloads.
  setInterval(() => {
    if (location.href === state.url) return;
    state.url = location.href;
    resetState();
    if (isTargetPage() && state.activated) scan();
    else if (isTargetPage()) maybeAuto();
    else if (state.activated) { observer.disconnect(); panelHost.remove(); state.activated = false; }
  }, 1000);

  async function maybeAuto() {
    if (!IS_MMT || !isTargetPage()) return;
    const cfg = await send({ type: "settings" });
    if (cfg.ok && cfg.settings.autoScan) activate();
  }

  // Popup -> content commands
  chrome.runtime.onMessage.addListener((msg, _s, reply) => {
    if (msg.type === "rf:scan") { activate().then(() => reply({ ok: true })); return true; }
    if (msg.type === "rf:pick") { (state.activated ? Promise.resolve() : activate()).then(pick); reply({ ok: true }); }
    if (msg.type === "rf:status") {
      reply({ activated: state.activated, status: state.status, error: state.error, count: state.items.size,
              trust: state.summary?.stats?.trust_score ?? null, stats: state.summary?.stats || null });
    }
  });

  maybeAuto();
})();
