// Review Forensics — content script.
// Reads the reviews on the page, has the detector score them in the background,
// and shows ONE simple panel: how trustworthy the hotel's reputation is and what
// real guests experience. Individual reviews are never labelled on the page.
(() => {
  if (window.__rfLoaded) return;
  window.__rfLoaded = true;

  const S = window.RFScraper;
  const UI = S.UI_ATTR;
  const IS_MMT = /(^|\.)makemytrip\.com$/.test(location.hostname);

  const state = {
    items: new Map(), // id -> { text, rating, res }
    nextId: 1,
    summary: null,
    status: "idle", // idle | loading | done | error
    error: "",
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
      } catch {
        resolve({ ok: false, error: "The extension was updated. Refresh this page." });
      }
    });

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const isTargetPage = () => !IS_MMT || /hotel-details|hotel_details|\/reviews|hotelId=/i.test(location.href);

  // ============================== SCAN ==============================
  let scanning = false;
  let rescanQueued = false;

  async function scan() {
    if (scanning) { rescanQueued = true; return; }
    scanning = true;
    try {
      const { cards } = await S.findReviewCards();
      if (!cards.length) {
        if (!state.items.size) {
          state.status = "error";
          state.error = "We couldn't find reviews yet. Scroll down to the reviews (or open “All reviews”) and we'll check them automatically.";
        }
        return;
      }
      if (state.autoExpand) await S.expandTruncated(cards);

      const fresh = [];
      for (const card of cards) {
        const { text, rating } = S.extractReview(card);
        if (!text) continue;
        // Key reviews by their text, not by DOM element: MakeMyTrip's pagination re-renders
        // new reviews into the same card elements, so an element id would overwrite page 1
        // with page 2. A truncated review ("…") that was later expanded keeps its id.
        const prev = [...state.items.values()].find((it) =>
          it.text === text || (it.text.endsWith("…") && text.startsWith(it.text.slice(0, -1).trimEnd())));
        if (prev && prev.text === text) continue;
        const id = prev ? prev.id : String(state.nextId++);
        state.items.set(id, { id, text, rating, res: null });
        fresh.push({ id, text, rating });
      }

      if (fresh.length) {
        if (!state.summary) { state.status = "loading"; render(); }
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
      state.error = friendlyError(e.message || String(e));
    } finally {
      render();
      scanning = false;
      if (rescanQueued) { rescanQueued = false; setTimeout(scan, 300); }
    }
  }

  function friendlyError(msg) {
    if (/reach|respond|fetch/i.test(msg)) return "The review checker is offline right now. Please try again in a minute.";
    return msg;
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

  // ============================== PANEL ==============================
  const LEVEL = {
    high:    { color: "#2f5d43", bg: "#dfe9de", icon: "✓" },
    medium:  { color: "#8a5a18", bg: "#f4ebd9", icon: "!" },
    low:     { color: "#a3402c", bg: "#f4e2dc", icon: "!" },
    unknown: { color: "#565348", bg: "#ece9e1", icon: "…" },
  };

  const CSS = `
    :host { all: initial; position: fixed; right: 18px; bottom: 18px; z-index: 2147483000;
            font-family: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif; color: #1b2027; }
    * { box-sizing: border-box; }
    .serif { font-family: "Newsreader", Georgia, "Times New Roman", serif; }
    .launcher { display: flex; align-items: center; gap: 10px; background: #1b2027; color: #fbfaf7; border: none; border-radius: 999px;
                padding: 10px 16px 10px 12px; cursor: pointer; box-shadow: 0 6px 24px rgba(0,0,0,.22); font: 500 13px/1 inherit; }
    .ico { width: 22px; height: 22px; border-radius: 50%; display: grid; place-items: center; font-weight: 700; font-size: 12px; }
    .launcher .muted { opacity: .7; font-weight: 400; }
    .busy { animation: pulse 1.1s infinite; } @keyframes pulse { 50% { opacity: .35 } }
    .panel { width: 360px; max-height: min(80vh, 680px); overflow: auto; background: #fbfaf7; border: 1px solid #d8d4c8;
             border-radius: 10px; box-shadow: 0 12px 44px rgba(0,0,0,.25); }
    .head { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; padding: 16px 18px 0; }
    .brand { font-size: 11px; letter-spacing: .1em; text-transform: uppercase; color: #8a6d3b; }
    h2 { font-size: 18px; font-weight: 500; margin: 4px 0 0; line-height: 1.25; }
    .x { background: none; border: none; font-size: 20px; color: #565348; cursor: pointer; line-height: 1; padding: 0; }
    .body { padding: 14px 18px 16px; }
    .rep { border-radius: 8px; padding: 14px; display: flex; gap: 12px; align-items: flex-start; }
    .rep .ico { width: 30px; height: 30px; font-size: 15px; flex-shrink: 0; color: #fff; }
    .rep .t { font-size: 12px; color: #565348; }
    .rep .l { font-size: 20px; font-weight: 600; margin: 1px 0 3px; }
    .rep .m { font-size: 13px; line-height: 1.45; }
    .rating { display: flex; justify-content: space-between; align-items: baseline; margin: 14px 2px 4px; font-size: 13px; color: #565348; }
    .rating b { font-size: 22px; color: #1b2027; } .rating s { color: #8b877c; }
    h3 { font-size: 12px; letter-spacing: .06em; text-transform: uppercase; color: #565348; margin: 18px 0 8px; font-weight: 600; }
    .verdict { font-size: 15px; line-height: 1.55; margin: 0; }
    ul { list-style: none; margin: 0; padding: 0; }
    li { padding: 8px 0; border-top: 1px solid #ece9e1; font-size: 13px; line-height: 1.45; }
    li:first-child { border-top: none; }
    li .a { font-weight: 600; display: flex; gap: 6px; align-items: center; }
    li .q { color: #565348; font-style: italic; margin-top: 2px; }
    .dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }
    .msg { font-size: 13px; line-height: 1.5; color: #565348; padding: 6px 0; }
    .msg.err { color: #a3402c; }
    .foot { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-top: 16px; padding-top: 12px;
            border-top: 1px solid #ece9e1; font-size: 11.5px; color: #8b877c; }
    .link { background: none; border: none; color: #8a6d3b; font: 600 12px inherit; cursor: pointer; padding: 0; white-space: nowrap; }
    .link:disabled { opacity: .5; cursor: default; }
  `;

  const host = document.createElement("div");
  host.setAttribute(UI, "panel");
  const root = host.attachShadow({ mode: "open" });

  function render() {
    if (!state.activated) return;
    if (!host.isConnected) document.documentElement.append(host);
    const s = state.summary;
    const rep = s?.reputation || { level: "unknown", label: "Checking reviews…" };
    const lv = LEVEL[rep.level] || LEVEL.unknown;
    const loading = state.status === "loading" && !s;

    if (!state.open) {
      const rt = s?.ratings?.genuine_only_avg;
      root.innerHTML = `<style>${CSS}</style>
        <button class="launcher" id="open" title="See how much you can trust this hotel's reviews">
          <span class="ico ${loading ? "busy" : ""}" style="background:${lv.bg};color:${lv.color}">${lv.icon}</span>
          ${state.status === "error" && !s ? "Review check" : loading ? "Checking reviews…" : `Reputation: ${esc(rep.label)}`}
          ${rt != null ? `<span class="muted">· ${rt}★ real guests</span>` : ""}
        </button>`;
      root.getElementById("open").onclick = () => { state.open = true; render(); };
      return;
    }

    let content;
    if (!s) {
      content = state.status === "error"
        ? `<div class="msg err">${esc(state.error)}</div>`
        : `<div class="msg">Reading the reviews on this page… The first check can take up to a minute.</div>`;
    } else {
      const r = s.ratings || {};
      let ratingRow = "";
      if (r.genuine_only_avg != null && r.all_reviews_avg != null) {
        const diff = Math.abs(r.all_reviews_avg - r.genuine_only_avg) >= 0.15;
        ratingRow = `<div class="rating"><span>Rating from real guests</span>
          <span>${diff ? `<s>${r.all_reviews_avg}</s> &nbsp;` : ""}<b>${r.genuine_only_avg}★</b></span></div>`;
      }
      const list = (items, color) => items.length
        ? `<ul>${items.map((h) => `<li><div class="a"><span class="dot" style="background:${color}"></span>${esc(h.aspect)}</div><div class="q">“${esc(h.quote)}”</div></li>`).join("")}</ul>`
        : `<div class="msg">Nothing stands out yet.</div>`;
      const hl = s.highlights || { loves: [], complaints: [] };
      const st = s.stats || {};
      // Hotel-level only: never points at which reviews these are.
      const promoRow = st.promotional && st.analyzed
        ? `<div class="msg">${st.promotional} of ${st.analyzed} reviews read like the hotel asked for them
            (very effusive, praising staff by name, no complaints). They count for less in the rating.</div>` : "";

      content = `
        <div class="rep" style="background:${lv.bg}">
          <span class="ico" style="background:${lv.color}">${lv.icon}</span>
          <div><div class="t">How much you can trust these reviews</div>
            <div class="l" style="color:${lv.color}">${esc(rep.label)}</div>
            <div class="m">${esc(rep.message)}</div></div>
        </div>
        ${promoRow}
        ${ratingRow}
        <h3>What guests experience</h3>
        <p class="verdict serif">${esc(s.verdict)}</p>
        ${state.llmAvailable && s.verdict_source !== "llm"
          ? `<button class="link" id="llm" style="margin-top:6px" ${state.llmLoading ? "disabled" : ""}>${state.llmLoading ? "Writing…" : "Get a written summary"}</button>` : ""}
        <h3>Guests like</h3>${list(hl.loves, "#2f5d43")}
        <h3>Guests complain about</h3>${list(hl.complaints, "#a3402c")}
        ${state.status === "error" ? `<div class="msg err">${esc(state.error)}</div>` : ""}`;
    }

    const n = s?.stats?.analyzed || 0;
    root.innerHTML = `<style>${CSS}</style>
      <div class="panel">
        <div class="head">
          <div><div class="brand">Review Forensics</div><h2 class="serif">${esc(s?.hotel_name || S.getHotelName())}</h2></div>
          <button class="x" id="close" title="Minimise">×</button>
        </div>
        <div class="body">
          ${content}
          <div class="foot">
            <span>${n ? `Based on ${n} reviews so far. Open more review pages for a fuller picture.` : "Only reviews shown on this page are checked."}</span>
            <button class="link" id="refresh" ${state.status === "loading" ? "disabled" : ""}>Refresh</button>
          </div>
        </div>
      </div>`;

    root.getElementById("close").onclick = () => { state.open = false; render(); };
    root.getElementById("refresh").onclick = () => scan();
    const llm = root.getElementById("llm");
    if (llm) llm.onclick = async () => {
      state.llmLoading = true; render();
      try { await refreshSummary(true); } catch (e) { state.error = friendlyError(e.message); }
      state.llmLoading = false; render();
    };
  }

  async function pick() {
    state.open = false; render();
    host.style.display = "none";
    const r = await S.startPicker();
    host.style.display = "";
    state.open = true;
    if (r.ok) { resetState(); await scan(); } else render();
  }

  function resetState() {
    state.items.clear();
    state.summary = null;
    state.status = "idle";
  }

  // ============================== LIFECYCLE ==============================
  let moTimer = null;
  const observer = new MutationObserver((muts) => {
    if (muts.every((m) => m.target.closest?.(`[${UI}]`) || [...m.addedNodes].every((n) => n.nodeType !== 1 || n.hasAttribute?.(UI)))) return;
    clearTimeout(moTimer);
    moTimer = setTimeout(scan, 1500); // new reviews loaded (scroll, "load more", review modal)
  });

  async function activate() {
    if (state.activated) { state.open = true; render(); return scan(); }
    state.activated = true;
    const cfg = await send({ type: "settings" });
    if (cfg.ok) state.autoExpand = cfg.settings.autoExpand;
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
    else if (state.activated) { observer.disconnect(); host.remove(); state.activated = false; }
  }, 1000);

  async function maybeAuto() {
    if (!IS_MMT || !isTargetPage()) return;
    const cfg = await send({ type: "settings" });
    if (cfg.ok && cfg.settings.autoScan) activate();
  }

  chrome.runtime.onMessage.addListener((msg, _s, reply) => {
    if (msg.type === "rf:scan") { state.open = true; activate().then(() => reply({ ok: true })); return true; }
    if (msg.type === "rf:pick") { (state.activated ? Promise.resolve() : activate()).then(pick); reply({ ok: true }); }
    if (msg.type === "rf:status") {
      reply({ activated: state.activated, status: state.status, error: state.error, count: state.items.size,
              reputation: state.summary?.reputation || null, rating: state.summary?.ratings?.genuine_only_avg ?? null });
    }
  });

  maybeAuto();
})();
