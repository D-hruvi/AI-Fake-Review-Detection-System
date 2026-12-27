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
    summary: null,        // working result, may still change while pages are being read
    shown: null,          // the result on screen; replaced only once reading has finished
    dirty: false,         // reviews were scored since the last summary
    run: 0,               // bumped on reset so work for a previous hotel is dropped
    pagesDone: 0,
    status: "idle", // idle | loading | done | error
    error: "",
    autoExpand: true,
    llmAvailable: false,
    llmLoading: false,
    open: false,
    activated: false,
    url: location.href,
    reading: false,       // auto-reading more review pages
    autoReadDone: false,  // review pages are read once, when the panel is first opened
    pageNote: "",         // shown when the site stops loading more pages
  };
  // Read until the server says the verdict is clear, within these limits. An older server that
  // doesn't report confidence gets DEFAULT_PAGES. See scripts/sim_stopping.py.
  const MAX_PAGES = 10;
  const DEFAULT_PAGES = 5;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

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
    const run = state.run;
    const fresh = [];
    try {
      const { cards } = await S.findReviewCards();
      if (!cards.length) {
        if (!state.items.size) {
          state.status = "error";
          state.error = "We couldn't find reviews yet. Scroll down to the reviews (or open “All reviews”) and we'll check them automatically.";
        } else state.status = "done";
        return;
      }
      if (state.autoExpand) await S.expandTruncated(cards);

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
        if (!state.shown) { state.status = "loading"; render(); }
        const r = await send({ type: "analyze", reviews: fresh });
        if (run !== state.run) return;
        if (!r.ok) throw new Error(r.error);
        for (const res of r.results) {
          const it = state.items.get(String(res.id));
          if (it) it.res = res;
        }
        state.dirty = true;
      }
      // While reading several pages, summarise once at the end (see readMorePages).
      if (state.dirty && !state.reading) await refreshSummary(false);
      if (run !== state.run) return;
      state.status = "done";
      state.error = "";
    } catch (e) {
      if (run !== state.run) return;
      // Forget reviews that were not scored, so the next scan tries them again.
      for (const f of fresh) if (!state.items.get(f.id)?.res) state.items.delete(f.id);
      state.status = "error";
      state.error = friendlyError(e.message || String(e));
    } finally {
      scanning = false;
      settle();
      render();
      if (rescanQueued) { rescanQueued = false; setTimeout(scan, 300); }
      startFirstRead();
    }
  }

  // Put the working result on screen, but only when no more pages are about to be read:
  // a verdict that changes on every page is confusing.
  function settle(force = false) {
    if (state.reading || !state.summary || state.dirty) return;
    if (S.currentPage() != null) {
      if (!state.autoReadDone) return;
      // Once shown, the verdict stays put while the user browses other review pages. It updates
      // on Refresh, or if the site cut our read short and we asked them to open more pages.
      if (state.shown && !force && !state.pageNote) return;
    }
    state.shown = { summary: state.summary, nRead: state.items.size };
  }

  // First time the panel is open with reviews on the page: read the first few pages.
  function startFirstRead() {
    if (!state.open || state.autoReadDone || state.reading || scanning) return;
    if (state.status !== "done" || !state.items.size || S.currentPage() == null) return;
    state.autoReadDone = true;
    readMorePages();
  }

  function friendlyError(msg) {
    if (/reach|respond|fetch/i.test(msg)) return "The review checker is offline right now. Please try again in a minute.";
    return msg;
  }

  async function refreshSummary(useLlm) {
    const run = state.run;
    const reviews = [...state.items.values()]
      .filter((it) => it.res)
      .map((it) => ({ text: it.text, prediction: it.res.prediction, rating: it.rating }));
    if (!reviews.length) return;
    const r = await send({ type: "summarize", payload: { hotel_name: S.getHotelName(), use_llm: useLlm, reviews } });
    if (run !== state.run) return;
    if (!r.ok) throw new Error(r.error);
    state.summary = r.summary;
    state.dirty = false;
  }

  // ============================== MORE PAGES ==============================
  // Only one page of reviews (10 on MakeMyTrip) is on screen at a time. When the user opens
  // the panel we click "next" through the pages, like a person would, until the verdict is
  // clear: a few pages for most hotels, up to MAX_PAGES for close calls. We never call the site's private APIs.
  const cardTexts = async () => (await S.findReviewCards()).cards.map((c) => S.extractReview(c).text).join("|");

  // Wait until the site shows the requested page with new, fully rendered reviews: page number
  // matches, the review list is non-empty and different from before, and it has stopped
  // changing for a moment (sites often show an empty/loading list or render cards in batches).
  async function waitForPage(target, before, timeoutMs = 15000) {
    const deadline = Date.now() + timeoutMs;
    let last = null, stableSince = 0;
    while (Date.now() < deadline) {
      await sleep(250);
      const tx = await cardTexts();
      if (S.currentPage() !== target || !tx || tx === before) { last = null; continue; }
      if (tx !== last) { last = tx; stableSince = Date.now(); continue; }
      if (Date.now() - stableSince >= 800) return true;
    }
    return false;
  }

  async function readMorePages() {
    if (state.reading || S.currentPage() == null) return;
    const run = state.run;
    const stale = () => run !== state.run; // the user moved on to another hotel
    state.reading = true;
    state.pageNote = "";
    state.pagesDone = 0;
    render();
    try {
      for (let done = 1; ; done++) {                                // page 1 is already read
        const rep = state.summary?.reputation;
        const limit = rep && rep.confident === undefined ? DEFAULT_PAGES : MAX_PAGES;
        state.pagesDone = done;
        render();
        if (rep?.confident || done >= limit) break;
        if (done > 1) await sleep(2500);                            // gentle pace between pages
        if (stale()) break;
        const cur = S.currentPage();
        const before = await cardTexts();
        if (stale() || cur == null || !S.goToPage(cur + 1)) break;  // last page reached
        const loaded = await waitForPage(cur + 1, before);
        if (stale()) break;
        if (!loaded) {
          // The site did not load the next page (slow, or it is limiting automated clicks).
          // Stop instead of clicking again; the user can still page manually and we pick it up.
          state.pageNote = "The site didn't load more reviews. Open the next review page yourself and we'll include it.";
          break;
        }
        while (scanning) await sleep(100);
        await scan();
        if (stale() || state.status === "error") break;
        if (state.dirty) await refreshSummary(false);               // is the verdict clear yet?
        if (stale()) break;
      }
      while (scanning) await sleep(100);
      if (!stale() && state.dirty) await refreshSummary(false);
    } catch (e) {
      if (!stale()) { state.status = "error"; state.error = friendlyError(e.message || String(e)); }
    } finally {
      if (!stale()) {
        state.reading = false;
        settle(true);
        render();
      }
    }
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
    .btns { display: flex; flex-direction: column; align-items: flex-end; gap: 6px; }
    .rating small { font-size: 11.5px; color: #8b877c; }
    .rating.site { margin-top: 6px; } .rating.site b { font-size: 16px; color: #565348; }
    .load { text-align: center; padding: 26px 0 10px; } .lt { font-size: 16px; font-weight: 600; margin-top: 14px; }
    .spin { display: inline-block; width: 34px; height: 34px; border-radius: 50%; border: 3px solid #e2ddd0; border-top-color: #8a6d3b;
            animation: spin 1s linear infinite; }
    .spin.small { width: 18px; height: 18px; border-width: 2px; }
    @keyframes spin { to { transform: rotate(360deg) } }
    @media (prefers-reduced-motion: reduce) { .spin { animation: none; } }
    .bar { height: 5px; border-radius: 3px; background: #e2ddd0; overflow: hidden; margin-top: 10px; }
    .bar i { display: block; height: 100%; background: #8a6d3b; }
    .early { margin-top: 8px; font-size: 12px; color: #8a5a18; }
  `;

  const host = document.createElement("div");
  host.setAttribute(UI, "panel");
  const root = host.attachShadow({ mode: "open" });

  function render() {
    if (!state.activated) return;
    if (!host.isConnected) document.documentElement.append(host);
    const s = state.shown?.summary;
    const rep = s?.reputation || { level: "unknown", label: "" };
    const lv = LEVEL[rep.level] || LEVEL.unknown;
    const busy = state.reading || (state.status === "loading" && !s);
    const failed = state.status === "error" && !s && !state.reading;

    if (!state.open) {
      const rt = s?.ratings?.genuine_only_avg;
      root.innerHTML = `<style>${CSS}</style>
        <button class="launcher" id="open" title="See how much you can trust this hotel's reviews">
          ${busy ? `<span class="spin small"></span>` : `<span class="ico" style="background:${lv.bg};color:${lv.color}">${s ? lv.icon : "?"}</span>`}
          ${busy ? "Reading reviews…" : s ? `Reputation: ${esc(rep.label)}` : "Check these reviews"}
          ${rt != null && !busy ? `<span class="muted">· ${rt}★ from ${s.stats?.analyzed || 0} checked</span>` : ""}
        </button>`;
      root.getElementById("open").onclick = openPanel;
      return;
    }

    const nChecked = s?.stats?.analyzed || 0;
    const site = S.getSiteRating();
    const pct = state.reading ? Math.round(100 * state.pagesDone / MAX_PAGES) : 8;
    const progress = `<div class="bar"><i style="width:${pct}%"></i></div>`;
    let content;
    if (!s) {
      content = failed
        ? `<div class="msg err">${esc(state.error)}</div>`
        : `<div class="load" role="status"><span class="spin"></span>
            <div class="lt">Reading the reviews</div>
            <div class="msg">${state.items.size ? `${state.items.size} read so far. ` : ""}You'll see the result once we've finished.</div>
            ${progress}</div>`;
    } else {
      const r = s.ratings || {};
      let ratingRow = "";
      if (r.genuine_only_avg != null && r.all_reviews_avg != null) {
        const diff = Math.abs(r.all_reviews_avg - r.genuine_only_avg) >= 0.15;
        ratingRow = `<div class="rating"><span>Rating from the genuine-looking reviews<br><small>${nChecked} reviews checked</small></span>
          <span>${diff ? `<s>${r.all_reviews_avg}</s> &nbsp;` : ""}<b>${r.genuine_only_avg}★</b></span></div>`;
      }
      if (site.rating != null) {
        ratingRow += `<div class="rating site"><span>Rating shown on this site${site.count ? `<br><small>${site.count.toLocaleString()} ratings</small>` : ""}</span>
          <span><b>${site.rating.toFixed(1)}★</b></span></div>`;
      }
      const early = nChecked > 0 && nChecked < 20
        ? `<div class="early">Only ${nChecked} reviews to go on, so take this as a rough guide.</div>`
        : rep.confident === false && rep.near && rep.level !== "unknown"
          ? `<div class="early">Close call: this hotel is near the line with “${esc(rep.near)}”.</div>` : "";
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
            <div class="m">${esc(rep.message)}</div>${early}</div>
        </div>
        ${promoRow}
        ${ratingRow}
        <h3>What guests experience</h3>
        <p class="verdict serif">${esc(s.verdict)}</p>
        ${state.llmAvailable && s.verdict_source !== "llm"
          ? `<button class="link" id="llm" style="margin-top:6px" ${state.llmLoading || state.reading ? "disabled" : ""}>${state.llmLoading ? "Writing…" : "Get a written summary"}</button>` : ""}
        <h3>Guests like</h3>${list(hl.loves, "#2f5d43")}
        <h3>Guests complain about</h3>${list(hl.complaints, "#a3402c")}
        ${state.pageNote ? `<div class="msg">${esc(state.pageNote)}</div>` : ""}
        ${state.status === "error" ? `<div class="msg err">${esc(state.error)}</div>` : ""}`;
    }

    const n = nChecked;
    const total = site.count ? ` of ${site.count.toLocaleString()}` : "";
    // "read" = every review collected; "checked" = long enough (8+ words) for the detector.
    const nRead = state.shown?.nRead || 0;
    const shortNote = nRead > n ? ` (${nRead - n} too short to judge)` : "";
    const footText = busy && !s ? "This can take about a minute."
      : nRead ? `Read ${nRead}${total} reviews${shortNote}.` : "Only reviews shown on this page are checked.";
    root.innerHTML = `<style>${CSS}</style>
      <div class="panel">
        <div class="head">
          <div><div class="brand">Review Forensics</div><h2 class="serif">${esc(s?.hotel_name || S.getHotelName())}</h2></div>
          <button class="x" id="close" title="Minimise">×</button>
        </div>
        <div class="body">
          ${content}
          <div class="foot">
            <span>${footText}</span>
            <span class="btns">
              <button class="link" id="refresh" ${state.status === "loading" || state.reading ? "disabled" : ""}>Refresh</button>
            </span>
          </div>
        </div>
      </div>`;

    root.getElementById("close").onclick = () => { state.open = false; render(); };
    root.getElementById("refresh").onclick = () => { state.status = "loading"; render(); scan().then(() => { settle(true); render(); }); };
    const llm = root.getElementById("llm");
    if (llm) llm.onclick = async () => {
      state.llmLoading = true; render();
      try { await refreshSummary(true); settle(true); } catch (e) { state.error = friendlyError(e.message); }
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
    state.run++;
    state.items.clear();
    state.summary = null;
    state.shown = null;
    state.dirty = false;
    state.reading = false;
    state.error = "";
    state.status = "idle";
    state.autoReadDone = false;
    state.pageNote = "";
  }

  // ============================== LIFECYCLE ==============================
  let moTimer = null;
  const observer = new MutationObserver((muts) => {
    if (muts.every((m) => m.target.closest?.(`[${UI}]`) || [...m.addedNodes].every((n) => n.nodeType !== 1 || n.hasAttribute?.(UI)))) return;
    clearTimeout(moTimer);
    moTimer = setTimeout(scan, 1500); // new reviews loaded (scroll, "load more", review modal)
  });

  function openPanel() {
    state.open = true;
    render();
    startFirstRead(); // if a scan is still running, it starts the read when it finishes
  }

  async function activate() {
    if (state.activated) { await scan(); return openPanel(); }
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
    if (msg.type === "rf:scan") { state.open = true; activate().then(openPanel).then(() => reply({ ok: true })); return true; }
    if (msg.type === "rf:pick") { (state.activated ? Promise.resolve() : activate()).then(pick); reply({ ok: true }); }
    if (msg.type === "rf:status") {
      reply({ activated: state.activated, status: state.status, error: state.error, count: state.items.size,
              busy: state.reading || state.status === "loading",
              reputation: state.shown?.summary.reputation || null, rating: state.shown?.summary.ratings?.genuine_only_avg ?? null });
    }
  });

  maybeAuto();
})();
