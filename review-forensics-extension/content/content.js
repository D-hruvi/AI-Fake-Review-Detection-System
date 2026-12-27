// Review Forensics — content script.
// Reads the reviews on the page, has the detector score them in the background,
// and shows ONE panel: how far the reviews can be trusted, whether the hotel looks worth
// booking, and what guests say about each topic (the user's priorities first). Individual reviews are never labelled on the page.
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
    allRead: false,       // we reached the last review page
    priorities: new Set(),   // topics the user cares about; kept in this browser only
    expanded: new Set(),     // ids of the sections the user has opened
    saved: [],            // hotels saved to compare; kept in this browser only
    comparing: false,     // showing the comparison instead of this hotel
    note: "",             // short feedback next to the button just used
  };
  // Read until the server says the verdict is clear, within these limits. An older server that
  // doesn't report confidence gets DEFAULT_PAGES. See scripts/sim_stopping.py.
  const MAX_PAGES = 10;
  const DEFAULT_PAGES = 5;
  const MAX_SAVED = 4;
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

      if (!state.items.size) {
        state.status = "error";
        state.error = "The ratings shown here have no written comments, so there is nothing to check.";
        return;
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
    if (state.saved.some((h) => h.key === hotelKey())) saveHotel(); // keep the saved copy current
  }

  // ============================== SAVED HOTELS ==============================
  const hotelKey = () => new URLSearchParams(location.search).get("hotelId") || location.pathname;

  // Another tab may have changed the list, so always start from what is stored.
  async function updateSaved(change) {
    try {
      const { savedHotels } = await chrome.storage.local.get("savedHotels");
      state.saved = change(savedHotels || []);
      await chrome.storage.local.set({ savedHotels: state.saved });
    } catch { state.note = "Couldn't save. Refresh the page and try again."; }
    render();
  }

  function saveHotel() {
    const s = state.shown?.summary;
    if (!s) return;
    const st = s.stats || {}, rep = s.reputation || {}, key = hotelKey();
    const entry = {
      key, url: location.href, name: s.hotel_name || S.getHotelName(), savedAt: Date.now(),
      level: rep.level, label: rep.label, analyzed: st.analyzed || 0, genuine: st.genuine || 0,
      rating: s.ratings?.genuine_only_avg ?? null, siteRating: S.getSiteRating().rating,
      advice: s.recommendation?.label || "", adviceLevel: s.recommendation?.level || "unsure",
      topics: Object.fromEntries((s.aspects || []).map((a) =>
        [a.aspect, { sentiment: a.sentiment, pos: a.positive_guests, neg: a.negative_guests }])),
    };
    return updateSaved((list) => {
      const i = list.findIndex((h) => h.key === key);
      if (i >= 0) return list.map((h, j) => (j === i ? entry : h));
      if (list.length >= MAX_SAVED) { state.note = `You can compare ${MAX_SAVED} hotels. Remove one first.`; return list; }
      return [...list, entry];
    });
  }

  const removeHotel = (key) => updateSaved((list) => list.filter((h) => h.key !== key));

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
      .map((it) => ({ text: it.text, prediction: it.res.prediction, rating: it.rating, signals_breakdown: it.res.signals_breakdown }));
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
  // The whole card (with the guest's name), because star-only ratings all have the same text.
  const cardTexts = async () => (await S.findReviewCards()).cards.map((c) => c.innerText).join("|");
  const anyWritten = async () => (await S.findReviewCards()).cards.some((c) => S.extractReview(c).text);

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
    state.allRead = false;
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
        if (stale() || cur == null) break;
        if (!S.goToPage(cur + 1)) { state.allRead = true; break; }  // last page reached
        const loaded = await waitForPage(cur + 1, before);
        if (stale()) break;
        if (!loaded) {
          // The site did not load the next page (slow, or it is limiting automated clicks).
          // Stop instead of clicking again; the user can still page manually and we pick it up.
          state.pageNote = "The site didn't load more reviews. Open the next review page yourself and we'll include it.";
          break;
        }
        // The default order puts written reviews first, so a page of star-only ratings is the end.
        if (!(await anyWritten())) break;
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

  // Shown as words as well as colours, so the meaning never depends on colour alone.
  const TONE = {
    negative: { label: "Concern", color: "#a3402c", bg: "#f4e2dc", order: 0 },
    mixed:    { label: "Mixed", color: "#8a5a18", bg: "#f4ebd9", order: 1 },
    positive: { label: "Positive", color: "#2f5d43", bg: "#dfe9de", order: 2 },
    limited:  { label: "Few mentions", color: "#565348", bg: "#ece9e1", order: 3 },
  };
  // Chart fills. Checked for colour-blind separation on the panel background; the darker text
  // colours above are too close to each other to sit side by side in a chart.
  const FILL = { good: "#3f8a5f", unsure: "#d9a13a", bad: "#b8442e", main: "#8a6d3b", context: "#a9a495" };
  const ADVICE = { yes: "#2f5d43", mixed: "#8a5a18", caution: "#a3402c", unsure: "#565348" };
  const PRIORITIES = [
    ["Cleanliness", "Cleanliness"], ["Room & Comfort", "Room quality"], ["Safety", "Safety"], ["Staff & Service", "Staff"],
    ["Location", "Location"], ["Food", "Food"], ["Value for Money", "Value for money"],
  ];
  const topicName = (t) => PRIORITIES.find(([topic]) => topic === t)?.[1] || t;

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
    h3 { font-size: 12px; letter-spacing: .06em; text-transform: uppercase; color: #565348; margin: 18px 0 8px; font-weight: 600; }
    .verdict { font-size: 15px; line-height: 1.55; margin: 0; }
    .pct { font-size: 13px; line-height: 1.45; } .pct b { font-size: 24px; margin-right: 4px; }
    .chart { margin-top: 14px; } h3 + .chart { margin-top: 0; }
    .ct { font-size: 12.5px; font-weight: 600; margin-bottom: 6px; } .ct small { font-weight: 400; font-size: 11.5px; color: #6f6b60; }
    .stack { display: flex; gap: 2px; height: 14px; } .stack i { display: block; min-width: 3px; }
    .stack i:first-child { border-radius: 4px 0 0 4px; } .stack i:last-child { border-radius: 0 4px 4px 0; } .stack i:only-child { border-radius: 4px; }
    .key { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12px; color: #565348; margin-top: 7px; }
    .key i { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 5px; } .key b { color: #1b2027; }
    .hb { display: grid; grid-template-columns: 62px 1fr 34px; align-items: center; gap: 8px; font-size: 12px; color: #565348; height: 20px; }
    .hb.star { grid-template-columns: 24px 1fr 34px; height: 16px; } .hb b { color: #1b2027; text-align: right; }
    .track { display: block; height: 10px; border-left: 1px solid #cfc9ba; }
    .track i { display: block; height: 100%; border-radius: 0 4px 4px 0; } .hb.star .track { height: 9px; }
    .dv { display: grid; grid-template-columns: 1fr 1fr; margin: 5px 0 1px 14px; font-size: 11.5px; color: #1b2027; }
    .dv span { display: flex; align-items: center; gap: 5px; height: 12px; }
    .dv span:first-child { justify-content: flex-end; border-right: 1px solid #8b877c; }
    .dv i { display: block; height: 9px; } .dv span:first-child i { border-radius: 4px 0 0 4px; } .dv span:last-child i { border-radius: 0 4px 4px 0; }
    .adv { font-size: 17px; font-weight: 600; margin-bottom: 4px; }
    .pc { font-size: 13px; line-height: 1.5; margin: 2px 0; } .pc b { font-weight: 600; }
    .small { font-size: 11.5px; line-height: 1.45; color: #6f6b60; margin-top: 6px; }
    .chips { display: flex; flex-wrap: wrap; gap: 6px; }
    .chip { border: 1px solid #cfc9ba; background: #fff; color: #1b2027; border-radius: 999px; padding: 5px 10px; font: 500 12px/1.2 inherit; cursor: pointer; }
    .chip[aria-pressed="true"] { background: #1b2027; border-color: #1b2027; color: #fbfaf7; }
    button:focus-visible, summary:focus-visible { outline: 2px solid #8a6d3b; outline-offset: 2px; }
    details { border-top: 1px solid #ece9e1; } details:first-of-type { border-top: none; }
    summary { list-style: none; cursor: pointer; padding: 9px 0; font-size: 13px; line-height: 1.4; }
    summary::-webkit-details-marker { display: none; }
    .row { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
    .row b { font-weight: 600; } .row b::before { content: "▸"; display: inline-block; width: 14px; color: #8b877c; font-weight: 400; }
    details[open] > summary .row b::before { content: "▾"; }
    .sub { color: #565348; font-size: 12px; margin: 2px 0 0 14px; }
    .tag { border-radius: 999px; padding: 2px 8px; font-size: 11.5px; font-weight: 600; white-space: nowrap; }
    .q { border-left: 3px solid; padding: 1px 0 1px 9px; margin: 0 0 9px 14px; font-size: 13px; line-height: 1.45; }
    .q small { display: block; color: #6f6b60; }
    .count { display: flex; justify-content: space-between; font-size: 13px; padding: 4px 0 0 14px; }
    .why { font-size: 12.5px; line-height: 1.45; margin: 0 0 6px 14px; color: #565348; }
    .msg { font-size: 13px; line-height: 1.5; color: #565348; padding: 6px 0; }
    .msg.err { color: #a3402c; }
    .foot { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-top: 16px; padding-top: 12px;
            border-top: 1px solid #ece9e1; font-size: 11.5px; color: #8b877c; }
    .link { background: none; border: none; color: #8a6d3b; font: 600 12px inherit; cursor: pointer; padding: 0; white-space: nowrap; }
    .link:disabled { opacity: .5; cursor: default; }
    .btns { display: flex; flex-direction: column; align-items: flex-end; gap: 6px; }
    .load { text-align: center; padding: 26px 0 10px; } .lt { font-size: 16px; font-weight: 600; margin-top: 14px; }
    .spin { display: inline-block; width: 34px; height: 34px; border-radius: 50%; border: 3px solid #e2ddd0; border-top-color: #8a6d3b;
            animation: spin 1s linear infinite; }
    .spin.small { width: 18px; height: 18px; border-width: 2px; }
    @keyframes spin { to { transform: rotate(360deg) } }
    @media (prefers-reduced-motion: reduce) { .spin { animation: none; } }
    .bar { height: 5px; border-radius: 3px; background: #e2ddd0; overflow: hidden; margin-top: 10px; }
    .bar i { display: block; height: 100%; background: #8a6d3b; }
    .acts { display: flex; align-items: center; gap: 10px; margin-top: 12px; } .acts .small { margin: 0; }
    .btn { border: 1px solid #1b2027; background: #1b2027; color: #fbfaf7; border-radius: 7px; padding: 8px 12px; font: 600 12.5px/1.2 inherit; cursor: pointer; white-space: nowrap; }
    .btn[aria-pressed="true"] { background: #dfe9de; border-color: #2f5d43; color: #2f5d43; }
    .ask { font-size: 13px; line-height: 1.45; padding: 0 0 9px; } .ask small { display: block; font-size: 11.5px; color: #6f6b60; }
    .foot[hidden] { display: none; }
    .cmp { overflow-x: auto; } .cmp table { border-collapse: collapse; width: 100%; font-size: 12.5px; line-height: 1.4; }
    .cmp th, .cmp td { text-align: left; vertical-align: top; padding: 9px 10px 9px 0; border-bottom: 1px solid #ece9e1; min-width: 105px; }
    .cmp th[scope="row"] { font-weight: 500; color: #565348; min-width: 90px; } .cmp th[scope="col"] { font-weight: 600; font-size: 13px; }
    .cmp small { display: block; font-size: 11.5px; font-weight: 400; color: #6f6b60; margin-top: 3px; } .cmp a { color: #1b2027; }
    .cmp .tag { white-space: normal; display: inline-block; }
    .early { margin-top: 8px; font-size: 12px; color: #8a5a18; }
  `;

  const host = document.createElement("div");
  host.setAttribute(UI, "panel");
  const root = host.attachShadow({ mode: "open" });

  // ---------- charts: plain HTML bars, every value also written as text ----------
  function authenticityChart(st) {
    const parts = [["Passed", st.genuine, FILL.good], ["Unclear", st.uncertain, FILL.unsure], ["Suspicious", st.fake, FILL.bad]];
    const label = parts.map(([name, n]) => `${name} ${n}`).join(", ");
    return `<div class="chart"><div class="ct">${st.analyzed} reviews analysed</div>
      <div class="stack" role="img" aria-label="${label}">${parts.filter(([, n]) => n > 0).map(([name, n, c]) =>
        `<i style="flex:${n} 1 0;background:${c}" title="${name}: ${n} of ${st.analyzed}"></i>`).join("")}</div>
      <div class="key">${parts.map(([name, n, c]) => `<span><i style="background:${c}"></i>${name} <b>${n}</b></span>`).join("")}</div></div>`;
  }

  const bar = (name, share, value, color, cls, title) =>
    `<div class="hb ${cls}" title="${title}"><span>${name}</span><span class="track">${share > 0 ? `<i style="width:${share}%;background:${color}"></i>` : ""}</span><b>${value}</b></div>`;

  function ratingChart(siteRating, r) {
    const rows = [["Website", siteRating, FILL.context, "Rating shown on this site"],
                  ["Analysed", r.genuine_only_avg, FILL.main, "Average of the reviews that passed our checks"]].filter(([, v]) => v != null);
    if (!rows.length) return "";
    return `<div class="chart"><div class="ct">Average rating <small>out of 5</small></div>
      ${rows.map(([name, v, c, tip]) => bar(name, 20 * v, Number(v).toFixed(1), c, "", `${tip}: ${v} out of 5`)).join("")}</div>`;
  }

  function starChart(counts) {
    const total = counts ? Object.values(counts).reduce((a, b) => a + b, 0) : 0;
    if (total < 5) return ""; // older server, or too few to show a spread
    const max = Math.max(...Object.values(counts));
    return `<div class="chart"><div class="ct">Stars given <small>in the ${total} rated reviews that passed</small></div>
      ${[5, 4, 3, 2, 1].map((n) => bar(`${n}★`, 100 * counts[n] / max, counts[n], FILL.main, "star", `${counts[n]} of ${total} gave ${n} stars`)).join("")}</div>`;
  }

  // Unhappy guests to the left, happy guests to the right; all topics share one scale (max).
  function opinionBar(a, max) {
    const side = (n) => `width:${80 * n / max}%`;
    const neg = a.negative_guests, pos = a.positive_guests;
    return `<div class="dv" role="img" aria-label="${neg} negative, ${pos} positive" title="${neg} negative, ${pos} positive">
      <span>${neg}<i style="${neg ? `${side(neg)};background:${FILL.bad}` : ""}"></i></span>
      <span><i style="${pos ? `${side(pos)};background:${FILL.good}` : ""}"></i>${pos}</span></div>`;
  }

  // One expandable topic: how many guests liked or disliked it, the site's own score, and quotes.
  function topicRow(a, siteScore, isPriority, max) {
    const t = TONE[a.sentiment] || TONE.limited;
    const quotes = a.quotes || [];
    const worst = isPriority && quotes.find((q) => q.tone === "negative");
    const quote = (q) => `<div class="q" style="border-color:${TONE[q.tone].color}">“${esc(q.text)}”
      <small>${q.tone === "negative" ? "Complaint" : "Praise"}${q.rating ? ` from a ${q.rating}★ review` : ""}</small></div>`;
    const id = `t:${a.aspect}`;
    return `<details data-id="${esc(id)}" ${state.expanded.has(id) ? "open" : ""}>
      <summary><span class="row"><b>${esc(topicName(a.aspect))}</b><span class="tag" style="color:${t.color};background:${t.bg}">${t.label}</span></span>
        ${a.guests != null ? opinionBar(a, max) : ""}
        ${siteScore != null ? `<div class="sub">Website score ${siteScore.toFixed(1)}</div>` : ""}</summary>
      ${quotes.filter((q) => q !== worst).map(quote).join("")
        || (worst ? "" : `<div class="why">No clear quotes about this.</div>`)}
    </details>${worst ? quote(worst) : ""}`;
  }

  function topicsHtml(s) {
    const site = S.getSiteCategories();
    const order = (a) => (TONE[a.sentiment] || TONE.limited).order;
    const all = [...(s.aspects || [])].sort((a, b) => order(a) - order(b)); // concerns first
    const mine = all.filter((a) => state.priorities.has(a.aspect));
    const rest = all.filter((a) => !state.priorities.has(a.aspect));
    const max = Math.max(1, ...all.flatMap((a) => [a.positive_guests || 0, a.negative_guests || 0]));
    const key = all.some((a) => a.guests != null)
      ? `<div class="key" style="margin:0 0 6px"><span><i style="background:${FILL.bad}"></i>Negative</span><span><i style="background:${FILL.good}"></i>Positive</span><span>Number of guests</span></div>` : "";
    const missing = [...state.priorities].filter((t) => !all.some((a) => a.aspect === t));
    return `
      <h3>What matters most to you?</h3>
      <div class="chips">${PRIORITIES.map(([topic, label]) =>
        `<button class="chip" id="p:${esc(topic)}" data-topic="${esc(topic)}" aria-pressed="${state.priorities.has(topic)}">${esc(label)}</button>`).join("")}</div>
      ${state.priorities.size ? `<h3>Your priorities</h3>${mine.length ? key : ""}${mine.map((a) => topicRow(a, site[a.aspect], true, max)).join("")}
        ${missing.length ? `<div class="msg">No opinions about ${esc(missing.map((t) => topicName(t).toLowerCase()).join(", "))} in the reviews we read.</div>` : ""}` : ""}
      <h3>${state.priorities.size ? "Other topics" : "What guests say"}</h3>${mine.length || !rest.length ? "" : key}
      ${rest.map((a) => topicRow(a, site[a.aspect], false, max)).join("") || `<div class="msg">Nothing else stands out.</div>`}`;
  }

  function adviceHtml(s) {
    const rec = s.recommendation;
    if (!rec) return `<h3>What this means for you</h3><p class="verdict serif">${esc(s.verdict)}</p>`; // older server
    const names = (list) => list.map((t) => esc(topicName(t))).join(", ");
    return `<h3>Is this property worth booking?</h3>
      <div class="adv" style="color:${ADVICE[rec.level] || ADVICE.unsure}">${esc(rec.label)}</div>
      ${rec.pros.length ? `<div class="pc"><b style="color:#2f5d43">Guests like:</b> ${names(rec.pros)}</div>` : ""}
      ${rec.cons.length ? `<div class="pc"><b style="color:#a3402c">Things to consider:</b> ${names(rec.cons)}</div>` : ""}
      ${s.verdict_source === "llm" ? `<p class="verdict serif" style="margin-top:8px">${esc(s.verdict)}</p>` : ""}
      <div class="small">Based only on the reviews we analysed. Compare price and location yourself.</div>`;
  }

  // Complaints turned into something to do: a question to settle before paying. The first pattern
  // found in the guests' complaints picks the question; the last entry is the general one.
  const QUESTIONS = {
    "Check-in": [[/check-?\s?out/i, "What time is check-out, and is late check-out possible?"],
                 [/wait|delay|queue|ready/i, "Will my room be ready at check-in time?"],
                 [null, "What are the check-in and check-out times, and what documents do I need?"]],
    "Cleanliness": [[/sheet|linen|towel|pillow/i, "Will the bed linen and towels be freshly changed before I arrive?"],
                    [/bath|toilet|washroom/i, "Can I see a recent photo of the bathroom?"],
                    [null, "How often are rooms cleaned, and can I change rooms if mine isn't clean?"]],
    "Room & Comfort": [[/\bac\b|air.?con|cooling/i, "Is the air conditioning in my room working and recently serviced?"],
                       [/small|cramped|tiny/i, "What is the size of the room I'm booking?"],
                       [null, "Can I see recent photos of the exact room type I'm booking?"]],
    "Safety": [[null, "Is there 24-hour security, CCTV in common areas and a working lock on the room door?"]],
    "Staff & Service": [[null, "Is the front desk open 24 hours, and who do I contact if there's a problem?"]],
    "Location": [[null, "How far is it from the places I'm visiting, and is it easy to get a cab?"]],
    "Food": [[/breakfast/i, "What is served at breakfast, and until what time?"],
             [null, "What food is available, at what times, and does it suit my diet?"]],
    "Value for Money": [[null, "Are there any charges beyond the price shown, such as taxes, parking or a deposit?"]],
    "Noise": [[null, "Can I have a quiet room, away from the road, lift and event areas?"]],
    "Wi-Fi": [[null, "Is Wi-Fi free, and does it work well inside the rooms?"]],
    "Amenities": [[/pool/i, "Will the pool be open during my stay, and at what times?"],
                  [/hot water|geyser/i, "Is hot water available all day?"],
                  [null, "Which facilities will be open during my stay, and do any cost extra?"]],
  };

  function questionsFor(s) {
    const mine = (t) => state.priorities.has(t);
    const list = (s.aspects || [])
      .filter((a) => QUESTIONS[a.aspect] && (["negative", "mixed"].includes(a.sentiment) || (mine(a.aspect) && a.negative_guests > 0)))
      .sort((a, b) => mine(b.aspect) - mine(a.aspect) || (b.negative_guests || 0) - (a.negative_guests || 0))
      .map((a) => {
        const complaints = (a.quotes || []).filter((q) => q.tone === "negative").map((q) => q.text).join(" ");
        const n = a.negative_guests;
        return { mine: mine(a.aspect), q: QUESTIONS[a.aspect].find(([re]) => !re || re.test(complaints))[1],
                 why: `${n ? `${n} guest${n === 1 ? "" : "s"}` : "Some guests"} had complaints about ${topicName(a.aspect).toLowerCase()}` };
      });
    for (const t of state.priorities) {
      if (!(s.aspects || []).some((a) => a.aspect === t)) {
        list.push({ mine: true, q: QUESTIONS[t].at(-1)[1], why: `You care about ${topicName(t).toLowerCase()}, but the reviews we read don't cover it` });
      }
    }
    return list.sort((a, b) => b.mine - a.mine).slice(0, 3); // priorities first
  }

  function questionsHtml(s) {
    const list = questionsFor(s);
    if (!list.length) return "";
    return `<h3>Ask the hotel before booking</h3>
      ${list.map((x) => `<div class="ask">${esc(x.q)}<small>${esc(x.why)}</small></div>`).join("")}
      <button class="link" id="copy">Copy questions</button>`;
  }

  // Saved hotels side by side. No overall winner: that depends on price and what the user wants.
  function compareHtml() {
    const hotels = state.saved;
    const topics = state.priorities.size ? [...state.priorities] : ["Cleanliness", "Room & Comfort", "Staff & Service", "Location", "Food"];
    const tag = (label, c) => `<span class="tag" style="color:${c.color};background:${c.bg}">${esc(label)}</span>`;
    const star = (v) => (v != null ? `<b>${Number(v).toFixed(1)}★</b>` : "–");
    const row = (name, cell) => `<tr><th scope="row">${esc(name)}</th>${hotels.map((h) => `<td>${cell(h)}</td>`).join("")}</tr>`;
    const topic = (h, t) => {
      const a = h.topics?.[t];
      if (!a) return `<small>Not mentioned</small>`;
      const tone = TONE[a.sentiment] || TONE.limited;
      return `${tag(tone.label, tone)}${a.pos != null ? `<small>${a.pos} positive, ${a.neg} negative</small>` : ""}`;
    };
    const worst = (h) => {
      const [t, a] = Object.entries(h.topics || {}).filter(([, a]) => ["negative", "mixed"].includes(a.sentiment))
        .sort(([, a], [, b]) => (b.neg || 0) - (a.neg || 0))[0] || [];
      return t ? `${esc(topicName(t))}${a.neg ? `<small>${a.neg} guest${a.neg === 1 ? "" : "s"}</small>` : ""}` : h.genuine < 10 ? `<small>Too few reviews to say</small>` : "None stands out";
    };
    return `<div class="cmp"><table>
        <tr><td></td>${hotels.map((h) => `<th scope="col">${/^https?:/.test(h.url) && h.key !== hotelKey()
          ? `<a href="${esc(h.url)}" target="_blank" rel="noopener">${esc(h.name)}</a>` : esc(h.name)}
          <small>${h.key === hotelKey() ? "This hotel" : `Checked ${new Date(h.savedAt).toLocaleDateString(undefined, { day: "numeric", month: "short" })}`}</small></th>`).join("")}</tr>
        ${row("Can you trust the reviews?", (h) => `${tag(h.label || "Unknown", LEVEL[h.level] || LEVEL.unknown)}<small>${h.genuine} of ${h.analyzed} passed</small>`)}
        ${row("Worth booking?", (h) => esc(h.advice || "–"))}
        ${row("Analysed rating", (h) => star(h.rating))}
        ${row("Website rating", (h) => star(h.siteRating))}
        ${row("Main complaint", worst)}
        ${topics.map((t) => row(topicName(t), (h) => topic(h, t))).join("")}
        <tr><td></td>${hotels.map((h) => `<td><button class="link" data-remove="${esc(h.key)}" aria-label="Remove ${esc(h.name)}">Remove</button></td>`).join("")}</tr>
      </table></div>
      ${hotels.length < 2 ? `<div class="msg">Open another hotel, check its reviews and save it to compare them here.</div>` : ""}
      <div class="small">${state.priorities.size ? "The topics shown are your priorities." : "Choose what matters to you on a hotel's panel to compare those topics."}
        Results are from the day each hotel was checked. Compare prices yourself.</div>`;
  }

  // Counts for the hotel as a whole. We never say which reviews these are: the detector can be
  // wrong about a single review, and accusing a real guest would be unfair.
  function authenticityHtml(s) {
    const st = s.stats || {};
    const reasons = s.authenticity_reasons || [];
    const row = (label, n, color) => `<div class="count"><span style="color:${color};font-weight:600">${label}</span><span>${n}</span></div>`;
    return `<h3>How we checked the reviews</h3>
      <details data-id="auth" ${state.expanded.has("auth") ? "open" : ""}>
        <summary><span class="row"><b>Authenticity breakdown</b></span></summary>
        ${row("Likely genuine", st.genuine, "#2f5d43")}<div class="why">Natural wording and specific details.</div>
        ${row("Needs verification", st.uncertain, "#8a5a18")}<div class="why">Mixed signals, so we can't tell.</div>
        ${row("Potentially manipulated", st.fake, "#a3402c")}<div class="why">Strong signs of a fake or prompted review.</div>
        ${reasons.length ? `<div class="count"><b>Why reviews didn't pass</b></div>
          ${reasons.map((r) => `<div class="why">${r.count} × ${esc(r.reason)}</div>`).join("")}` : ""}
        <div class="why">These are estimates. A review can match more than one reason, and a short or positive review isn't flagged just for that.</div>
      </details>`;
  }

  function render() {
    if (!state.activated) return;
    const scrollTop = root.querySelector(".panel")?.scrollTop || 0; // re-rendering must not jump
    const focusId = root.activeElement?.id;
    draw();
    const panel = root.querySelector(".panel");
    if (panel) panel.scrollTop = scrollTop;
    if (focusId) root.getElementById(focusId)?.focus({ preventScroll: true });
  }

  function draw() {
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
          ${busy ? "Reading reviews…" : s ? `Reviews: ${esc(rep.label)}` : "Check these reviews"}
          ${rt != null && !busy ? `<span class="muted">· ${rt}★ from ${s.stats?.analyzed || 0} checked</span>` : ""}
        </button>`;
      root.getElementById("open").onclick = openPanel;
      return;
    }

    const isSaved = state.saved.some((h) => h.key === hotelKey());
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
      const st = s.stats || {};
      const early = nChecked > 0 && nChecked < 20
        ? `<div class="early">Only ${nChecked} reviews to go on, so take this as a rough guide.</div>`
        : rep.confident === false && rep.near && rep.level !== "unknown"
          ? `<div class="early">Close call: this hotel is near the line with “${esc(rep.near)}”.</div>` : "";
      const passed = st.analyzed ? Math.round(100 * st.genuine / st.analyzed) : 0;
      content = `
        <div class="rep" style="background:${lv.bg}">
          <span class="ico" style="background:${lv.color}">${lv.icon}</span>
          <div><div class="t">Review trust analysis</div>
            <div class="l" style="color:${lv.color}">${esc(rep.label)}</div>
            ${rep.level === "unknown" ? `<div class="m">${esc(rep.message)}</div>`
              : `<div class="pct"><b>${passed}%</b> of the analysed reviews passed our authenticity checks</div>`}${early}</div>
        </div>
        ${st.analyzed ? authenticityChart(st) : ""}
        ${adviceHtml(s)}
        <div class="acts"><button class="btn" id="save" aria-pressed="${isSaved}">${isSaved ? "✓ Saved to compare" : "Save to compare"}</button>
          ${state.note ? `<span class="small" role="status">${esc(state.note)}</span>` : ""}</div>
        ${questionsHtml(s)}
        ${state.llmAvailable && s.verdict_source !== "llm"
          ? `<button class="link" id="llm" style="margin-top:6px" ${state.llmLoading || state.reading ? "disabled" : ""}>${state.llmLoading ? "Writing…" : "Get a written summary"}</button>` : ""}
        ${site.rating != null || r.genuine_only_avg != null ? "<h3>Ratings</h3>" : ""}
        ${ratingChart(site.rating, r)}
        ${starChart(r.genuine_counts)}
        ${topicsHtml(s)}
        ${authenticityHtml(s)}
        ${state.pageNote ? `<div class="msg">${esc(state.pageNote)}</div>` : ""}
        ${state.status === "error" ? `<div class="msg err">${esc(state.error)}</div>` : ""}`;
    }

    const n = nChecked;
    // "read" = every review collected; "checked" = long enough (8+ words) for the detector.
    const nRead = state.shown?.nRead || 0;
    const shortNote = nRead > n ? ` (${nRead - n} too short to judge)` : "";
    const footText = busy && !s ? "This can take about a minute."
      : nRead ? `Read ${state.allRead ? `all ${nRead}` : nRead} written reviews${shortNote}.${site.count ? ` This hotel has ${site.count.toLocaleString()} ratings; some may have no comment.` : ""}` : "Only reviews shown on this page are checked.";
    const comparing = state.comparing && state.saved.length > 0;
    const width = comparing ? ` style="width:min(${Math.max(360, 140 + 135 * state.saved.length)}px, calc(100vw - 36px))"` : "";
    root.innerHTML = `<style>${CSS}</style>
      <div class="panel"${width}>
        <div class="head">
          <div><div class="brand">Review Forensics</div><h2 class="serif">${comparing ? "Compare hotels" : esc(s?.hotel_name || S.getHotelName())}</h2>
            ${comparing ? `<button class="link" id="back">← Back to this hotel</button>`
              : state.saved.length ? `<button class="link" id="compare">Compare saved hotels (${state.saved.length})</button>` : ""}</div>
          <button class="x" id="close" title="Minimise">×</button>
        </div>
        <div class="body">
          ${comparing ? compareHtml() : content}
          <div class="foot" ${comparing ? "hidden" : ""}>
            <span>${footText}</span>
            <span class="btns">
              <button class="link" id="refresh" ${state.status === "loading" || state.reading ? "disabled" : ""}>Refresh</button>
            </span>
          </div>
        </div>
      </div>`;

    root.getElementById("close").onclick = () => { state.open = false; render(); };
    root.getElementById("refresh").onclick = () => { state.status = "loading"; render(); scan().then(() => { settle(true); render(); }); };
    for (const chip of root.querySelectorAll(".chip")) chip.onclick = () => {
      const t = chip.dataset.topic;
      if (!state.priorities.delete(t)) state.priorities.add(t);
      try { chrome.storage.local.set({ priorities: [...state.priorities] }); } catch {}
      render();
    };
    for (const d of root.querySelectorAll("details")) d.ontoggle = () => {
      if (d.open) state.expanded.add(d.dataset.id); else state.expanded.delete(d.dataset.id);
    };
    const on = (id, fn) => { const el = root.getElementById(id); if (el) el.onclick = fn; };
    const view = (comparing) => { state.comparing = comparing; state.note = ""; render(); root.querySelector(".panel").scrollTop = 0; };
    on("compare", () => view(true));
    on("back", () => view(false));
    on("save", () => { state.note = ""; if (isSaved) removeHotel(hotelKey()); else saveHotel(); });
    on("copy", async (e) => {
      const btn = e.currentTarget;
      try { await navigator.clipboard.writeText(questionsFor(s).map((x) => `- ${x.q}`).join("\n")); btn.textContent = "Copied"; }
      catch { btn.textContent = "Couldn't copy. Select the text instead."; }
    });
    for (const b of root.querySelectorAll("[data-remove]")) b.onclick = () => removeHotel(b.dataset.remove);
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
    state.allRead = false;
    state.comparing = false;
    state.note = "";
    state.expanded.clear();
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
    try {
      const { priorities, savedHotels } = await chrome.storage.local.get(["priorities", "savedHotels"]);
      state.saved = savedHotels || [];
      state.priorities = new Set((priorities || []).filter((t) => PRIORITIES.some(([topic]) => topic === t)));
    } catch {}
    send({ type: "health" }).then((h) => { if (h.ok) { state.llmAvailable = !!h.health.llm_summary; render(); } });
    render();
    observer.observe(document.body, { childList: true, subtree: true });
    // A hotel was saved or removed in another tab.
    if (!state.watching) chrome.storage.onChanged?.addListener((ch, area) => {
      if (area === "local" && ch.savedHotels) { state.saved = ch.savedHotels.newValue || []; render(); }
    });
    state.watching = true;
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
