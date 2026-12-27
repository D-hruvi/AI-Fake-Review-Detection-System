// Review Forensics — review discovery & extraction.
// Strategy (in order):
//   1. A selector the user taught us for this site via "Pick a review" (saved per hostname).
//   2. Site adapter selectors (MakeMyTrip class-name patterns; these change, so they are hints).
//   3. Structural heuristic: repeated sibling cards with review-like content.
(() => {
  if (window.RFScraper) return;

  const UI_ATTR = "data-rf-ui";
  const MIN_WORDS = 8;

  const ADAPTERS = {
    "makemytrip.com": {
      // Verified on live hotel pages (Dec 2026): div.userRvs__item > header (rating + title),
      // p.reviewText (guest's words), div.replyMsg (hotel's reply, must be ignored).
      cards: [
        '.userRvs__item',
        '[class*="reviewCard" i]',
        '[class*="userReview" i]:not([class*="userReviews" i])',
        '[class*="review-card" i]',
        '[class*="rvwCard" i]',
        '[class*="ugcReview" i]',
        '[data-testid*="review" i][data-testid*="card" i]',
        '[class*="reviewsList" i] > li',
        '[class*="reviewList" i] > div',
        '[class*="reviewsContainer" i] > div',
      ],
      body: ['.reviewText'],
      title: ['.userRvs__itemHdr p'],
      // Shown in place of the guest's words when they left only a star rating.
      noComment: /^this review does not contain any comments\.?$/i,
      rating: ['.userRvs__rtng'],
      siteRating: ['.ovrlRating__rating'],
      siteCategory: '.ratingCat__listItem',
      siteCount: ['.ovrlRating__subTitle', '[class*="ovrlRating"] .lowText'],
      pagination: '#detpg_review_ratings_pagination',
      hotelName: ['h1', '[id*="hotelName" i]', '[class*="hotelName" i]', '[data-testid*="hotel-name" i]'],
    },
  };

  const MONTH = /\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b/i;
  const RATING_TEXT = /^\s*([1-5](?:\.\d)?)\s*(?:\/\s*5|out of 5|★)?\s*$/i;
  const RATING_ARIA = /([1-5](?:\.\d)?)\s*(?:\/|out of)\s*5/i;
  // Owner / management replies live inside the review card on most sites; never read them as the guest's words.
  const REPLY_CLASS = /(^|[\s_-])(reply|replies|response|mgmt|management|owner)/i;
  const isReplyEl = (el) => REPLY_CLASS.test(typeof el.className === "string" ? el.className : "");
  const UI_NOISE = /^(read|show|view|see)\s*(more|less|all)\b|^helpful|^report|^reply|^share/i;

  const endSentence = (s) => (/[.!?…]$/.test(s) ? s : s + ".");
  const words = (s) => (s || "").trim().split(/\s+/).filter(Boolean).length;
  const visible = (el) => !!(el.offsetWidth || el.offsetHeight || el.getClientRects().length);
  const isOurs = (el) => !!el.closest(`[${UI_ATTR}]`);
  // window.__rfTestHost lets the local test page (tests/extension_mock) use a site adapter. In the
  // real extension the content script runs in an isolated world, so a web page cannot set it.
  const siteKey = () => (window.__rfTestHost || location.hostname).replace(/^www\./, "");
  const adapter = () => {
    const h = siteKey();
    return Object.entries(ADAPTERS).find(([k]) => h === k || h.endsWith("." + k))?.[1];
  };

  // ---------- candidate filtering ----------
  function reviewLikeness(el) {
    const txt = el.innerText || "";
    const w = words(txt);
    if (w < MIN_WORDS + 4 || w > 1200) return 0;
    let s = 1;
    if (MONTH.test(txt) || /\b\d+\s+(day|week|month|year)s?\s+ago\b/i.test(txt)) s += 1;
    if (findRating(el) != null) s += 1.5;
    if (/\b(stayed|stay|room|staff|hotel|check-?in|location|food|breakfast|trip)\b/i.test(txt)) s += 1;
    if ((txt.match(/[.!?]/g) || []).length >= 2) s += 0.5;
    if ((txt.match(/₹|rs\.?\s?\d|\$\d/gi) || []).length >= 2) s -= 2; // price listings, not reviews
    const links = el.querySelectorAll("a").length;
    if (links > 6) s -= 1.5;
    return Math.max(s, 0);
  }

  // Keep outermost-but-not-container elements: drop any candidate that contains another candidate.
  function minimalSet(els) {
    const arr = [...new Set(els)].filter((e) => !isOurs(e) && visible(e));
    return arr.filter((e) => !arr.some((o) => o !== e && e.contains(o)));
  }

  function bySelectors(selectors) {
    for (const sel of selectors) {
      let found = [];
      try { found = [...document.querySelectorAll(sel)]; } catch { continue; }
      found = minimalSet(found).filter((e) => words(e.innerText) >= MIN_WORDS);
      if (found.length) return { cards: found, method: `adapter:${sel}` };
    }
    return null;
  }

  function heuristic() {
    const groups = new Map(); // parent -> Map(signature -> [els])
    const els = document.body.querySelectorAll("div, li, article, section");
    for (const el of els) {
      if (isOurs(el) || !el.parentElement) continue;
      const w = words(el.innerText);
      if (w < MIN_WORDS + 4 || w > 1200) continue;
      const sig = el.tagName + "." + [...el.classList].slice(0, 2).sort().join(".");
      const p = el.parentElement;
      if (!groups.has(p)) groups.set(p, new Map());
      const m = groups.get(p);
      if (!m.has(sig)) m.set(sig, []);
      m.get(sig).push(el);
    }
    let best = null;
    for (const m of groups.values()) {
      for (const list of m.values()) {
        if (list.length < 2) continue;
        const scores = list.map(reviewLikeness);
        const avg = scores.reduce((a, b) => a + b, 0) / scores.length;
        if (avg < 2.5) continue;
        const score = avg * Math.log2(list.length + 1);
        if (!best || score > best.score) best = { score, list };
      }
    }
    return best ? { cards: best.list.filter(visible), method: "heuristic" } : null;
  }

  async function savedSelector() {
    const { pickedSelectors = {} } = await chrome.storage.local.get("pickedSelectors");
    return pickedSelectors[siteKey()];
  }

  async function findReviewCards() {
    const saved = await savedSelector();
    if (saved) {
      const r = bySelectors([saved]);
      if (r) return { ...r, method: "picked" };
    }
    const a = adapter();
    if (a) {
      const r = bySelectors(a.cards);
      if (r) return r;
    }
    return heuristic() || { cards: [], method: "none" };
  }

  // ---------- per-card extraction ----------
  function findRating(card) {
    for (const el of card.querySelectorAll("[aria-label], [title]")) {
      const m = (el.getAttribute("aria-label") || el.getAttribute("title") || "").match(RATING_ARIA);
      if (m) return parseFloat(m[1]);
    }
    for (const el of card.querySelectorAll("span, div, b, strong, p")) {
      if (el.children.length) continue;
      const m = (el.textContent || "").match(RATING_TEXT);
      if (m) return parseFloat(m[1]);
    }
    return null;
  }

  // Review body = the block with the most prose; title (short bold-ish line) is prepended if present.
  function extractText(card) {
    const blocks = [];
    const walker = document.createTreeWalker(card, NodeFilter.SHOW_ELEMENT, {
      acceptNode: (n) => (isReplyEl(n) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT),
    });
    for (let el = walker.currentNode; el; el = walker.nextNode()) {
      if (isOurs(el)) continue;
      if (["SCRIPT", "STYLE", "BUTTON", "SVG"].includes(el.tagName)) continue;
      const own = [...el.childNodes]
        .filter((n) => n.nodeType === Node.TEXT_NODE || ["SPAN", "B", "I", "EM", "STRONG", "BR"].includes(n.nodeName))
        .map((n) => n.textContent)
        .join(" ")
        .replace(/\s+/g, " ")
        .trim();
      if (own && !UI_NOISE.test(own)) blocks.push({ el, text: own, w: words(own) });
    }
    if (!blocks.length) return (card.innerText || "").trim();
    blocks.sort((a, b) => b.w - a.w);
    let body = blocks[0].text.replace(/\s*(\.\.\.|…)\s*(read|show)\s*more\s*$/i, "…");
    const title = blocks.find((b) => b !== blocks[0] && b.w >= 2 && b.w <= 14 && /[a-z]/i.test(b.text)
      && !MONTH.test(b.text) && !RATING_TEXT.test(b.text) && /^[A-Z"'“]/.test(b.text)
      && /\s[a-z]/.test(b.text) // has a lowercase word -> a sentence-like title, not a reviewer's name
      && !/\b(ago|guest|traveller|traveler|couple|family|solo|business)\b/i.test(b.text)
      && (blocks[0].el.compareDocumentPosition(b.el) & Node.DOCUMENT_POSITION_PRECEDING));
    if (title && !body.startsWith(title.text) && words(body) < 400) body = `${endSentence(title.text)} ${body}`;
    return body;
  }

  const firstIn = (card, sels) => {
    for (const sel of sels || []) {
      const el = card.querySelector(sel);
      if (!el) continue;
      let inReply = false;
      for (let p = el; p && p !== card; p = p.parentElement) if (isReplyEl(p)) { inReply = true; break; }
      if (!inReply) return el;
    }
    return null;
  };

  // Site adapter knows exactly where the body / title / rating are; fall back to the generic reader.
  function extractReview(card) {
    const a = adapter();
    const bodyEl = firstIn(card, a?.body);
    if (bodyEl) {
      let text = (bodyEl.innerText || "").replace(/\s+/g, " ").trim();
      if (a.noComment?.test(text)) return { text: "", rating: null }; // star rating only, nothing to read
      const title = (firstIn(card, a.title)?.innerText || "").replace(/\s+/g, " ").trim();
      if (title && words(title) <= 14 && !text.toLowerCase().startsWith(title.toLowerCase())) {
        text = `${endSentence(title)} ${text}`;
      }
      const r = parseFloat(firstIn(card, a.rating)?.textContent);
      const rating = r >= 1 && r <= 5 ? r : findRating(card);
      if (words(text) >= 3) return { text, rating };
    }
    return { text: extractText(card), rating: findRating(card) };
  }

  // Click in-card "Read more" expanders (never links that navigate away).
  async function expandTruncated(cards) {
    let clicked = 0;
    for (const card of cards) {
      for (const el of card.querySelectorAll("span, button, a, div, p")) {
        if (el.children.length > 1 || isOurs(el)) continue;
        if (!/^\s*(read|show|view)\s*more\s*$/i.test(el.textContent || "")) continue;
        const href = el.closest("a")?.getAttribute("href");
        if (href && !href.startsWith("#") && !href.startsWith("javascript")) continue;
        el.click();
        clicked++;
        break;
      }
    }
    if (clicked) await new Promise((r) => setTimeout(r, 400));
    return clicked;
  }

  // The site's own headline rating and rating count, shown next to ours for comparison.
  function getSiteRating() {
    const a = adapter();
    const num = (sels, re) => {
      for (const sel of sels || []) {
        const m = (document.querySelector(sel)?.textContent || "").replace(/,/g, "").match(re);
        if (m) return parseFloat(m[1]);
      }
      return null;
    };
    const rating = num(a?.siteRating, /^\s*(\d(?:\.\d)?)\s*$/);
    const count = num(a?.siteCount, /(\d+)\s*ratings?/i);
    return { rating: rating >= 1 && rating <= 5 ? rating : null, count };
  }

  // The site's own category scores (Food 4.3, Cleanliness 4.5, ...), keyed by our topic names.
  const CATEGORY_TOPICS = [
    [/clean|hygiene/i, "Cleanliness"], [/food|dining|breakfast/i, "Food"], [/value|money/i, "Value for Money"],
    [/facilit|amenit/i, "Amenities"], [/staff|service|hospitality/i, "Staff & Service"], [/location/i, "Location"],
    [/room/i, "Room & Comfort"], [/safety|security/i, "Safety"],
  ];
  function getSiteCategories() {
    const out = {};
    for (const li of document.querySelectorAll(adapter()?.siteCategory || "#none")) {
      const [name, score] = [...li.children].map((c) => c.textContent.trim());
      const topic = CATEGORY_TOPICS.find(([re]) => re.test(name || ""))?.[1];
      if (topic && !(topic in out) && /^[1-5](\.\d)?$/.test(score || "")) out[topic] = parseFloat(score);
    }
    return out;
  }

  // Review pagination, clicked the way a person would (one page at a time).
  function currentPage() {
    const pg = document.querySelector(adapter()?.pagination || "#none");
    return parseInt(pg?.querySelector("a.active")?.textContent, 10) || null;
  }

  function goToPage(target) {
    const pg = document.querySelector(adapter()?.pagination || "#none");
    if (!pg) return false;
    const links = [...pg.querySelectorAll("a:not(.disabled)")]; // "⟩" stays on the last page, disabled
    const exact = links.find((l) => l.textContent.trim() === String(target));
    const cur = currentPage();
    const step = cur != null && target === cur + 1 ? links.find((l) => l.textContent.trim() === "⟩") : null;
    const el = exact || step;
    if (!el) return false;
    el.click();
    return true;
  }

  function getHotelName() {
    const a = adapter();
    for (const sel of a?.hotelName || ["h1"]) {
      const el = document.querySelector(sel);
      const t = el?.innerText?.trim();
      if (t && t.length < 150) return t;
    }
    return document.querySelector('meta[property="og:title"]')?.content || document.title;
  }

  // ---------- "Pick a review" teaching mode ----------
  function selectorFor(el) {
    const stable = [...el.classList].filter((c) => !/\d{3,}|^css-|^sc-|^jsx-|^_[a-z0-9]{5,}$/i.test(c));
    if (stable.length) return el.tagName.toLowerCase() + stable.slice(0, 3).map((c) => "." + CSS.escape(c)).join("");
    for (const attr of ["data-testid", "data-test", "itemprop"]) {
      const v = el.getAttribute(attr);
      if (v) return `${el.tagName.toLowerCase()}[${attr}="${CSS.escape(v)}"]`;
    }
    // Fall back to position under a classed parent
    const p = el.parentElement;
    const ps = p && p !== document.body ? selectorFor(p) : "body";
    return `${ps} > ${el.tagName.toLowerCase()}`;
  }

  function startPicker() {
    return new Promise((resolve) => {
      const box = document.createElement("div");
      box.setAttribute(UI_ATTR, "picker");
      Object.assign(box.style, {
        position: "fixed", pointerEvents: "none", zIndex: 2147483646, border: "2px solid #8a6d3b",
        background: "rgba(138,109,59,0.12)", borderRadius: "3px", transition: "all 60ms",
      });
      const tip = document.createElement("div");
      tip.setAttribute(UI_ATTR, "picker");
      tip.textContent = "Click on ONE review card (the whole card, not just its text). Esc to cancel.";
      Object.assign(tip.style, {
        position: "fixed", top: "12px", left: "50%", transform: "translateX(-50%)", zIndex: 2147483647,
        background: "#1b2027", color: "#fbfaf7", font: "13px/1.4 system-ui, sans-serif",
        padding: "8px 14px", borderRadius: "3px", boxShadow: "0 4px 18px rgba(0,0,0,.25)",
      });
      document.documentElement.append(box, tip);
      let current = null;

      // Climb from the hovered node to the review card: the nearest ancestor that repeats
      // as a sibling (same tag + classes) — that's the list item. Fallback: smallest
      // ancestor with enough words.
      const sig = (e) => e.tagName + "." + [...e.classList].sort().join(".");
      const cardOf = (t) => {
        let el = t;
        while (el && el !== document.body && words(el.innerText) < MIN_WORDS + 4) el = el.parentElement;
        if (!el || el === document.body) return null;
        let a = el;
        for (let i = 0; i < 8 && a && a.parentElement && a.parentElement !== document.body; i++, a = a.parentElement) {
          const s = sig(a);
          const twins = [...a.parentElement.children].filter((c) => c !== a && sig(c) === s && words(c.innerText) >= MIN_WORDS);
          if (twins.length) return a;
        }
        return el;
      };
      const move = (e) => {
        if (isOurs(e.target)) return;
        current = cardOf(e.target);
        if (!current) return;
        const r = current.getBoundingClientRect();
        Object.assign(box.style, { top: r.top + "px", left: r.left + "px", width: r.width + "px", height: r.height + "px" });
      };
      const cleanup = (result) => {
        document.removeEventListener("mousemove", move, true);
        document.removeEventListener("click", click, true);
        document.removeEventListener("keydown", key, true);
        box.remove(); tip.remove();
        resolve(result);
      };
      const click = async (e) => {
        e.preventDefault(); e.stopPropagation();
        if (!current) return;
        const sel = selectorFor(current);
        let count = 0;
        try { count = document.querySelectorAll(sel).length; } catch {}
        if (!count) return cleanup({ ok: false, error: "Could not build a selector for that element." });
        const { pickedSelectors = {} } = await chrome.storage.local.get("pickedSelectors");
        pickedSelectors[siteKey()] = sel;
        await chrome.storage.local.set({ pickedSelectors });
        cleanup({ ok: true, selector: sel, count });
      };
      const key = (e) => { if (e.key === "Escape") cleanup({ ok: false, error: "cancelled" }); };
      document.addEventListener("mousemove", move, true);
      document.addEventListener("click", click, true);
      document.addEventListener("keydown", key, true);
    });
  }

  async function clearPicked() {
    const { pickedSelectors = {} } = await chrome.storage.local.get("pickedSelectors");
    delete pickedSelectors[siteKey()];
    await chrome.storage.local.set({ pickedSelectors });
  }

  window.RFScraper = { findReviewCards, extractReview, expandTruncated, getHotelName, getSiteRating, getSiteCategories, currentPage, goToPage, startPicker, clearPicked, UI_ATTR, MIN_WORDS };
})();
