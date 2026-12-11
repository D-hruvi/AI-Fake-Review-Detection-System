const $ = (id) => document.getElementById(id);

async function activeTab() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab;
}

// Inject on demand for sites other than MakeMyTrip (activeTab grants access after the click).
async function ensureInjected(tab) {
  try {
    await chrome.tabs.sendMessage(tab.id, { type: "rf:status" });
  } catch {
    await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["content/scraper.js", "content/content.js"] });
  }
}

async function refresh() {
  const tab = await activeTab();
  const restricted = !tab?.url || /^(chrome|edge|about|chrome-extension):/.test(tab.url);
  if (restricted) {
    $("pageInfo").textContent = "Open a hotel page (e.g. on MakeMyTrip) to scan its reviews.";
    $("scan").disabled = $("pick").disabled = true;
    return;
  }
  try {
    const s = await chrome.tabs.sendMessage(tab.id, { type: "rf:status" });
    if (!s?.activated) $("pageInfo").textContent = "Not scanned yet on this page.";
    else if (s.status === "error") $("pageInfo").textContent = s.error;
    else if (s.stats) $("pageInfo").innerHTML =
      `<b>Trust ${s.trust}/100</b> · ${s.stats.genuine} genuine, ${s.stats.uncertain} mixed, <span style="color:#a3402c">${s.stats.fake} likely fake</span>`;
    else $("pageInfo").textContent = `${s.count} reviews found · ${s.status}`;
  } catch {
    $("pageInfo").textContent = "Not scanned yet on this page.";
  }
}

chrome.runtime.sendMessage({ type: "health" }, (r) => {
  const el = $("api");
  if (r?.ok) {
    el.className = "api ok";
    $("apiText").textContent = `Detector online · model v${r.health.model_version}${r.health.llm_summary ? " · AI summary on" : ""}`;
  } else {
    el.className = "api bad";
    $("apiText").textContent = (r?.error || "Detector API unreachable") + " — check Settings.";
  }
});

$("scan").onclick = async () => {
  const tab = await activeTab();
  await ensureInjected(tab);
  chrome.tabs.sendMessage(tab.id, { type: "rf:scan" });
  window.close();
};
$("pick").onclick = async () => {
  const tab = await activeTab();
  await ensureInjected(tab);
  chrome.tabs.sendMessage(tab.id, { type: "rf:pick" });
  window.close();
};
$("opts").onclick = (e) => { e.preventDefault(); chrome.runtime.openOptionsPage(); };

refresh();
