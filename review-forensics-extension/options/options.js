const DEFAULTS = { apiBase: "http://localhost:5001", autoScan: true, hideFakes: false, autoExpand: true };
const $ = (id) => document.getElementById(id);
const BUILTIN = [/^http:\/\/(localhost|127\.0\.0\.1):5001$/, /^https:\/\/[^/]+\.onrender\.com$/];

async function load() {
  const s = { ...DEFAULTS, ...(await chrome.storage.sync.get(Object.keys(DEFAULTS))) };
  $("apiBase").value = s.apiBase;
  for (const k of ["autoScan", "hideFakes", "autoExpand"]) $(k).checked = s[k];
  const { pickedSelectors = {} } = await chrome.storage.local.get("pickedSelectors");
  const rows = Object.entries(pickedSelectors);
  $("picked").innerHTML = rows.length
    ? rows.map(([h, sel]) => `<tr><td>${h}</td><td>${sel.replace(/</g, "&lt;")}</td><td><a href="#" data-h="${h}">remove</a></td></tr>`).join("")
    : "<tr><td>None — automatic detection is used.</td></tr>";
  $("picked").querySelectorAll("a").forEach((a) => (a.onclick = async (e) => {
    e.preventDefault();
    delete pickedSelectors[a.dataset.h];
    await chrome.storage.local.set({ pickedSelectors });
    load();
  }));
}

$("save").onclick = async () => {
  const msg = $("msg");
  let apiBase = $("apiBase").value.trim().replace(/\/+$/, "");
  let origin;
  try { origin = new URL(apiBase).origin; } catch { msg.textContent = "Invalid URL"; msg.style.color = "#a3402c"; return; }
  // Custom hosts need an explicit host permission (requested from this user gesture).
  if (!BUILTIN.some((rx) => rx.test(origin))) {
    const granted = await chrome.permissions.request({ origins: [origin + "/*"] });
    if (!granted) { msg.textContent = "Permission for that host was declined."; msg.style.color = "#a3402c"; return; }
  }
  await chrome.storage.sync.set({ apiBase, autoScan: $("autoScan").checked, hideFakes: $("hideFakes").checked, autoExpand: $("autoExpand").checked });
  chrome.runtime.sendMessage({ type: "health" }, (r) => {
    msg.style.color = r?.ok ? "#2f5d43" : "#a3402c";
    msg.textContent = r?.ok ? "Saved · API reachable" : `Saved · ${r?.error || "API unreachable"}`;
  });
};

load();
