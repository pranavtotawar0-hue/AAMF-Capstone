const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

async function api(path, opt = {}) {
  const r = await fetch(path, opt);
  if (!r.ok) throw new Error(`${r.status} ${path}`);
  return r.json();
}

function badge(text) {
  const t = String(text || "—");
  return `<span class="badge ${t}">${t}</span>`;
}

function fmt(n, d = 2) {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return Number(n).toFixed(d);
}

function spark(svg, seriesA, seriesB) {
  const w = 640, h = 180, p = 8;
  const draw = (arr, cls) => {
    if (!arr || arr.length < 2) return "";
    const mn = Math.min(...arr), mx = Math.max(...arr);
    const span = mx - mn || 1;
    const pts = arr.map((v, i) => {
      const x = p + (i * (w - 2 * p)) / (arr.length - 1);
      const y = h - p - ((v - mn) / span) * (h - 2 * p);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
    return `<polyline fill="none" stroke="${cls}" stroke-width="1.4" points="${pts}" />`;
  };
  svg.innerHTML = draw(seriesA, "#161616") + draw(seriesB, "#9aa3a7");
}

function markStrip(decision) {
  $$("#strip b").forEach((b) => { b.className = ""; });
  const map = { ADVERSARIAL: "ADVERSARIAL", DRIFT: "DRIFT", LOW_CONF: "LOW_CONF", NORMAL: "NORMAL" };
  const key = map[decision];
  const el = key && $(`#strip b[data-key="${key}"]`);
  if (el) el.className = decision === "ADVERSARIAL" ? "on-adv" : decision === "NORMAL" ? "on-ok" : "on-drift";
}

$$("#nav button").forEach((b) => {
  b.onclick = () => {
    $$("#nav button").forEach((x) => x.classList.toggle("on", x === b));
    $$(".view").forEach((v) => v.classList.toggle("on", v.id === "view-" + b.dataset.view));
    if (b.dataset.view === "overview") loadOverview();
    if (b.dataset.view === "infer") loadSamples();
    if (b.dataset.view === "drift") loadDrift();
    if (b.dataset.view === "alerts") loadAlerts();
    if (b.dataset.view === "settings") loadSettings();
  };
});

async function loadOverview() {
  const s = await api("/metrics/summary?window=200");
  const live = (await api("/models")).live || {};
  $("#modelBadge").textContent = `ResNet-20 · ${(100 * (live.val_accuracy || 0)).toFixed(1)}%`;
  let probe = { correct: "—", n: "—", accuracy: 0, items: [] };
  try { probe = await api("/probe"); } catch (_) {}
  $("#kpis").innerHTML = [
    ["Requests", s.n],
    ["Mean conf.", fmt(s.mean_confidence)],
    ["Latest PSI", fmt(s.latest_psi, 3)],
    ["Adv. rate", (100 * s.adv_rate).toFixed(1) + "%"],
    ["Probe acc.", `${probe.correct}/${probe.n}`],
  ].map(([l, v]) => `<div class="kpi"><span>${l}</span><b>${v}</b></div>`).join("");
  $("#probeCard").innerHTML = `
    <h2>Labeled probe set</h2>
    <p>Official CIFAR-10 tiles shipped with the demo:
      <b>${probe.correct} / ${probe.n}</b> correct
      (${(100 * (probe.accuracy || 0)).toFixed(0)}%).
      Full test-set accuracy of the live ResNet-20 is
      <b>${(100 * (live.val_accuracy || 0)).toFixed(1)}%</b>.</p>
    <div class="probe-list">${(probe.items || []).map((it) =>
      `<span class="${it.ok ? "" : "bad"}">${it.file.replace(".png", "")} → ${it.pred}</span>`
    ).join("")}</div>`;
  spark($("#spark"), s.series_confidence, s.series_psi);
  const order = ["NORMAL", "LOW_CONF", "DRIFT", "ADVERSARIAL"];
  const mix = s.mix || {};
  const max = Math.max(1, ...order.map((k) => mix[k] || 0));
  $("#mix").innerHTML = order.map((k) => {
    const n = mix[k] || 0;
    return `<div class="bar"><span>${k}</span><i style="width:${(100 * n) / max}%"></i><span>${n}</span></div>`;
  }).join("");
  const preds = (await api("/predictions?limit=12")).items || [];
  $("#predTable").innerHTML = `
    <tr><th>id</th><th>image</th><th>class</th><th>conf</th><th>decision</th><th>psi</th></tr>
    ${preds.map((p) => `<tr>
      <td>${p.pred_id}</td><td>${p.image_name || ""}</td>
      <td>${p.class_name || "—"}</td><td>${fmt(p.confidence, 3)}</td>
      <td>${badge(p.decision)}</td><td>${fmt(p.psi, 3)}</td>
    </tr>`).join("")}`;
}

let selectedSample = "automobile_1.png";

async function loadSamples() {
  const { files } = await api("/samples");
  $("#sampleGrid").innerHTML = files.map((f) => `
    <button type="button" data-name="${f}" class="${f === selectedSample ? "on" : ""}">
      <img src="/samples/${f}" alt="${f}" />
      <small>${f.replace(".png", "")}</small>
    </button>`).join("");
  $$("#sampleGrid button").forEach((b) => {
    b.onclick = () => {
      selectedSample = b.dataset.name;
      $$("#sampleGrid button").forEach((x) => x.classList.toggle("on", x === b));
    };
  });
}

function card(title, r) {
  const shown = r.quarantined ? "withheld" : (r.class_name || "—");
  return `<article>
    <div class="col-head"><h2>${title}</h2>${badge(r.decision)}</div>
    <img class="pix" src="${r.image}" alt="${title}" />
    <div class="result-class">${shown}</div>
    <p class="note">${r.quarantined ? "hidden class: " + (r.hidden_class || "—") + " · " : ""}${r.reason || ""}</p>
    <div class="scores">
      <div>conf <b>${fmt(r.confidence)}</b></div>
      <div>PSI <b>${fmt(r.psi, 3)}</b></div>
      <div>adv <b>${fmt(r.adv_score, 3)}</b></div>
      <div>ms <b>${fmt(r.latency_ms, 0)}</b></div>
    </div>
  </article>`;
}

async function runCompare(name) {
  $("#inferHint").textContent = "Scoring…";
  $("#compareBtn").disabled = true;
  $("#demoBtn").disabled = true;
  try {
    const res = await api(`/compare/sample/${encodeURIComponent(name)}`, { method: "POST" });
    $("#compareRow").innerHTML =
      card("Clean", res.clean) + card("FGSM / PGD", res.fgsm) + card("Colour drift", res.drift);
    markStrip(res.fgsm.quarantined ? "ADVERSARIAL" : res.drift.decision || res.clean.decision);
    $("#inferHint").textContent = "Same pixels. Left is trusted, middle is attacked, right is shifted.";
    $$("#nav button").forEach((x) => x.classList.toggle("on", x.dataset.view === "infer"));
    $$(".view").forEach((v) => v.classList.toggle("on", v.id === "view-infer"));
  } catch (err) {
    $("#compareRow").innerHTML = `<article><p class="empty">${err.message}</p></article>`;
  } finally {
    $("#compareBtn").disabled = false;
    $("#demoBtn").disabled = false;
  }
}

$("#compareBtn").onclick = () => runCompare(selectedSample);
$("#demoBtn").onclick = async () => {
  selectedSample = "automobile_1.png";
  await loadSamples();
  await runCompare(selectedSample);
};

async function loadDrift() {
  const s = await api("/metrics/summary?window=200");
  const cfg = await api("/config");
  $("#driftKpis").innerHTML = [
    ["Latest PSI", fmt(s.latest_psi, 3)],
    ["Mean PSI", fmt(s.mean_psi, 3)],
    ["Warn", fmt(cfg.psi_warn, 2)],
    ["Critical", fmt(cfg.psi_crit, 2)],
    ["Window", cfg.window_size],
  ].map(([l, v]) => `<div class="kpi"><span>${l}</span><b>${v}</b></div>`).join("");
  spark($("#psiChart"), s.series_psi, null);
}

let alertsCache = [];
async function loadAlerts() {
  alertsCache = (await api("/alerts")).items || [];
  $("#alertTable").innerHTML = `
    <tr><th>id</th><th>type</th><th>status</th><th>score</th></tr>
    ${alertsCache.map((a) => `<tr data-id="${a.alert_id}">
      <td>${a.alert_id}</td><td>${badge(a.decision)}</td>
      <td>${badge(a.status)}</td><td>${fmt(a.adv_score || a.psi, 3)}</td>
    </tr>`).join("")}`;
  $$("#alertTable tr[data-id]").forEach((tr) => {
    tr.onclick = () => showIncident(tr.dataset.id);
  });
}

function showIncident(id) {
  const a = alertsCache.find((x) => x.alert_id === id);
  if (!a) return;
  markStrip(a.decision);
  $("#incident").innerHTML = `
    <h2>Incident ${a.alert_id}</h2>
    <p>${badge(a.decision)} ${badge(a.status)} ${badge(a.severity)}</p>
    <p>${a.reason || ""}</p>
    <p class="note">PSI ${fmt(a.psi, 3)} · adv ${fmt(a.adv_score, 3)}
      ${a.class_name ? "" : " · class withheld"}</p>
    <div class="incident-actions">
      <input id="note" placeholder="operator note" />
      <button class="ghost" data-act="ack">Acknowledge</button>
      <button class="ghost" data-act="resolve">Resolve</button>
      <button class="ghost" data-act="escalate">Escalate</button>
    </div>`;
  $$("#incident [data-act]").forEach((b) => {
    b.onclick = async () => {
      await api(`/alerts/${id}/${b.dataset.act}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ note: $("#note").value }),
      });
      await loadAlerts();
      showIncident(id);
    };
  });
}

async function loadSettings() {
  const cfg = await api("/config");
  const live = (await api("/models")).live || {};
  const fields = [
    ["psi_warn", "PSI warn", 0.01, 0.4, 0.01],
    ["psi_crit", "PSI critical", 0.05, 0.8, 0.01],
    ["adv_th", "Adversarial threshold", 0.2, 0.95, 0.01],
    ["min_conf", "Min confidence", 0.1, 0.9, 0.01],
    ["window_size", "Window size", 8, 128, 1],
    ["unacked_escalate_min", "Escalate after (min)", 5, 60, 1],
  ];
  $("#cfgForm").innerHTML = fields.map(([k, lab, min, max, step]) => `
    <label>${lab} <output id="out-${k}">${cfg[k]}</output>
      <input type="range" name="${k}" min="${min}" max="${max}" step="${step}" value="${cfg[k]}" />
    </label>`).join("");
  $$("#cfgForm input").forEach((inp) => {
    inp.oninput = () => { $(`#out-${inp.name}`).textContent = inp.value; };
  });
  $("#modelCard").innerHTML = `
    <h2>Live model</h2>
    <p><b>ResNet-20</b> on official CIFAR-10 ·
    accuracy <b>${(100 * (live.val_accuracy || 0)).toFixed(1)}%</b> ·
    ${live.status || "LIVE"} · ${live.semver || "v0.9"}</p>
    <p class="note">${live.checkpoint_path || "models/cifar10_cnn.pt"}</p>`;
}

$("#saveCfg").onclick = async () => {
  const body = {};
  $$("#cfgForm input").forEach((inp) => { body[inp.name] = Number(inp.value); });
  await api("/config", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  $("#saveCfg").textContent = "Saved";
  setTimeout(() => { $("#saveCfg").textContent = "Save policy"; }, 1200);
};

loadOverview().catch((e) => { $("#kpis").innerHTML = `<p class="empty">${e.message}</p>`; });
