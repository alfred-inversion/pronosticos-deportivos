"use strict";
const S = {
  meta: null, upcoming: [], recent: [], teams: {},
  view: "upcoming", sport: "", league: "", q: "", conf: "", day: null,
  calMonth: null, limit: 120,
  stake: Number(localStorage.getItem("stake")) || 10, recentMode: "cards",
};
// Probabilidad estimada de que acierte el pronóstico (la del resultado elegido)
const pickProb = (m) => (m.pick === "H" ? m.p_home : m.pick === "A" ? m.p_away : m.p_draw);
const eur = (v) => v.toLocaleString("es-ES", { style: "currency", currency: "EUR" });
const signed = (v) => `<span class="${v >= 0 ? "pos" : "neg"}">${v >= 0 ? "+" : "−"}${eur(Math.abs(v))}</span>`;
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (p) => (p == null ? "–" : Math.round(p * 100) + "%");
const dayKey = (iso) => { const d = new Date(iso); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`; };
const fmtDay = (key) => new Date(key + "T12:00:00").toLocaleDateString("es-ES", { weekday: "long", day: "numeric", month: "long" });
const fmtTime = (iso) => new Date(iso).toLocaleTimeString("es-ES", { hour: "2-digit", minute: "2-digit" });
const norm = (s) => String(s || "").normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();

async function load() {
  const get = (f) => fetch(`data/${f}?v=${Date.now()}`).then((r) => (r.ok ? r.json() : null));
  const [meta, upcoming, recent, teams] = await Promise.all(
    ["meta.json", "predictions.json", "recent.json", "teams.json"].map(get));
  if (!meta) { $("#content").innerHTML = `<div class="empty">Aún no hay datos. Ejecuta <code>python -m predictor</code>.</div>`; return; }
  Object.assign(S, { meta, upcoming: upcoming || [], recent: recent || [], teams: teams || {} });
  $("#updated").textContent = "Actualizado: " + new Date(meta.generated_at).toLocaleString("es-ES");
  $("#demo-banner").hidden = !meta.demo;
  bind();
  render();
}

function bind() {
  document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
    S.view = b.dataset.view; S.day = null; S.calMonth = null; S.limit = 120; render();
  }));
  $("#league-select").addEventListener("change", (e) => { S.league = e.target.value; S.limit = 120; render(); });
  $("#conf-select").addEventListener("change", (e) => { S.conf = e.target.value; S.limit = 120; render(); });
  $("#team-search").addEventListener("input", (e) => { S.q = e.target.value; S.limit = 120; render(); });
  $("#cal-prev").addEventListener("click", () => { S.calMonth = addMonth(S.calMonth, -1); renderCalendar(); });
  $("#cal-next").addEventListener("click", () => { S.calMonth = addMonth(S.calMonth, 1); renderCalendar(); });
  $("#cal-all").addEventListener("click", () => { S.day = null; render(); });
  $("#stake-input").value = S.stake;
  $("#stake-input").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    if (v > 0) { S.stake = v; localStorage.setItem("stake", v); render(); }
  });
}

// ---------- filtros ----------
function baseList() { return S.view === "recent" ? S.recent : S.upcoming; }
const evPct = (ev) => (ev > 0 ? "+" : "") + (ev * 100).toFixed(1) + "%";
const fmtOdd = (o) => (o == null ? "–" : Number(o).toFixed(2));
function filtered({ ignoreDay = false, ignoreSport = false } = {}) {
  const q = norm(S.q.trim());
  return baseList().filter((m) =>
    (ignoreSport || !S.sport || m.sport === S.sport) &&
    (!S.league || m.league === S.league) &&
    (!q || norm(m.home).includes(q) || norm(m.away).includes(q)) &&
    (!S.conf || (S.view !== "upcoming" && S.view !== "recent") || (S.conf === "valor" ? !!m.values : (m.confidence === "alta" || (S.conf === "media" && m.confidence === "media")))) &&
    (ignoreDay || !S.day || dayKey(m.date) === S.day));
}

function renderFilters() {
  const counts = {};
  filtered({ ignoreSport: true }).filter((m) => S.view !== "value" || m.values).forEach((m) => (counts[m.sport] = (counts[m.sport] || 0) + 1));
  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  const sports = Object.entries(S.meta.sports);
  const chip = (key, label, n) => `<button class="chip ${S.sport === key ? "active" : ""}" data-sport="${key}">${label}${S.view === "ranking" || S.view === "model" ? "" : `<span class="n">${n}</span>`}</button>`;
  $("#sport-chips").innerHTML = (S.view === "ranking" ? "" : chip("", "Todos", total)) +
    sports.map(([k, v]) => chip(k, v.label, counts[k] || 0)).join("");
  $("#sport-chips").hidden = S.view === "model";
  if (S.view === "ranking" && !S.sport) S.sport = sports[0][0];
  document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => {
    S.sport = c.dataset.sport; S.league = ""; S.limit = 120; render();
  }));

  const leagues = S.sport ? Object.entries(S.meta.sports[S.sport].leagues)
    : sports.flatMap(([, v]) => Object.entries(v.leagues));
  $("#league-select").innerHTML = `<option value="">Todas las ligas</option>` +
    leagues.map(([k, n]) => `<option value="${esc(k)}" ${S.league === k ? "selected" : ""}>${esc(n)}</option>`).join("");
  $("#league-select").hidden = S.view === "ranking" || S.view === "model";
  $("#conf-select").hidden = S.view !== "upcoming" && S.view !== "recent";
  $("#team-search").hidden = S.view === "model";
  $("#stake-wrap").hidden = !["upcoming", "recent", "value"].includes(S.view);

  const names = new Set();
  baseList().forEach((m) => { if (!S.sport || m.sport === S.sport) { names.add(m.home); names.add(m.away); } });
  $("#team-list").innerHTML = [...names].sort().slice(0, 2000).map((n) => `<option value="${esc(n)}">`).join("");
}

// ---------- calendario ----------
function addMonth(ym, d) { const [y, m] = ym.split("-").map(Number); const t = new Date(y, m - 1 + d, 1); return `${t.getFullYear()}-${String(t.getMonth() + 1).padStart(2, "0")}`; }
function renderCalendar() {
  const show = S.view === "upcoming" || S.view === "recent" || S.view === "value";
  $("#calendar-panel").hidden = !show;
  document.querySelector(".layout").style.gridTemplateColumns = show ? "" : "1fr";
  if (!show) return;
  const counts = {};
  filtered({ ignoreDay: true }).filter((m) => S.view !== "value" || m.values).forEach((m) => { const k = dayKey(m.date); counts[k] = (counts[k] || 0) + 1; });
  if (S.day && !counts[S.day]) S.day = null;   // el día elegido ya no tiene partidos
  if (!S.calMonth) {
    const first = Object.keys(counts).sort()[S.view === "recent" ? Object.keys(counts).length - 1 : 0];
    S.calMonth = (first || dayKey(new Date().toISOString())).slice(0, 7);
  }
  const [y, m] = S.calMonth.split("-").map(Number);
  $("#cal-title").textContent = new Date(y, m - 1, 1).toLocaleDateString("es-ES", { month: "long", year: "numeric" });
  const offset = (new Date(y, m - 1, 1).getDay() + 6) % 7;   // semana empieza en lunes
  const days = new Date(y, m, 0).getDate();
  const today = dayKey(new Date().toISOString());
  let html = ["L", "M", "X", "J", "V", "S", "D"].map((d) => `<div class="cal-dow">${d}</div>`).join("");
  html += "<div></div>".repeat(offset);
  for (let d = 1; d <= days; d++) {
    const k = `${S.calMonth}-${String(d).padStart(2, "0")}`;
    const n = counts[k] || 0;
    html += `<button class="cal-day ${n ? "has" : ""} ${k === today ? "today" : ""} ${k === S.day ? "sel" : ""}" data-day="${k}" ${n ? "" : "disabled"}>
      ${d}${n ? `<span class="cnt">${n}</span>` : ""}</button>`;
  }
  $("#cal-grid").innerHTML = html;
  document.querySelectorAll(".cal-day.has").forEach((b) => b.addEventListener("click", () => {
    S.day = S.day === b.dataset.day ? null : b.dataset.day; S.limit = 120; render();
  }));
}

// ---------- tarjetas ----------
function card(m) {
  const draw = m.p_draw != null;
  const sportLabel = S.meta.sports[m.sport].label;
  const pickName = m.pick === "H" ? m.home : m.pick === "A" ? m.away : "Empate";
  const finished = m.home_score != null;
  const middle = finished ? `<div class="score">${m.home_score} - ${m.away_score}</div>` : `<div class="vs">vs</div>`;
  const seg = (cls, p, label) => p > 0.04 ? `<div class="${cls}" style="width:${p * 100}%" title="${label} ${pct(p)}">${p > 0.1 ? pct(p) : ""}</div>` : `<div class="${cls}" style="width:${p * 100}%"></div>`;
  const extras = [];
  if (m.likely_score) extras.push(`Goles esperados <b>${m.xg_home} - ${m.xg_away}</b>`, `Marcador más probable <b>${m.likely_score}</b>`, `Más de 2,5 goles <b>${pct(m.over25)}</b>`, `Ambos marcan <b>${pct(m.btts)}</b>`);
  if (m.exp_total != null) extras.push(`Marcador esperado <b>${m.exp_home} - ${m.exp_away}</b>`, `Diferencia <b>${m.exp_margin > 0 ? "+" : ""}${m.exp_margin}</b>`, `Total <b>${m.exp_total}</b>`);
  if (m.ou && m.ou.p_over != null) extras.push(`Línea casa ${m.ou.line}: más <b>${pct(m.ou.p_over)}</b> / menos <b>${pct(1 - m.ou.p_over)}</b>`);
  extras.push(`Elo <b>${m.elo_home}</b> / <b>${m.elo_away}</b>`, `Forma (últ. 5) <b>${pct(m.form_home)}</b> / <b>${pct(m.form_away)}</b>`);
  const verdict = finished ? (m.hit ? `<span class="hit">✔ Acierto</span>` : `<span class="miss">✘ Fallo</span>`) : "";
  const best = m.values && m.values[0];
  const betRes = best && finished ? (best.won == null ? " · devuelta" : ` · ${best.won ? "ganada" : "perdida"} ${signed(best.won ? S.stake * (best.odds - 1) : -S.stake)}`) : "";
  const pickLine = m.pick_odds ? `<div class="money-line">${finished
      ? `Apostando ${eur(S.stake)} a <b>${esc(pickName)}</b> (cuota ${fmtOdd(m.pick_odds)}): ${m.hit ? "✔" : "✘"} ${signed(S.stake * m.pick_profit)}`
      : `Si apuestas ${eur(S.stake)} a <b>${esc(pickName)}</b> (cuota ${fmtOdd(m.pick_odds)}) y aciertas, ganarías <span class="pos">+${eur(S.stake * (m.pick_odds - 1))}</span>; si fallas, pierdes ${eur(S.stake)}.
         Acierto estimado ${pct(pickProb(m))} frente al ${pct(1 / m.pick_odds)} que implica la cuota → resultado medio esperado ${signed(S.stake * (pickProb(m) * m.pick_odds - 1))} por apuesta`}</div>`
    : finished ? `<div class="money-line muted">Sin cuota guardada para este partido (las cuotas se guardan desde el 18/12/2026).</div>` : "";
  const valueLine = best ? `<div class="value-line"><span class="badge valor">Valor ${evPct(best.ev)}</span>
    <b>${esc(best.label)}</b> a cuota <b>${fmtOdd(best.odds)}</b> · modelo ${pct(best.p_model)}, casa ${pct(best.p_market)}, estimada ${pct(best.p)}${betRes}</div>` : "";
  const oddsLine = m.odds ? `<div class="odds-line">Cuotas: <span>1 <b>${fmtOdd(m.odds.H)}</b></span>${m.odds.D ? `<span>X <b>${fmtOdd(m.odds.D)}</b></span>` : ""}<span>2 <b>${fmtOdd(m.odds.A)}</b></span>
    ${m.ou && m.ou.over ? `<span>Más ${m.ou.line} <b>${fmtOdd(m.ou.over)}</b></span><span>Menos ${m.ou.line} <b>${fmtOdd(m.ou.under)}</b></span>` : ""}
    <span class="muted">margen ${(m.margin * 100).toFixed(1)}%</span></div>` : "";
  return `<article class="card" data-id="${esc(m.id)}">
    <div class="card-top"><span>${fmtTime(m.date)} · ${esc(sportLabel)} · ${esc(m.league_name)}${m.status === "live" ? " · <b>EN JUEGO</b>" : ""}</span>
      <span>Pronóstico: <b>${esc(pickName)}</b> · <b>${pct(pickProb(m))}</b> de acierto estimado <span class="badge ${m.confidence}">${m.confidence}</span> ${verdict}</span></div>
    <div class="teams"><div class="team ${m.pick === "H" ? "pick" : ""}" data-team="${esc(m.home)}" title="Ver partidos de ${esc(m.home)}">${esc(m.home)}</div>${middle}<div class="team away ${m.pick === "A" ? "pick" : ""}" data-team="${esc(m.away)}" title="Ver partidos de ${esc(m.away)}">${esc(m.away)}</div></div>
    <div class="bar">${seg("h", m.p_home, m.home)}${draw ? seg("d", m.p_draw, "Empate") : ""}${seg("a", m.p_away, m.away)}</div>
    <div class="meta">${extras.map((e) => `<span>${e}</span>`).join("")}
      ${finished ? "" : `<button class="value-btn" data-act="value">Calculadora de valor</button>`}</div>
    ${oddsLine}${pickLine}${valueLine}
    <div class="value-box"></div>
  </article>`;
}

// Calculadora de valor: compara la probabilidad del modelo con la implícita de la cuota
function valueBox(m, box) {
  const outs = [["H", m.home, m.p_home]];
  if (m.p_draw != null) outs.push(["D", "Empate", m.p_draw]);
  outs.push(["A", m.away, m.p_away]);
  box.innerHTML = `<div class="odds-row">${outs.map(([k, n]) =>
    `<label>Cuota ${esc(n)}<input type="number" step="0.01" min="1.01" data-k="${k}" placeholder="p. ej. 2.10" value="${m.odds && m.odds[k] ? m.odds[k] : ""}"></label>`).join("")}
    <label>Banca (€)<input type="number" step="1" min="0" data-bank value="100"></label></div>
    <div class="value-out muted" style="margin-top:8px">Introduce las cuotas decimales de tu casa de apuestas.</div>
    ${m.odds ? `<p class="muted">Rellenado con las cuotas de DraftKings. Cámbialas por las de tu casa: suelen ser distintas.</p>` : ""}`;
  const calc = () => {
    const bank = parseFloat(box.querySelector("[data-bank]").value) || 0;
    const rows = []; let over = 0, filled = 0;
    outs.forEach(([k, n, p]) => {
      const o = parseFloat(box.querySelector(`[data-k="${k}"]`).value);
      if (!(o > 1)) return;
      filled++; over += 1 / o;
      const ev = p * o - 1;
      const kelly = Math.max(0, ev / (o - 1)) / 4;   // Kelly fraccional (1/4): más prudente
      rows.push(`<tr><td>${esc(n)}</td><td>${pct(p)}</td><td>${pct(1 / o)}</td>
        <td class="${ev > 0 ? "pos" : "neg"}">${ev > 0 ? "+" : ""}${(ev * 100).toFixed(1)}%</td>
        <td>${kelly > 0 ? (kelly * 100).toFixed(1) + "% · " + (kelly * bank).toFixed(2) + " €" : "No apostar"}</td></tr>`);
    });
    const out = box.querySelector(".value-out");
    if (!rows.length) { out.innerHTML = "Introduce las cuotas decimales de tu casa de apuestas."; return; }
    out.innerHTML = `<table class="value-table"><tr><th>Resultado</th><th>Modelo</th><th>Cuota implica</th><th>Valor esperado</th><th>Stake sugerido (¼ Kelly)</th></tr>${rows.join("")}</table>
      ${filled === outs.length ? `<p>Margen de la casa: <b>${((over - 1) * 100).toFixed(1)}%</b>. </p>` : ""}
      <p>Valor esperado positivo = el modelo cree que la cuota paga más de lo que debería. Ni siquiera así está garantizado ganar: es una ventaja estimada a largo plazo.</p>`;
  };
  box.addEventListener("input", calc);
  calc();
}

// ---------- vistas ----------
function renderMatches() {
  const list = filtered();
  const el = $("#content");
  let head = "";
  if (S.view === "recent") {
    const done = list.filter((m) => m.hit != null);
    const hits = done.filter((m) => m.hit).length;
    const tr = S.meta.track_record || {};
    const priced = done.filter((m) => m.pick_profit != null);
    const pickTotal = priced.reduce((a, m) => a + S.stake * m.pick_profit, 0);
    const vb = done.map((m) => m.values && m.values[0]).filter((v) => v && v.won != null);
    const valTotal = vb.reduce((a, v) => a + (v.won ? S.stake * (v.odds - 1) : -S.stake), 0);
    head = `<div class="mode-switch"><button class="chip ${S.recentMode === "cards" ? "active" : ""}" data-mode="cards">Tarjetas</button>
      <button class="chip ${S.recentMode === "table" ? "active" : ""}" data-mode="table">Tabla de apuestas</button></div>
      <div class="summary">
      <div class="stat"><div class="k">Apostando ${eur(S.stake)} siempre al pronóstico</div><div class="v">${priced.length ? signed(pickTotal) : "–"}</div>
        <div class="k">${priced.length ? `${priced.length} apuestas · ${eur(S.stake * priced.length)} apostados · ROI ${evPct(pickTotal / (S.stake * priced.length))}` : "Aún no hay partidos con cuota guardada"}</div></div>
      <div class="stat"><div class="k">Apostando ${eur(S.stake)} solo a las de valor</div><div class="v">${vb.length ? signed(valTotal) : "–"}</div>
        <div class="k">${vb.length ? `${vb.length} apuestas · ${vb.filter((v) => v.won).length} ganadas · ROI ${evPct(valTotal / (S.stake * vb.length))}` : "Aún no hay apuestas de valor liquidadas"}</div></div>
      <div class="stat"><div class="k">Aciertos en esta selección</div><div class="v">${done.length ? pct(hits / done.length) : "–"}</div><div class="k">${hits} de ${done.length} partidos</div>
        ${done.length ? `<div class="k">Estimado: ${pct(done.reduce((a, m) => a + pickProb(m), 0) / done.length)} (${done.reduce((a, m) => a + pickProb(m), 0).toFixed(1)} aciertos esperados)</div>` : ""}</div>
      ${Object.entries(tr).map(([s, r]) => `<div class="stat"><div class="k">${S.meta.demo ? "Últimos 14 días" : "Historial real"} · ${esc(S.meta.sports[s]?.label || s)}</div><div class="v">${pct(r.accuracy)}</div><div class="k">${r.hits} de ${r.n} pronósticos${r.market_acc != null ? ` · favorito de la casa ${pct(r.market_acc)}` : ""}</div>
        ${r.picks_bets ? `<div class="k">Siempre al pronóstico: ${signed(S.stake * r.picks_profit_units)} en ${r.picks_bets} (ROI ${evPct(r.picks_roi)})</div>` : ""}
        ${r.bets ? `<div class="k">Solo valor: ${signed(S.stake * r.profit_units)} en ${r.bets} (ROI ${evPct(r.roi)})</div>` : ""}</div>`).join("")}
    </div><p class="muted">Pronósticos hechos con un modelo entrenado solo con partidos anteriores (sin trampas). El "historial real" son predicciones guardadas antes de cada partido.</p>`;
  }
  if (!list.length) { el.innerHTML = head + `<div class="empty">No hay partidos con estos filtros.${S.sport === "beisbol" ? " (La MLB no se juega en invierno.)" : ""}</div>`; bindModes(el); return; }
  if (S.view === "recent" && S.recentMode === "table") { el.innerHTML = head + betTable(list); bindModes(el); bindTeamClicks(el); return; }
  const shown = list.slice(0, S.limit);
  let html = head, cur = null;
  for (const m of shown) {
    const k = dayKey(m.date);
    if (k !== cur) { html += `<h3 class="day-title">${fmtDay(k)}</h3>`; cur = k; }
    html += card(m);
  }
  if (list.length > shown.length) html += `<button class="more" id="more">Ver más (${list.length - shown.length} restantes)</button>`;
  el.innerHTML = html;
  const byId = Object.fromEntries(list.map((m) => [m.id, m]));
  bindTeamClicks(el); bindModes(el);
  el.querySelectorAll("[data-act=value]").forEach((b) => b.addEventListener("click", () => {
    const art = b.closest(".card"), box = art.querySelector(".value-box");
    if (!box.innerHTML) valueBox(byId[art.dataset.id], box);
    box.classList.toggle("open");
  }));
  $("#more")?.addEventListener("click", () => { S.limit += 120; renderMatches(); });
}

function bindModes(root) {
  root.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => { S.recentMode = b.dataset.mode; renderMatches(); }));
}

// Tabla: cada pronóstico con cuota, lo que habría ganado o perdido y el acumulado
function betTable(list) {
  const rows = list.filter((m) => m.pick_profit != null).sort((a, b) => a.date.localeCompare(b.date));
  if (!rows.length) return `<div class="empty">Todavía no hay partidos terminados con cuota guardada. Las cuotas se guardan desde el 18/12/2026: en unos días verás aquí cada apuesta.</div>`;
  let acc = 0;
  const body = rows.map((m) => {
    const pickName = m.pick === "H" ? m.home : m.pick === "A" ? m.away : "Empate";
    const res = S.stake * m.pick_profit; acc += res;
    return `<tr><td>${new Date(m.date).toLocaleDateString("es-ES", { day: "numeric", month: "short" })}</td>
      <td><span class="muted">${esc(m.league_name)}</span><br><span class="link-team" data-team="${esc(m.home)}">${esc(m.home)}</span> ${m.home_score}-${m.away_score} <span class="link-team" data-team="${esc(m.away)}">${esc(m.away)}</span></td>
      <td>${esc(pickName)}</td><td class="num">${pct(pickProb(m))}</td><td class="num">${fmtOdd(m.pick_odds)}</td><td>${m.hit ? `<span class="hit">✔</span>` : `<span class="miss">✘</span>`}</td>
      <td class="num">${signed(res)}</td><td class="num">${signed(acc)}</td></tr>`;
  }).reverse().join("");
  return `<table class="data"><tr><th>Fecha</th><th>Partido</th><th>Pronóstico</th><th class="num">Acierto estimado</th><th class="num">Cuota</th><th></th><th class="num">Ganado / perdido</th><th class="num">Acumulado</th></tr>${body}</table>
    <p class="muted">Cálculo: si aciertas ganas apuesta × (cuota − 1); si fallas pierdes la apuesta. Cuotas de DraftKings guardadas antes del partido.</p>`;
}

function bindTeamClicks(root) {
  root.querySelectorAll("[data-team]").forEach((t) => t.addEventListener("click", () => {
    S.q = t.dataset.team; $("#team-search").value = S.q; S.day = null; S.limit = 120; render();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }));
}

function renderValue() {
  const rows = filtered().flatMap((m) => (m.values || []).map((v) => ({ m, v })))
    .sort((a, b) => b.v.ev - a.v.ev);
  const rules = S.meta.value_rules || { min_ev: 0.03, min_prob: 0.2, max_odds: 5, market_weight: 0.5 };
  const tr = Object.entries(S.meta.track_record || {}).filter(([, r]) => r.bets);
  const head = `<div class="prose"><p class="muted">Apuestas en las que la probabilidad estimada supera a la que implica la cuota.
    La <b>estimada</b> mezcla al ${Math.round((1 - rules.market_weight) * 100)}% el modelo con la probabilidad de la casa sin su margen: el mercado acierta mucho y así se evitan falsas gangas.
    Se exige valor ≥ ${Math.round(rules.min_ev * 100)}%, modelo ≥ ${Math.round(rules.min_prob * 100)}% y cuota ≤ ${rules.max_odds}.
    Las cuotas son de DraftKings vía ESPN: compáralas con las de tu casa antes de apostar. Stake: ¼ de Kelly sobre tu banca.</p></div>
    ${tr.length ? `<div class="summary">${tr.map(([s, r]) => `<div class="stat"><div class="k">${S.meta.demo ? "Últimos 14 días" : "Rentabilidad real"} · ${esc(S.meta.sports[s].label)}</div>
      <div class="v ${r.profit_units >= 0 ? "pos" : "neg"}">${evPct(r.roi)}</div><div class="k">${r.bets} apuestas · ${r.bets_won} ganadas · ${r.profit_units >= 0 ? "+" : ""}${r.profit_units} u</div></div>`).join("")}</div>` : ""}`;
  if (!rows.length) { $("#content").innerHTML = head + `<div class="empty">Ahora mismo no hay apuestas de valor con estos filtros. Las cuotas solo están disponibles en los días previos a cada partido.</div>`; return; }
  $("#content").innerHTML = head + `<table class="data"><tr><th>Fecha</th><th>Partido</th><th>Apuesta</th><th class="num">Modelo</th><th class="num">Casa</th><th class="num">Estimada</th><th class="num">Cuota</th><th class="num">Valor</th><th class="num">Stake</th></tr>
    ${rows.slice(0, 300).map(({ m, v }) => `<tr><td>${new Date(m.date).toLocaleDateString("es-ES", { day: "numeric", month: "short" })} ${fmtTime(m.date)}</td>
      <td><span class="muted">${esc(m.league_name)}</span><br><span class="link-team" data-team="${esc(m.home)}">${esc(m.home)}</span> – <span class="link-team" data-team="${esc(m.away)}">${esc(m.away)}</span></td>
      <td><b>${esc(v.label)}</b></td><td class="num">${pct(v.p_model)}</td><td class="num">${pct(v.p_market)}</td><td class="num"><b>${pct(v.p)}</b></td><td class="num">${fmtOdd(v.odds)}</td>
      <td class="num pos">${evPct(v.ev)}</td><td class="num">${(v.kelly * 100).toFixed(1)}%</td></tr>`).join("")}</table>`;
  bindTeamClicks($("#content"));
}

function renderRanking() {
  const q = norm(S.q.trim());
  const rows = (S.teams[S.sport] || []).map((t, i) => ({ ...t, pos: i + 1 })).filter((t) => !q || norm(t.name).includes(q));
  $("#content").innerHTML = rows.length ? `<table class="data"><tr><th class="num">#</th><th>${S.sport === "tenis" ? "Jugador" : "Equipo"}</th><th class="num">Elo</th><th class="num">Partidos</th></tr>
    ${rows.slice(0, 300).map((t) => `<tr><td class="num">${t.pos}</td><td>${esc(t.name)}</td><td class="num">${t.elo}</td><td class="num">${t.played}</td></tr>`).join("")}</table>`
    : `<div class="empty">Sin datos para este deporte.</div>`;
}

function renderModel() {
  const mt = S.meta.metrics || {};
  const rows = Object.entries(mt).filter(([, m]) => m.n_test).map(([s, m]) => `<tr>
    <td>${esc(S.meta.sports[s].label)}</td><td>${esc(m.method_live)}</td><td class="num">${m.n_matches}</td><td class="num">${m.n_test}</td>
    <td class="num"><b>${pct(m.model.accuracy)}</b></td><td class="num">${pct(m.elo_only.accuracy)}</td><td class="num">${pct(m.always_home_accuracy)}</td>
    <td class="num">${m.model.log_loss}</td><td class="num">${m.elo_only.log_loss}</td></tr>`).join("");
  $("#content").innerHTML = `<div class="prose">
    <h2>Rendimiento en partidos de prueba</h2>
    <p class="muted">Evaluación en 3 cortes temporales: para cada bloque reciente se entrena solo con los partidos anteriores y se predice sin conocer el resultado. "Log loss" mide la calidad de las probabilidades: cuanto más bajo, mejor.</p>
  </div>
  ${rows ? `<table class="data"><tr><th>Deporte</th><th>Método</th><th class="num">Partidos</th><th class="num">De prueba</th><th class="num">Acierto modelo</th><th class="num">Acierto solo Elo</th><th class="num">Siempre local</th><th class="num">Log loss modelo</th><th class="num">Log loss Elo</th></tr>${rows}</table>` : `<div class="empty">Aún no hay suficientes partidos para evaluar.</div>`}
  <div class="prose">
    <h2>Cómo funciona</h2>
    <p><b>1. Datos.</b> Cada día un workflow de GitHub Actions descarga calendario, resultados y cuotas (11 competiciones de fútbol, NBA, ATP y WTA, MLB). El histórico abarca unas 3 temporadas.</p>
    <p><b>2. Variables.</b> Para cada partido se calcula, solo con información anterior: rating Elo (con ventaja de local, margen de victoria, ajuste por ascenso/descenso y vuelta a la media entre temporadas), forma en los últimos 5 partidos y en casa/fuera, tendencia del Elo, enfrentamientos directos, días de descanso y medias de anotación. En tenis, además, Elo por superficie (tierra, hierba, pista dura) y si el partido es a 5 sets.</p>
    <p><b>3. Modelos.</b> Los parámetros del Elo se ajustan automáticamente con unas 3 temporadas de datos. Para el resultado se comparan Elo solo, regresión logística, gradient boosting y (en fútbol) un modelo de Poisson de goles; se usa la regresión logística mezclada al 50% con el Elo salvo que otra opción sea claramente mejor en validación. En fútbol, dos regresiones de Poisson estiman los goles de cada equipo (marcador más probable, más/menos, ambos marcan). En NBA y MLB se estima la diferencia y el total de puntos/carreras.</p>
    <p><b>4. Valor.</b> Acertar el favorito no basta para ganar dinero: las casas ya lo descuentan en la cuota. Lo útil es buscar cuotas cuya probabilidad implícita sea <i>menor</i> que la del modelo (valor esperado positivo), con stakes pequeños (¼ de Kelly).</p>
    <p><b>5. Cuotas y rentabilidad.</b> Cada día se guardan las cuotas de DraftKings (vía ESPN) y el pronóstico justo antes de cada partido. Con eso se mide la rentabilidad real de las apuestas de valor (1 unidad por apuesta) y si el modelo acierta más o menos que el favorito de la casa. Necesita semanas de datos para ser fiable.</p>
    <h2>Avisos importantes</h2>
    <p>Ningún modelo garantiza beneficios. Las casas de apuestas tienen margen y modelos muy sofisticados; a largo plazo la mayoría de apostantes pierde. Úsalo como herramienta de análisis, apuesta cantidades que puedas perder y nunca intentes recuperar pérdidas.</p>
  </div>`;
}

function render() {
  renderFilters();
  renderCalendar();
  if (S.view === "ranking") renderRanking();
  else if (S.view === "value") renderValue();
  else if (S.view === "model") renderModel();
  else renderMatches();
}

load();
