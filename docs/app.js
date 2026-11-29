import * as E from "./eval.js";
import { FAMILIES } from "./graph.js";
import { PLANNERS } from "./plan.js";

const $ = (sel) => document.querySelector(sel);
function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) { if (k === "text") el.textContent = v; else el.setAttribute(k, v); }
  for (const kid of kids.flat(9)) if (kid !== null && kid !== undefined) el.append(kid);
  return el;
}
function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); }
function into(sel, ...kids) { const el = $(sel); clear(el); el.append(...kids.flat(9).filter((k) => k !== null && k !== undefined)); return el; }

// ---------- playground ----------
const S = { f: "unet", p: "by-size", s: 1 };
const PICK = { f: FAMILIES, p: PLANNERS, s: E.SEEDS };
const IDS = { f: "#f-select", p: "#p-select", s: "#s-select" };
const LABEL = { f: (v) => `model: ${v}`, p: (v) => `planner: ${v}`, s: (v) => `graph ${v}` };
const num = (k, v) => (k === "s" ? +v : v);
function initPlay() {
  for (const k of Object.keys(PICK)) {
    const el = $(IDS[k]);
    for (const v of PICK[k]) el.append(h("option", { value: String(v), text: LABEL[k](v) }));
    el.addEventListener("change", () => { S[k] = num(k, el.value); draw(); setHash(); });
  }
}
function draw() {
  for (const k of Object.keys(IDS)) $(IDS[k]).value = String(S[k]);
  const x = E.summary(S.f, S.p, S.s);
  into("#trace", document.createTextNode(E.mapText(S.f, S.p, S.s)));
  into("#status", ...[["arena bytes", x.arena], ["lower bound", x.lb], ["overhead %", x.over]].map(([k, v]) => h("span", { class: "chip", text: `${k} ${v}` })));
}

// ---------- results ----------
function results() {
  const table = (title, head, rows, note) => [h("h2", { text: title }), h("div", { class: "table-scroll" }, h("table", {}, h("thead", {}, h("tr", {}, head.map((t) => h("th", { text: t })))), h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c) => h("td", { text: String(c) }))))))), note ? h("p", { class: "fine", text: note }) : null];
  const H = ["Model", "Planner", "Mean overhead %", "At the lower bound %", "Worst overhead %"];
  const out = [];
  out.push(...table("1. Planners against the lower bound", H, E.plannerTable(), `${E.CFG.seeds} random graphs of depth ${E.CFG.depth} per row. Overhead is arena size over the largest total of tensors live at one step, 16-byte alignment. No plan can go below that bound.`));
  out.push(...table("2. Against the exact optimum on small graphs", ["Model", "Planner", "Optimal %", "Mean gap to optimum %", "Lower bound equals optimum %"], E.optimumTable(), "60 graphs of depth 6 (7 tensors) per model, every placement order tried."));
  out.push(...table("3. Held out: a model shape not used to choose the planners", H, E.heldTable(), "branchy: three parallel branches joined by a concatenation."));
  out.push(...table("4. Alignment", ["Alignment (bytes)", "Model", "Mean arena (KB)", "Mean overhead %"], E.alignTable(), "by-size planner."));
  out.push(...table("5. Share of graphs that fit an arena budget (%)", ["Planner", ...E.CFG.budgetsKB.map((b) => `${b} KB`)], E.fitTable(), "All four dev models, 800 graphs per planner."));
  out.push(...table("6. By-size against graph depth", ["Depth", "Model", "Mean overhead %", "At the lower bound %", "Worst overhead %"], E.depthTable(), `${E.CFG.seeds} graphs per row.`));
  into("#results-grid", out);
}

// ---------- routing: #play/<model>/<planner>/<graph> ----------
function setHash() { if (!location.hash || location.hash.startsWith("#play")) history.replaceState(null, "", `#play/${S.f}/${S.p}/${S.s}`); }
function parse(hash) {
  const [tab, ...p] = hash.slice(1).split("/");
  if (tab !== "play") return;
  ["f", "p", "s"].forEach((k, i) => { let v = p[i]; if (v === undefined) return; try { v = decodeURIComponent(v); } catch { return; } if (PICK[k].map(String).includes(v)) S[k] = num(k, v); });
}
let built = false;
function route() {
  const name = ["play", "results", "method"].includes(location.hash.slice(1).split("/")[0]) ? location.hash.slice(1).split("/")[0] : "play";
  if (name === "play") { parse(location.hash); draw(); }
  if (name === "results" && !built) { built = true; results(); }
  for (const a of document.querySelectorAll("nav .tab")) a.classList.toggle("on", a.dataset.tab === name);
  for (const s of document.querySelectorAll(".panel")) s.classList.toggle("hidden", s.id !== `tab-${name}`);
}
initPlay();
route();
addEventListener("hashchange", route);
