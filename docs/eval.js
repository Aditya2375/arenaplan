import { FAMILIES, model, lowerBound } from "./graph.js";
import { PLANNERS, plan, optimal } from "./plan.js";

export const CFG = { seeds: 200, depth: 12, smallDepth: 6, align: 16, dev: ["chain", "residual", "unet", "inverted"], held: "branchy", budgetsKB: [128, 256, 512] };
const r1 = (x) => Math.round(x * 10) / 10;
const memo = new Map();
// stats for one planner on one family: overhead over the lower bound, share that hit it, worst case, mean arena
export function stats(kind, family, { seeds = CFG.seeds, depth = CFG.depth, align = CFG.align } = {}) {
  const k = JSON.stringify([kind, family, seeds, depth, align]);
  if (memo.has(k)) return memo.get(k);
  let over = 0, exact = 0, worst = 0, arena = 0; const arenas = [];
  for (let s = 1; s <= seeds; s++) {
    const g = model(family, s, depth), lb = lowerBound(g, align), a = plan(kind, g, align).arena, o = a / lb - 1;
    over += o; exact += a === lb ? 1 : 0; worst = Math.max(worst, o); arena += a; arenas.push(a);
  }
  const res = { overPct: (100 * over) / seeds, exactPct: (100 * exact) / seeds, worstPct: 100 * worst, arenaKB: arena / seeds / 1024, arenas };
  memo.set(k, res); return res;
}
const row = (kind, family, o) => { const x = stats(kind, family, o); return [family, kind, r1(x.overPct), r1(x.exactPct), r1(x.worstPct)]; };
// 1. planners x dev families
export function plannerTable() { return CFG.dev.flatMap((f) => PLANNERS.map((p) => row(p, f))); }
// 2. against the exact optimum on small graphs
export function optimumTable() {
  const out = [];
  for (const f of CFG.dev) {
    let lbTight = 0, n = 0; const acc = { "first-fit": [0, 0], "by-size": [0, 0], "by-area": [0, 0], "best-of-3": [0, 0] };
    for (let s = 1; s <= 60; s++) {
      const g = model(f, s, CFG.smallDepth), opt = optimal(g, CFG.align), lb = lowerBound(g, CFG.align); n++; if (opt === lb) lbTight++;
      for (const k of Object.keys(acc)) { const a = plan(k, g, CFG.align).arena; if (a === opt) acc[k][0]++; acc[k][1] += a / opt - 1; }
    }
    for (const k of Object.keys(acc)) out.push([f, k, r1((100 * acc[k][0]) / n), r1((100 * acc[k][1]) / n), r1((100 * lbTight) / n)]);
  }
  return out;
}
// 3. held out family
export function heldTable() { return PLANNERS.map((p) => row(p, CFG.held)); }
// 4. alignment
export function alignTable() { return [1, 16, 64].flatMap((al) => CFG.dev.map((f) => { const x = stats("by-size", f, { align: al }); return [al, f, r1(x.arenaKB), r1(x.overPct)]; })); }
export const fitShare = (arenas, kb) => (100 * arenas.filter((a) => a <= kb * 1024).length) / arenas.length;
// 5. fit in a budget: share of models (dev families, 200 seeds each) whose arena fits
export function fitTable() {
  return PLANNERS.map((p) => { const all = CFG.dev.flatMap((f) => stats(p, f).arenas); return [p, ...CFG.budgetsKB.map((b) => r1(fitShare(all, b)))]; });
}
// 6. depth
export function depthTable() { return [6, 12, 24, 48].flatMap((d) => ["chain", "unet"].map((f) => { const x = stats("by-size", f, { depth: d }); return [d, f, r1(x.overPct), r1(x.exactPct), r1(x.worstPct)]; })); }

const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
const COLS = 64;
export function mapText(family, kind, seed) {
  if (!FAMILIES.includes(family) || !PLANNERS.includes(kind)) throw new Error("bad view");
  const g = model(family, seed, CFG.depth), p = plan(kind, g, CFG.align), lb = lowerBound(g, CFG.align), L = (id) => LETTERS[id] ?? "#";
  const rows = [];
  for (let s = 0; s < g.ops; s++) {
    const cells = new Array(COLS).fill("."), live = [];
    for (const t of g.tensors) if (t.first <= s && s <= t.last) {
      live.push(t.id);
      const a = Math.floor((p.offsets[t.id] / p.arena) * COLS), b = Math.max(a + 1, Math.ceil(((p.offsets[t.id] + Math.ceil(t.size / CFG.align) * CFG.align) / p.arena) * COLS));
      for (let c = a; c < Math.min(COLS, b); c++) cells[c] = L(t.id);
    }
    rows.push(`step ${String(s).padStart(2)}  ${cells.join("")}  ${live.map(L).join("")}`);
  }
  const list = g.tensors.map((t) => `${L(t.id)} ${String(t.size).padStart(6)} B  steps ${t.first}-${t.last}  at ${p.offsets[t.id]}`);
  return [`${kind} on ${family} #${seed}: ${g.tensors.length} tensors, ${g.ops} steps. arena ${p.arena} B, lower bound ${lb} B, overhead ${r1((100 * (p.arena / lb - 1)))}%.`, `Each row is one operator step across the arena (left is offset 0). Letters are tensors live at that step. Columns are approximate: each cell is 1/64 of the arena, so a small tensor can be hidden under a neighbour in the same cell.`, "", ...rows, "", ...list].join("\n");
}
export const SEEDS = [1, 2, 3, 4, 5];
export function summary(family, kind, seed) { const g = model(family, seed, CFG.depth), p = plan(kind, g, CFG.align), lb = lowerBound(g, CFG.align); return { arena: p.arena, lb, over: r1(100 * (p.arena / lb - 1)), tensors: g.tensors.length }; }
