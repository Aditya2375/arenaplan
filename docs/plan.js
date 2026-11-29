// Arena planners. A plan is { offsets: [..per tensor id], arena }. Offsets are multiples of the alignment.
import { alignUp, overlapsInTime } from "./graph.js";

export const PLANNERS = ["naive", "first-fit", "by-size", "by-area", "best-of-3"];

// place tensors in the given order, each at the lowest aligned offset that clears every already-placed tensor it overlaps in time
export function placeInOrder(g, order, align = 16) {
  const offsets = new Array(g.tensors.length).fill(-1), placed = [];
  let arena = 0;
  for (const id of order) {
    const t = g.tensors[id], size = alignUp(t.size, align);
    const busy = placed.filter((p) => overlapsInTime(g.tensors[p], t)).map((p) => [offsets[p], offsets[p] + alignUp(g.tensors[p].size, align)]).sort((a, b) => a[0] - b[0]);
    let at = 0;
    for (const [lo, hi] of busy) { if (at + size <= lo) break; at = Math.max(at, hi); }
    offsets[id] = at; placed.push(id); arena = Math.max(arena, at + size);
  }
  return { offsets, arena };
}
const byDesc = (key) => (g) => g.tensors.map((t) => t.id).sort((a, b) => key(g.tensors[b]) - key(g.tensors[a]) || a - b);
export function plan(kind, g, align = 16) {
  if (kind === "naive") { let at = 0; const offsets = g.tensors.map((t) => { const o = at; at += alignUp(t.size, align); return o; }); return { offsets, arena: at }; }
  if (kind === "first-fit") return placeInOrder(g, g.tensors.map((t) => t.id).sort((a, b) => g.tensors[a].first - g.tensors[b].first || a - b), align);
  if (kind === "by-size") return placeInOrder(g, byDesc((t) => t.size)(g), align);
  if (kind === "by-area") return placeInOrder(g, byDesc((t) => t.size * (t.last - t.first + 1))(g), align);
  if (kind === "best-of-3") return ["first-fit", "by-size", "by-area"].map((k) => plan(k, g, align)).reduce((a, b) => (b.arena < a.arena ? b : a));
  throw new Error("unknown planner " + kind);
}
// a plan is valid if every offset is aligned, nothing is outside the arena, and no two tensors that are live together share bytes
export function valid(g, p, align = 16) {
  const T = g.tensors;
  if (p.offsets.length !== T.length) return false;
  for (const t of T) { const o = p.offsets[t.id]; if (!(o >= 0) || o % align !== 0 || o + alignUp(t.size, align) > p.arena) return false; }
  for (let i = 0; i < T.length; i++) for (let j = i + 1; j < T.length; j++) if (overlapsInTime(T[i], T[j])) {
    const a = p.offsets[i], b = p.offsets[j];
    if (a < b + alignUp(T[j].size, align) && b < a + alignUp(T[i].size, align)) return false;
  }
  return true;
}
// exact optimum by trying every placement order (lowest-fit over all orders reaches an optimal packing). Small graphs only.
export function optimal(g, align = 16, limit = 8) {
  const n = g.tensors.length;
  if (n > limit) throw new Error("graph too large for the exhaustive search");
  let best = Infinity; const order = [], used = new Array(n).fill(false);
  const rec = () => { if (order.length === n) { best = Math.min(best, placeInOrder(g, order, align).arena); return; } for (let i = 0; i < n; i++) if (!used[i]) { used[i] = true; order.push(i); rec(); order.pop(); used[i] = false; } };
  rec(); return best;
}
