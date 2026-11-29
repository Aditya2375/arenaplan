// Synthetic model graphs, reduced to what a memory planner sees: activation tensors with a size in bytes and a
// lifetime [first, last] in operator steps (inclusive). An operator's inputs and output are live at the same step.
import { rng } from "./rng.js";

export const FAMILIES = ["chain", "residual", "unet", "inverted", "branchy"];
const MIN = 512, MAX = 160000;
const clamp = (x) => Math.max(MIN, Math.min(MAX, Math.round(x)));
const pick = (r, a) => a[Math.floor(r() * a.length)];

// build helpers: a graph is ops (count) plus tensors; use(t, step) sets the last use (steps only ever grow)
function G() {
  const g = { tensors: [], ops: 0 };
  g.add = (size, step) => { g.tensors.push({ id: g.tensors.length, size: clamp(size), first: step, last: step }); g.ops = Math.max(g.ops, step + 1); return g.tensors.length - 1; };
  g.use = (id, step) => { g.tensors[id].last = step; g.ops = Math.max(g.ops, step + 1); };
  return g;
}

export function model(family, seed, depth = 12) {
  if (!FAMILIES.includes(family)) throw new Error("unknown family " + family);
  const r = rng(seed * 104729 + 7), g = G(), s0 = 24000 + Math.floor(r() * 30000);
  if (family === "chain") {
    let t = g.add(s0, 0), size = s0;
    for (let i = 1; i <= depth; i++) { size *= pick(r, [0.5, 1, 1, 2]); g.use(t, i); t = g.add(size, i); }
  } else if (family === "residual") {
    let t = g.add(s0, 0), step = 0, size = s0;
    while (step < depth) {
      const inp = t; size *= pick(r, [1, 1, 1, 0.5]);
      let a = g.add(size, step + 1); g.use(inp, step + 1);
      const b = g.add(size, step + 2); g.use(a, step + 2);
      const sum = g.add(size, step + 3); g.use(b, step + 3);
      if (size === g.tensors[inp].size) g.use(inp, step + 3);   // skip connection feeds the add
      t = sum; step += 3;
    }
  } else if (family === "unet") {
    const k = Math.max(2, Math.floor(depth / 2)), enc = []; let size = s0, t = g.add(size, 0), step = 0;
    for (let i = 0; i < k; i++) { step++; g.use(t, step); size *= pick(r, [0.5, 1]); t = g.add(size, step); enc.push(t); }
    for (let i = k - 1; i >= 0; i--) { step++; g.use(t, step); g.use(enc[i], step); size *= pick(r, [1, 2]); t = g.add(size, step); }
  } else if (family === "inverted") {
    let t = g.add(s0 / 2, 0), step = 0, size = s0 / 2;
    while (step < depth) {
      const inp = t, e = g.add(size * pick(r, [3, 6]), step + 1); g.use(inp, step + 1);
      const d = g.add(g.tensors[e].size, step + 2); g.use(e, step + 2);
      size = r() < 0.25 ? size * 1.5 : size;
      const p = g.add(size, step + 3); g.use(d, step + 3);
      if (g.tensors[inp].size === g.tensors[p].size) g.use(inp, step + 3);
      t = p; step += 3;
    }
  } else { // branchy: three parallel branches of different depth, concatenated (held out, not used to choose the planners)
    let t = g.add(s0, 0), step = 0, size = s0;
    while (step < depth) {
      const inp = t, ends = []; let last = step;
      for (let b = 0; b < 3; b++) {
        const len = 1 + Math.floor(r() * 2); let x = inp, sz = size * pick(r, [0.25, 0.5]);
        for (let j = 1; j <= len; j++) { g.use(x, step + j); x = g.add(sz, step + j); }
        ends.push(x); last = Math.max(last, step + len);
      }
      step = last + 1; for (const e of ends) g.use(e, step);
      size = g.tensors[ends[0]].size + g.tensors[ends[1]].size + g.tensors[ends[2]].size; t = g.add(size, step);
    }
  }
  return g;
}

export const alignUp = (x, a) => Math.ceil(x / a) * a;
// the lower bound no planner can beat: the largest total of tensors live at one step (sizes rounded to the alignment)
export function lowerBound(g, align = 16) {
  let best = 0;
  for (let s = 0; s < g.ops; s++) { let sum = 0; for (const t of g.tensors) if (t.first <= s && s <= t.last) sum += alignUp(t.size, align); best = Math.max(best, sum); }
  return best;
}
export const overlapsInTime = (a, b) => a.first <= b.last && b.first <= a.last;
