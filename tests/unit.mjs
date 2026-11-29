import { model, FAMILIES, alignUp, lowerBound, overlapsInTime } from "../docs/graph.js";
import { plan, placeInOrder, valid, optimal, PLANNERS } from "../docs/plan.js";
import * as E from "../docs/eval.js";
let failed = 0;
const ok = (c, n) => { if (!c) { failed++; console.error("FAIL " + n); } };
const throws = (f, n) => { try { f(); ok(false, n); } catch { ok(true, n); } };
const hand = (list) => ({ tensors: list.map(([size, first, last], id) => ({ id, size, first, last })), ops: Math.max(...list.map((x) => x[2])) + 1 });

ok(alignUp(1, 16) === 16 && alignUp(16, 16) === 16 && alignUp(17, 16) === 32 && alignUp(5, 1) === 5, "alignUp");
ok(overlapsInTime({ first: 0, last: 2 }, { first: 2, last: 3 }) && !overlapsInTime({ first: 0, last: 1 }, { first: 2, last: 3 }), "lifetimes are inclusive");
{ const g = hand([[32, 0, 1], [16, 1, 2], [32, 2, 3]]);
  ok(lowerBound(g) === 48, "lower bound is the largest live total");
  ok(lowerBound(hand([[1, 0, 0], [1, 0, 0]]), 16) === 32 && lowerBound(hand([[1, 0, 0], [1, 0, 0]]), 1) === 2, "lower bound honours alignment");
  const p = placeInOrder(g, [0, 1, 2]); ok(p.offsets.join() === "0,32,0" && p.arena === 48, "placeInOrder reuses freed bytes");
  ok(placeInOrder(g, [2, 1, 0]).offsets.join() === "0,32,0" || valid(g, placeInOrder(g, [2, 1, 0])), "reverse order is still valid");
  ok(plan("naive", g).arena === 80 && plan("naive", g).offsets.join() === "0,32,48", "naive gives every tensor its own bytes");
  ok(valid(g, p), "a good plan is valid");
  ok(!valid(g, { offsets: [0, 16, 0], arena: 48 }), "overlapping live tensors are invalid");
  ok(!valid(g, { offsets: [0, 33, 0], arena: 96 }), "misaligned offset is invalid");
  ok(!valid(g, { offsets: [0, 32, 0], arena: 40 }), "tensor outside the arena is invalid");
  ok(!valid(g, { offsets: [0, 32], arena: 48 }), "missing offset is invalid");
  ok(valid(g, { offsets: [0, 32, 0], arena: 48 }) && valid(hand([[16, 0, 0], [16, 1, 1]]), { offsets: [0, 0], arena: 16 }), "tensors with disjoint lifetimes may share bytes");
  ok(optimal(g) === 48, "optimal on a tiny graph");
  ok(!valid(g, { offsets: [0, 32, 0, 0], arena: 48 }), "extra offsets are invalid");
  ok(!valid(hand([[32, 0, 0], [32, 0, 0]]), { offsets: [0, 16], arena: 48 }), "a tensor starting inside another live tensor is invalid, lower one first");
  ok(!valid(hand([[32, 0, 0], [32, 0, 0]]), { offsets: [16, 0], arena: 48 }), "and the other way round"); }
{ const g = model("chain", 19, 6); ok(optimal(g) === 145248 && plan("first-fit", g).arena === 181568 && plan("by-size", g).arena === 181568 && lowerBound(g) === 145248, "a graph where first-fit and by-size are 25% above the optimum"); }
{ const g = model("chain", 42, 6); ok(optimal(g) === 104032 && plan("by-size", g).arena === 104048 && plan("first-fit", g).arena === 130048 && plan("best-of-3", g).arena === 104048, "best-of-3 takes the best of three"); }
throws(() => plan("nope", hand([[16, 0, 0]])), "unknown planner rejected");
throws(() => model("nope", 1), "unknown family rejected");
throws(() => optimal(model("chain", 1, 12)), "exhaustive search refuses large graphs");

for (const f of FAMILIES) {
  const a = model(f, 3), b = model(f, 3), c = model(f, 4);
  ok(JSON.stringify(a) === JSON.stringify(b) && JSON.stringify(a) !== JSON.stringify(c), `${f}: deterministic, seeds differ`);
  ok(a.tensors.every((t, i) => t.id === i && t.first <= t.last && t.last < a.ops && t.size >= 512 && t.size <= 160000), `${f}: tensors well formed`);
  ok(a.tensors.some((t) => t.last > t.first), `${f}: some tensor outlives its producer step`);
  for (let s = 1; s <= 30; s++) {
    const g = model(f, s), lb = lowerBound(g); let prev = Infinity;
    for (const k of PLANNERS) { const p = plan(k, g); if (!valid(g, p)) ok(false, `${f} ${k} ${s} valid`); if (p.arena < lb) ok(false, `${f} ${k} ${s} below the lower bound`); if (k === "best-of-3") ok(p.arena <= Math.min(...["first-fit", "by-size", "by-area"].map((x) => plan(x, g).arena)), `${f} best-of-3 minimum ${s}`); }
  }
}
ok(model("residual", 1).tensors.some((t) => t.last - t.first >= 3), "residual skip connections extend lifetimes");
ok(model("unet", 1).tensors.slice(0, 4).some((t) => t.last - t.first >= 4), "unet encoder outputs live until the decoder");
ok(model("chain", 1).tensors.every((t) => t.last - t.first <= 1), "chain tensors live two steps");
ok(model("branchy", 1, 12).tensors.length > 12, "branchy has parallel branches");
ok(model("chain", 1, 24).tensors.length === 25 && model("chain", 1, 6).tensors.length === 7, "chain depth gives depth+1 tensors");

// evaluation
{ const x = E.stats("by-size", "chain", { seeds: 10 }), y = E.stats("by-size", "chain", { seeds: 11 }), z = E.stats("by-size", "chain", { seeds: 10, align: 1 }), w = E.stats("by-size", "chain", { seeds: 10, depth: 6 }), v = E.stats("naive", "chain", { seeds: 10 }), u = E.stats("by-size", "unet", { seeds: 10 });
  ok(x !== y && x !== z && x !== w && x !== v && x !== u, "cache key includes planner, family, seeds, depth and alignment");
  ok(E.stats("by-size", "chain", { seeds: 10 }) === x, "cache returns the same object"); }
ok(E.stats("naive", "chain", { seeds: 20 }).overPct > E.stats("by-size", "chain", { seeds: 20 }).overPct, "reuse beats no reuse");
ok(E.stats("by-size", "chain", { seeds: 20 }).exactPct <= 100 && E.stats("by-size", "chain", { seeds: 20 }).worstPct >= E.stats("by-size", "chain", { seeds: 20 }).overPct, "worst case is at least the mean");
ok(E.plannerTable().length === 4 * PLANNERS.length && E.heldTable().length === PLANNERS.length, "table shapes");
ok(E.fitShare([1024, 2048, 2049], 2) === (100 * 2) / 3 && E.fitShare([1024 * 128], 128) === 100 && E.fitShare([1024 * 128 + 1], 128) === 0, "an arena exactly at the budget fits, one byte over does not");
ok(E.fitTable().every((r) => r.slice(1).every((x, i, a) => x >= (a[i - 1] ?? 0))), "a larger budget never fits fewer graphs");
ok(E.optimumTable().every((r) => r[2] <= 100 && r[3] >= 0 && r[4] <= 100), "optimum table in range");
{ const t = E.mapText("unet", "by-size", 1).split("\n"), g = model("unet", 1, 12); ok(t[0].includes("arena 85456 B, lower bound 73280 B, overhead 16.6%"), "map header values"); ok(t.slice(0, 2).every((l) => l.length <= 110), "header lines are no wider than the map");
  ok(t.filter((l) => l.startsWith("step")).length === g.ops, "one map row per step");
  const row = t.find((l) => l.startsWith("step  0")); ok(row.includes("A") && row.endsWith("  A"), "step 0 shows the input tensor");
  ok(t[4] === "step  1  AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABBBBBBBBBBBBBBBBBBB.........  AB" && t[5] === "step  2  CCCCCCCCCC..........................BBBBBBBBBBBBBBBBBBB.........  BC", "map rows are exact (column rounding)");
  const bt = E.mapText("branchy", "by-size", 1).split("\n").filter((l) => /^[A-Za-z#] +\d+ B/.test(l)); ok(bt.length === 31 && bt[25].startsWith("Z ") && bt[26].startsWith("a ") && bt[30].startsWith("e "), "tensor letters run A-Z then a-z");
  ok(t.filter((l) => /^[A-Za-z#] +\d+ B/.test(l)).length === g.tensors.length, "tensor list is complete"); }
throws(() => E.mapText("nope", "by-size", 1), "map rejects unknown model");
throws(() => E.mapText("chain", "nope", 1), "map rejects unknown planner");
{ const s = E.summary("chain", "by-size", 2); ok(s.arena >= s.lb && s.over >= 0 && s.tensors === 13, "summary values"); }
console.log(failed ? `unit: ${failed} FAILURES` : "unit: all pass");
process.exit(failed ? 1 : 0);
