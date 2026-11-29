# Arenaplan

A neural network on a microcontroller runs out of one fixed block of RAM, the tensor arena. Each layer's output has to sit somewhere in it, and a tensor nobody needs any more can have its bytes reused. Where each tensor goes is a packing problem. Arenaplan measures four planners (no reuse, first-fit, and two greedy orders) plus a best-of-three on synthetic model graphs, against a lower bound and against the exact optimum on small graphs. **No device, no hardware, no network, zero runtime dependencies, runs in the browser.**

**Live:** https://aditya2375.github.io/arenaplan/

![status](https://github.com/Aditya2375/arenaplan/actions/workflows/ci.yml/badge.svg)

## What this is

[esp-tflite-micro](https://github.com/espressif/esp-tflite-micro) (Apache-2.0) is Espressif's port of TensorFlow Lite Micro to ESP chips, where models run out of a tensor arena. Arenaplan does not run, include or measure esp-tflite-micro or TensorFlow Lite Micro, uses none of their code, is not affiliated with them, and was not run on any device. It studies one step: planning where activation tensors go. The graphs are **synthetic**, so nothing here says anything about a real model or chip.

- **Graphs.** `docs/graph.js`: activation tensors with a size (512 B to 160 KB) and a lifetime in operator steps. Models: chain, residual, unet, inverted and, held out, branchy.
- **Planners.** `docs/plan.js`: **naive** (no reuse), **first-fit** (creation order, lowest offset that clears every tensor live at the same time), **by-size** (the well-known greedy-by-size placement idea: largest tensors first) and **by-area** (the same placement, largest bytes times lifetime first), **best-of-3** (smallest of the three).
- **Bound and optimum.** The lower bound is the largest total of tensors live at one step. On seven-tensor graphs every placement order is tried to get the exact optimum.
- **Checks.** Every plan is validated: aligned offsets, inside the arena, no two tensors that are live together share bytes.

What is not here: weights, scratch or persistent buffers, operator reordering, real models, real devices.

## Run it

Needs Node 20 or newer.

```bash
git clone https://github.com/Aditya2375/arenaplan && cd arenaplan
make test            # unit, parity locks, static checks
make serve           # http://localhost:8000
npm ci --ignore-scripts && npx playwright install chromium && make browser-test   # optional browser E2E
```

```js
import * as E from "./docs/eval.js";
console.log(E.mapText("unet", "by-size", 1));   // the arena step by step
console.log(E.plannerTable());                  // planners against the bound
```

## Results

Computed by `docs/eval.js`, locked in `tests/parity.mjs`, and recomputed live on the Results tab (a browser test compares every table to the Node numbers).

### Read this first: what is by construction

Reuse beats no reuse by a wide margin, no plan can go below the lower bound, and best-of-3 can never be worse than its three planners. The findings worth reading are how far each greedy planner sits above the bound, and where the order of placement matters.

### 1. Planners against the lower bound (200 graphs of depth 12 per row)

| Model | Planner | Mean overhead % | At the lower bound % | Worst overhead % |
|---|---|---|---|---|
| chain | naive | 278.9 | 0 | 525 |
| chain | first-fit | 18.5 | 23.5 | 62.6 |
| chain | by-size | 3.5 | 80.5 | 48.5 |
| chain | by-area | 3.2 | 81 | 33.3 |
| chain | best-of-3 | 1.4 | 87.5 | 29.1 |
| residual | naive | 269 | 0 | 366.8 |
| residual | first-fit | 0 | 100 | 0 |
| residual | by-size | 0 | 100 | 0 |
| residual | by-area | 1.7 | 95 | 33.3 |
| residual | best-of-3 | 0 | 100 | 0 |
| unet | naive | 110.2 | 0 | 166.6 |
| unet | first-fit | 20.6 | 13 | 82.2 |
| unet | by-size | 4.6 | 57.5 | 33.3 |
| unet | by-area | 8.1 | 39.5 | 50.8 |
| unet | best-of-3 | 2.8 | 72 | 20 |
| inverted | naive | 220.9 | 0 | 391.1 |
| inverted | first-fit | 5.6 | 39 | 25.6 |
| inverted | by-size | 6.9 | 20.5 | 25.6 |
| inverted | by-area | 6.9 | 20.5 | 25.6 |
| inverted | best-of-3 | 4.8 | 45 | 25.6 |

Without reuse the arena is 110% to 279% above the bound. Reusing with by-size, by-area or best-of-3 stays within 8.1% on average. On residual graphs first-fit and by-size reach the bound every time. On chains first-fit is 18.5% above and by-size 3.5%, but on inverted graphs first-fit is better than by-size on both the mean (5.6% against 6.9%) and the share at the bound (39% against 20.5%). No single order wins everywhere; best-of-3 is never worse than the other three, by construction, and is strictly lower on chain, unet and inverted (tied at 0 on residual).

### 2. Against the exact optimum on small graphs

| Model | Planner | Optimal % | Mean gap to optimum % | Lower bound equals optimum % |
|---|---|---|---|---|
| chain | first-fit | 38.3 | 16 | 100 |
| chain | by-size | 91.7 | 1.5 | 100 |
| chain | by-area | 88.3 | 3.6 | 100 |
| chain | best-of-3 | 96.7 | 0.6 | 100 |
| residual | first-fit | 100 | 0 | 100 |
| residual | by-size | 100 | 0 | 100 |
| residual | by-area | 96.7 | 1.1 | 100 |
| residual | best-of-3 | 100 | 0 | 100 |
| unet | first-fit | 28.3 | 20.6 | 100 |
| unet | by-size | 70 | 5.7 | 100 |
| unet | by-area | 60 | 9.2 | 100 |
| unet | best-of-3 | 86.7 | 2.2 | 100 |
| inverted | first-fit | 41.7 | 5.6 | 100 |
| inverted | by-size | 60 | 3.9 | 100 |
| inverted | by-area | 60 | 3.9 | 100 |
| inverted | best-of-3 | 78.3 | 2.2 | 100 |

60 graphs of depth 6 (seven tensors) per model, every placement order tried. The lower bound equals the optimum on every one of them, so on graphs this small the gap to the optimum is the gap to the bound. Whether that holds on larger graphs is not tested.

### 3. Held out: a model shape not used to choose the planners

| Model | Planner | Mean overhead % | At the lower bound % | Worst overhead % |
|---|---|---|---|---|
| branchy | naive | 374.5 | 0 | 529.3 |
| branchy | first-fit | 30.7 | 4.5 | 75 |
| branchy | by-size | 25.9 | 4.5 | 50 |
| branchy | by-area | 26 | 2 | 50 |
| branchy | best-of-3 | 20 | 9 | 50 |

On branchy graphs every greedy planner is 20% to 31% above the bound: best-of-3 20.0%, by-size 25.9%, first-fit 30.7%. The bound may not be reachable here; it was not checked against the optimum for this shape.

### 4. Alignment

| Alignment (bytes) | Model | Mean arena (KB) | Mean overhead % |
|---|---|---|---|
| 1 | chain | 182.7 | 3.5 |
| 1 | residual | 100.7 | 0 |
| 1 | unet | 147.2 | 3.6 |
| 1 | inverted | 299.8 | 6.9 |
| 16 | chain | 182.7 | 3.5 |
| 16 | residual | 100.8 | 0 |
| 16 | unet | 148.2 | 4.6 |
| 16 | inverted | 299.9 | 6.9 |
| 64 | chain | 182.7 | 3.5 |
| 64 | residual | 100.8 | 0 |
| 64 | unet | 148.9 | 4.8 |
| 64 | inverted | 299.9 | 6.9 |

by-size planner. Alignment costs about one point of overhead on unet (3.6% at 1 byte, 4.6% at 16) and at most 1.3 points anywhere.

### 5. Share of graphs that fit an arena budget (%)

| Planner | 128 KB | 256 KB | 512 KB |
|---|---|---|---|
| naive | 2.5 | 23.1 | 54.8 |
| first-fit | 39 | 66.8 | 100 |
| by-size | 42.8 | 71 | 100 |
| by-area | 41.9 | 70 | 100 |
| best-of-3 | 43 | 71.8 | 100 |

All four dev models, 800 graphs per planner. At 128 KB no reuse fits 2.5% of graphs and by-size 42.8%. The budgets are arbitrary; they are not a claim about any chip.

### 6. By-size against graph depth

| Depth | Model | Mean overhead % | At the lower bound % | Worst overhead % |
|---|---|---|---|---|
| 6 | chain | 3.1 | 83 | 33.9 |
| 6 | unet | 5.8 | 69 | 33.3 |
| 12 | chain | 3.5 | 80.5 | 48.5 |
| 12 | unet | 4.6 | 57.5 | 33.3 |
| 24 | chain | 3.3 | 80.5 | 44.3 |
| 24 | unet | 2.6 | 57 | 36.8 |
| 48 | chain | 5.9 | 72 | 44.3 |
| 48 | unet | 1.6 | 59 | 40 |


## How it was checked

- Hand-built graphs with known offsets and arenas, validity checks with negative controls (overlap in either order, misalignment, outside the arena, missing or extra offsets), a locked graph where first-fit and by-size are 25% above the optimum, determinism, graph shape per model, and cache keys that include every parameter.
- Every plan from every planner on 30 graphs per model is validated and never below the bound.
- Mutation checks run by hand: 35 deliberate breakages (alignment, lifetime overlap, bound, placement scan, ordering keys, best-of-3, the validator, the exhaustive search, statistics, cache key, map columns and letters) all make the tests fail. One mutant was equivalent (a max that never mattered) and the code was simplified instead. Four other first-round survivors got direct tests, and one mutant made the exhaustive search run forever, so the harness has a timeout.
- CI runs the tests on Node 20, 22 and 24, the browser test, gitleaks on full history and two semgrep rules (no innerHTML, no eval, no network calls).

## Limits

Activation tensors only, one output per layer, fixed operator order, random sizes, 16-byte alignment unless stated, and the exact optimum only on seven-tensor graphs. Results are about these synthetic graphs, not about esp-tflite-micro, TensorFlow Lite Micro or any chip.

## License

MIT. Inspired by esp-tflite-micro (Apache-2.0, github.com/espressif/esp-tflite-micro). Arenaplan uses none of its code.
