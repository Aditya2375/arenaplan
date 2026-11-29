// regenerates tests/expected.json from the engine. Run by hand after an intended change, then review the diff.
import { writeFileSync } from "node:fs";
import * as E from "../docs/eval.js";
const t = { cfg: E.CFG, planner: E.plannerTable(), optimum: E.optimumTable(), held: E.heldTable(), align: E.alignTable(), fit: E.fitTable(), depth: E.depthTable() };
writeFileSync(new URL("./expected.json", import.meta.url), JSON.stringify(t, null, 1) + "\n");
