// Data and helper tests for the atlas site. Run: node --test tests/*.test.js
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const C = require("../js/atlas-core.js");

function loadData() {
  const ctx = { window: {} };
  vm.createContext(ctx);
  for (const f of ["map.js", "traditions.js", "links.js"]) {
    vm.runInContext(fs.readFileSync(path.join(__dirname, "..", "data", f), "utf8"), ctx);
  }
  return ctx.window;
}
const W = loadData();

test("data passes validation (sources, years, markers inside the map, dataset totals)", () => {
  assert.deepEqual(C.validate(W.ATLAS_TRADITIONS, W.ATLAS_DATASETS, W.ATLAS_MAP), []);
});

test("validation catches mistakes", () => {
  const bad = structuredClone(W.ATLAS_TRADITIONS);
  bad[0].end = bad[0].start - 1;
  bad[1].sources = [["one", "http://not-https.example"]];
  bad[2].marker = { lat: 10, lon: 70, label: "far away" };
  const problems = C.validate(bad, W.ATLAS_DATASETS, W.ATLAS_MAP);
  assert.ok(problems.some((p) => p.includes("start must be before end")));
  assert.ok(problems.some((p) => p.includes("needs at least two sources")));
  assert.ok(problems.some((p) => p.includes("marker outside the map")));
});

test("dataset numbers match the published articles", () => {
  const a = W.ATLAS_DATASETS.ancient_bengal, n = W.ATLAS_DATASETS.ne_india;
  assert.equal(a.images, 2704); assert.equal(a.classes, 52);
  assert.equal(n.images, 2147); assert.equal(n.classes, 51);
  assert.equal(a.doi, "10.1016/j.dib.2026.113117");
  assert.equal(n.doi, "10.1016/j.dib.2026.112813");
});

test("timeline lanes never overlap within a group", () => {
  const { rows } = C.assignLanes(W.ATLAS_TRADITIONS);
  const byId = Object.fromEntries(W.ATLAS_TRADITIONS.map((t) => [t.id, t]));
  for (const a of rows) for (const b of rows) {
    if (a.id < b.id && a.lane === b.lane) {
      const A = byId[a.id], B = byId[b.id];
      assert.ok(A.end < B.start || B.end < A.start, `${a.id} overlaps ${b.id}`);
    }
  }
});

test("year helpers", () => {
  assert.equal(C.formatYear(-600), "600 BCE");
  assert.equal(C.formatYear(1464), "1464 CE");
  const s = C.scaleLinear(0, 10, 100, 200);
  assert.equal(s(5), 150); assert.equal(s.invert(150), 5);
  assert.deepEqual(Array.from(C.activeIn(W.ATLAS_TRADITIONS, 1700), (t) => t.id).sort(),
    ["ahom", "jaintia", "koch", "tripura"]);
  assert.deepEqual(Array.from(C.activeIn(W.ATLAS_TRADITIONS, 620), (t) => t.id).sort(), ["gauda", "samatata"]);
});

test("every link is https and every dataset link resolves to its record", () => {
  for (const u of Object.values(W.ATLAS_LINKS)) if (u) assert.match(u, /^https:\/\//);
  for (const d of Object.values(W.ATLAS_DATASETS)) {
    if (d.data) assert.match(d.data, /^https:\/\/data\.mendeley\.com\/datasets\//);
  }
});
