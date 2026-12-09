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
  const s = W.ATLAS_DATASETS.sultanate;
  assert.equal(s.images, 6947); assert.equal(s.classes, 53); assert.equal(s.groups.length, 8);
  assert.equal(s.dataDoi, "10.17632/csfzn53hyb.1");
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
  for (const u of Object.values(W.ATLAS_LINKS)) if (typeof u === "string" && u) assert.match(u, /^https:\/\//);
  const ids = require("../js/classifier-core.js").COLLECTIONS.map((c) => c.id);
  for (const c of W.ATLAS_LINKS.collections || []) assert.ok(ids.includes(c), `unknown collection in links.js: ${c}`);
  const k = W.ATLAS_LINKS.kaggle;
  if (k && typeof k === "object") for (const [id, u] of Object.entries(k)) {
    assert.ok(ids.includes(id), `unknown collection in links.js kaggle: ${id}`);
    if (u) assert.match(u, /^https:\/\/www\.kaggle\.com\/code\//, `kaggle link for ${id} should be a Kaggle notebook URL`);
  } else if (k) assert.match(k, /^https:\/\/www\.kaggle\.com\/code\//);
  for (const d of Object.values(W.ATLAS_DATASETS)) {
    if (d.data) assert.match(d.data, /^https:\/\/data\.mendeley\.com\/datasets\//);
  }
});

test("classifier page: one model folder per published dataset, chosen by the URL hash", () => {
  const K = require("../js/classifier-core.js");
  assert.deepEqual(K.COLLECTIONS.map((c) => c.id), ["ancient-bengal", "bengal-sultanate", "ne-india"]);
  for (const c of K.COLLECTIONS) assert.ok(c.dataset in W.ATLAS_DATASETS && W.ATLAS_DATASETS[c.dataset].data, c.id);
  assert.equal(K.collectionFromHash("#bengal-sultanate").id, "bengal-sultanate");
  assert.equal(K.collectionFromHash("#NE-India").id, "ne-india");
  assert.equal(K.collectionFromHash("").id, "ancient-bengal");
  assert.equal(K.collectionFromHash("#t=samatata").id, "ancient-bengal");
});

test("classifier page: folder names are shown as people read them", () => {
  const K = require("../js/classifier-core.js");
  assert.equal(K.cleanName("6. Habshi , Sur and Afghan (1487-1563)"), "Habshi, Sur and Afghan (1487-1563)");
  assert.equal(K.cleanName("Minor_Kings"), "Minor Kings");
  assert.equal(K.cleanName("SAM1A.1-1A.5"), "SAM1A.1-1A.5");
  assert.equal(K.classPath("1. Early Khalji & Delhi-appointed Governors (1203-1287)/Mohammad Bin Sham"),
    "Early Khalji & Delhi-appointed Governors (1203-1287)");
  const meta = { classes: ["3. Ilyas Shahi Dynasty (1345-1414)/Sikandar Shah", "Minor Sultan", "Ahom/Sikandar Shah"],
    groups: ["3. Ilyas Shahi Dynasty (1345-1414)", "Minor Sultan", "Ahom"] };
  assert.deepEqual(K.displayLabels(meta), ["Sikandar Shah (Ilyas Shahi Dynasty (1345-1414))", "Minor Sultan", "Sikandar Shah (Ahom)"]);
  assert.deepEqual(K.groupProbabilities([0.5, 0.3, 0.2], meta.groups).map((g) => g[0]),
    ["Ilyas Shahi Dynasty (1345-1414)", "Minor Sultan", "Ahom"]);
});

test("classifier page: the note leads with the region when the exact type is uncertain", () => {
  const K = require("../js/classifier-core.js");
  assert.equal(K.confidenceNote(0.9, "Rudra Simha", 0.99, "Assam").level, "high");
  const n = K.confidenceNote(0.35, "Rudra Simha", 0.97, "Assam");
  assert.equal(n.level, "medium");
  assert.match(n.text, /^Assam \(97%\)\. The exact type is uncertain/);
  assert.match(K.confidenceNote(0.6, "Rudra Simha", 0.95, "Assam").text, /probably Rudra Simha \(60%\)/);
  assert.equal(K.confidenceNote(0.3, "Rudra Simha", 0.5, "Assam").level, "low");
  assert.equal(K.confidenceNote(0.6, "Rudra Simha").level, "medium");          // older callers: no group given
});

test("Kaggle notebook link: one URL for all collections, or one per collection", () => {
  const K = require("../js/classifier-core.js");
  const one = "https://www.kaggle.com/code/someone/coins";
  assert.equal(K.kaggleUrl({ kaggle: one }, "ne-india"), one);
  const two = { kaggle: { "ancient-bengal": "https://www.kaggle.com/code/someone/ab", "ne-india": "" } };
  assert.equal(K.kaggleUrl(two, "ancient-bengal"), "https://www.kaggle.com/code/someone/ab");
  assert.equal(K.kaggleUrl(two, "ne-india"), "");
  assert.equal(K.kaggleUrl(two, "bengal-sultanate"), "");
  assert.equal(K.kaggleUrl({}, "ne-india"), "");
  assert.equal(K.kaggleUrl({ kaggle: "javascript:alert(1)" }, "ne-india"), "");
});
