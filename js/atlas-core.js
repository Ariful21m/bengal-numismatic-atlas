/* Pure helpers for the atlas (no DOM). Loaded in the browser and in Node tests. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.AtlasCore = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const GROUPS = ["Ancient Bengal", "Bengal Sultanate", "North-East India"];

  /** Format a signed year (negative = BCE). */
  function formatYear(y) {
    if (y < 0) return `${-y} BCE`;
    return `${y} CE`;
  }

  /** Linear scale from [d0, d1] to [r0, r1]. */
  function scaleLinear(d0, d1, r0, r1) {
    const k = (r1 - r0) / (d1 - d0);
    const f = (v) => r0 + (v - d0) * k;
    f.invert = (px) => d0 + (px - r0) / k;
    return f;
  }

  /** Project lon/lat to SVG coordinates using the projection block written by tools/build_map.py. */
  function project(p, lon, lat) {
    return [(lon - p.west) * p.scale * p.coslat0, (p.north - lat) * p.scale];
  }

  /** Traditions active in a given year (inclusive). */
  function activeIn(traditions, year) {
    return traditions.filter((t) => t.start <= year && year <= t.end);
  }

  /** Assign each tradition a lane so that bars in the same group never overlap. */
  function assignLanes(traditions, groups = GROUPS) {
    const lanes = {};
    let laneIndex = 0;
    const out = [];
    for (const g of groups) {
      const items = traditions.filter((t) => t.group === g).sort((a, b) => a.start - b.start);
      const ends = []; // end year of the last bar in each sub-lane
      for (const t of items) {
        let k = ends.findIndex((e) => e < t.start);
        if (k === -1) { k = ends.length; ends.push(t.end); } else ends[k] = t.end;
        out.push({ id: t.id, group: g, lane: laneIndex + k });
      }
      lanes[g] = { first: laneIndex, count: Math.max(ends.length, 1) };
      laneIndex += Math.max(ends.length, 1);
    }
    return { lanes, rows: out, total: laneIndex };
  }

  /** Basic integrity checks used by the test suite and the build. Returns a list of problems. */
  function validate(traditions, datasets, map) {
    const problems = [];
    const ids = new Set();
    for (const t of traditions) {
      if (ids.has(t.id)) problems.push(`duplicate id ${t.id}`);
      ids.add(t.id);
      if (!GROUPS.includes(t.group)) problems.push(`${t.id}: unknown group ${t.group}`);
      if (!(t.start < t.end)) problems.push(`${t.id}: start must be before end`);
      if (!t.facts || t.facts.length < 2) problems.push(`${t.id}: needs at least two facts`);
      if (!t.sources || t.sources.length < 2) problems.push(`${t.id}: needs at least two sources`);
      for (const s of t.sources || []) {
        if (!/^https:\/\//.test(s[1])) problems.push(`${t.id}: source is not https: ${s[1]}`);
      }
      if (t.dataset && !(t.dataset.id in datasets)) problems.push(`${t.id}: unknown dataset ${t.dataset.id}`);
      if (map) {
        const pts = [t.marker].concat(t.extraMarkers || []);
        for (const m of pts) {
          const [x, y] = project(map.projection, m.lon, m.lat);
          if (x < 0 || y < 0 || x > map.width || y > map.height) problems.push(`${t.id}: marker outside the map`);
        }
      }
    }
    for (const [id, d] of Object.entries(datasets)) {
      if (d.groups && d.groupUnit === "classes") {
        const sum = d.groups.reduce((a, g) => a + g[1], 0);
        if (sum !== d.classes) problems.push(`${id}: class groups add to ${sum}, not ${d.classes}`);
      }
      if (d.groups && d.groupUnit === "images") {
        const sum = d.groups.reduce((a, g) => a + g[1], 0);
        if (sum !== d.images) problems.push(`${id}: image groups add to ${sum}, not ${d.images}`);
      }
    }
    return problems;
  }

  return { GROUPS, formatYear, scaleLinear, project, activeIn, assignLanes, validate };
});
