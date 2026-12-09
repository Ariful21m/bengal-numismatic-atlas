/* Bengal Numismatic Atlas: timeline, map, detail card and dataset cards. */
(function () {
  "use strict";
  const C = window.AtlasCore;
  const T = window.ATLAS_TRADITIONS;
  const D = window.ATLAS_DATASETS;
  const MAP = window.ATLAS_MAP;
  const LINKS = window.ATLAS_LINKS || {};
  const SVGNS = "http://www.w3.org/2000/svg";
  const COLORS = { "Ancient Bengal": "#E69F00", "Bengal Sultanate": "#009E73", "North-East India": "#0072B2" };
  const byStart = T.slice().sort((a, b) => a.start - b.start);

  const state = { year: 700, selected: "harikela", groups: new Set(C.GROUPS) };

  function el(tag, attrs = {}, children = []) {
    const svg = ["svg", "g", "rect", "text", "line", "path", "circle", "title", "tspan"].includes(tag);
    const node = svg ? document.createElementNS(SVGNS, tag) : document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined) continue;
      if (k === "text") node.textContent = v;
      else if (k === "html") node.innerHTML = v;
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v);
    }
    for (const c of [].concat(children)) if (c) node.appendChild(c);
    return node;
  }
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const visible = (t) => state.groups.has(t.group);
  const isActive = (t) => t.start <= state.year && state.year <= t.end;

  /* ---------- Group chips ---------- */
  function renderChips() {
    const box = document.getElementById("chips");
    box.innerHTML = "";
    for (const g of C.GROUPS) {
      box.appendChild(el("button", {
        class: "chip", type: "button", "aria-pressed": state.groups.has(g) ? "true" : "false",
        onclick: () => {
          if (state.groups.has(g) && state.groups.size > 1) state.groups.delete(g); else state.groups.add(g);
          const sel = T.find((t) => t.id === state.selected);
          if (sel && !visible(sel)) state.selected = byStart.find(visible).id;
          update();
        },
      }, [el("span", { class: "dot", style: `background:${COLORS[g]}` }), el("span", { text: g })]));
    }
  }

  /* ---------- Timeline ---------- */
  const TL = { w: 1100, left: 150, right: 20, top: 30, lane: 30, d0: -650, d1: 1960 };
  function renderTimeline() {
    const host = document.getElementById("timeline");
    host.innerHTML = "";
    const shown = T.filter(visible);
    const layout = C.assignLanes(shown);
    const h = TL.top + layout.total * TL.lane + 34;
    const x = C.scaleLinear(TL.d0, TL.d1, TL.left, TL.w - TL.right);
    const svg = el("svg", { viewBox: `0 0 ${TL.w} ${h}`, "aria-hidden": "true" });

    // Axis
    const axis = el("g", { class: "t-axis" });
    for (let y = -500; y <= 1750; y += 250) {
      axis.appendChild(el("line", { x1: x(y), x2: x(y), y1: TL.top - 6, y2: h - 26 }));
      axis.appendChild(el("text", { x: x(y), y: h - 8, "text-anchor": "middle", text: y === 0 ? "BCE | CE" : C.formatYear(y) }));
    }
    svg.appendChild(axis);

    // Group labels
    const lanesG = el("g", { class: "t-lane" });
    for (const g of C.GROUPS) {
      const L = layout.lanes[g];
      if (!state.groups.has(g)) continue;
      const yMid = TL.top + (L.first + L.count / 2) * TL.lane;
      lanesG.appendChild(el("text", { x: 8, y: yMid + 4, text: g, style: "font-weight:600" }));
      lanesG.appendChild(el("rect", { x: 0, y: TL.top + L.first * TL.lane + 3, width: 4, height: L.count * TL.lane - 6, fill: COLORS[g] }));
    }
    svg.appendChild(lanesG);

    // Bars
    for (const row of layout.rows) {
      const t = T.find((d) => d.id === row.id);
      const x0 = x(t.start), x1 = x(t.end), y = TL.top + row.lane * TL.lane + 4;
      const w = Math.max(x1 - x0, 4);
      const cls = ["t-bar", isActive(t) ? "" : "dim", t.id === state.selected ? "selected" : ""].join(" ");
      const g = el("g", {
        class: cls, tabindex: 0, role: "button", "aria-label": `${t.name}, ${t.period}`,
        onclick: () => select(t.id, true),
        onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(t.id, true); } },
      });
      g.appendChild(el("title", { text: `${t.name}: ${t.period}` }));
      g.appendChild(el("rect", { x: x0, y, width: w, height: TL.lane - 8, fill: COLORS[t.group] }));
      const labelW = t.name.length * 7 + 10;
      const inside = w > labelW;
      const roomRight = x1 + 6 + labelW < TL.w - 4;
      const ink = inside && isActive(t) && t.group === "North-East India" ? "#fff" : "#2a2118";
      g.appendChild(el("text", {
        x: inside ? x0 + 6 : roomRight ? x1 + 6 : x0 - 6, y: y + (TL.lane - 8) / 2 + 4,
        "text-anchor": inside || roomRight ? "start" : "end", style: `fill:${ink}`, text: t.name,
      }));
      svg.appendChild(g);
    }

    // Year cursor
    const cx = x(state.year);
    svg.appendChild(el("line", { class: "t-cursor", x1: cx, x2: cx, y1: TL.top - 14, y2: h - 26 }));
    svg.appendChild(el("text", { class: "t-cursor-label", x: cx, y: TL.top - 18, "text-anchor": "middle", text: C.formatYear(state.year) }));
    host.appendChild(svg);
    // On narrow screens the timeline scrolls sideways: keep the chosen year in view.
    if (host.scrollWidth > host.clientWidth) host.scrollLeft = (cx / TL.w) * host.scrollWidth - host.clientWidth / 2;
  }

  /* ---------- Map ---------- */
  const LABEL_SIDE = { samatata: "left", vanga: "right", sultanate: "left", harikela: "right", tripura: "right", gauda: "left", kamarupa: "right", koch: "right", ahom: "above", jaintia: "right" };
  const PLACE_LABELS = [
    { text: "BANGLADESH", lon: 89.35, lat: 22.72, cls: "m-label" },
    { text: "INDIA", lon: 86.2, lat: 23.0, cls: "m-label" },
    { text: "NEPAL", lon: 86.0, lat: 27.55, cls: "m-label" },
    { text: "BHUTAN", lon: 90.45, lat: 27.42, cls: "m-label" },
    { text: "MYANMAR", lon: 94.9, lat: 22.6, cls: "m-label" },
    { text: "Bay of Bengal", lon: 89.4, lat: 20.95, cls: "m-water-label" },
  ];
  let mapSvg = null;
  function renderMapBase() {
    const host = document.getElementById("map");
    host.innerHTML = "";
    mapSvg = el("svg", { viewBox: `0 0 ${MAP.width} ${MAP.height}`, role: "img", "aria-label": "Map of Bengal and North-East India with the coinage traditions marked" });
    mapSvg.appendChild(el("path", { class: "m-land", d: MAP.land }));
    for (const s of MAP.states) mapSvg.appendChild(el("path", { class: "m-state", d: s.d }));
    for (const d of Object.values(MAP.countries)) mapSvg.appendChild(el("path", { class: "m-country", d }));
    for (const r of MAP.rivers) mapSvg.appendChild(el("path", { class: "m-river", d: r.d, style: `stroke-width:${r.rank <= 4 ? 2.6 : 1.6}` }));
    for (const r of MAP.riverLabels || []) mapSvg.appendChild(el("text", { class: "m-river-label", x: r.x + 6, y: r.y - 8, text: r.label }));
    for (const p of PLACE_LABELS) {
      const [x, y] = C.project(MAP.projection, p.lon, p.lat);
      mapSvg.appendChild(el("text", { class: p.cls, x, y, "text-anchor": "middle", text: p.text }));
    }
    mapSvg.appendChild(el("g", { id: "markers" }));
    mapSvg.appendChild(el("text", { x: MAP.width - 10, y: MAP.height - 10, "text-anchor": "end", style: "font:15px var(--sans);fill:#6b7f87", text: "Base map: Natural Earth" }));
    host.appendChild(mapSvg);
  }

  function renderMarkers() {
    const layer = mapSvg.querySelector("#markers");
    layer.innerHTML = "";
    // Draw the selected tradition last so that it sits on top.
    const order = T.filter(visible).sort((a, b) => (a.id === state.selected) - (b.id === state.selected));
    for (const t of order) {
      const pts = [t.marker].concat(t.extraMarkers || []);
      pts.forEach((m, i) => {
        const [x, y] = C.project(MAP.projection, m.lon, m.lat);
        const side = LABEL_SIDE[t.id] || "right";
        const cls = ["m-marker", isActive(t) ? "" : "dim", t.id === state.selected ? "selected" : ""].join(" ");
        const g = el("g", {
          class: cls, tabindex: i === 0 ? 0 : -1, role: "button", "aria-label": `${t.name}: ${m.label}`,
          onclick: () => select(t.id, true),
          onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(t.id, true); } },
        });
        g.appendChild(el("title", { text: `${t.name} (${t.period}): ${m.label}` }));
        if (t.id === state.selected) g.appendChild(el("circle", { class: "ring", cx: x, cy: y, r: 19 }));
        g.appendChild(el("circle", { cx: x, cy: y, r: i === 0 ? 11 : 8, fill: COLORS[t.group] }));
        const label = i === 0 ? t.name : m.label.replace(/ \(approx\.\)/, "");
        const s = i === 0 ? side : "below";
        const pos = {
          left: [x - 17, y + 7, "end"], right: [x + 17, y + 7, "start"],
          above: [x, y - 20, "middle"], below: [x, y + 30, "middle"],
        }[s];
        g.appendChild(el("text", {
          x: pos[0], y: pos[1], "text-anchor": pos[2],
          style: i === 0 ? "font-size:21px" : "font-size:17px;font-weight:500", text: label,
        }));
        layer.appendChild(g);
      });
    }
  }

  /* ---------- Detail card ---------- */
  function renderDetail() {
    const t = T.find((d) => d.id === state.selected);
    const box = document.getElementById("detail");
    const i = byStart.filter(visible).findIndex((d) => d.id === t.id);
    const list = byStart.filter(visible);
    const prev = list[(i - 1 + list.length) % list.length], next = list[(i + 1) % list.length];
    let ds = "";
    if (t.dataset) {
      const d = D[t.dataset.id];
      const parts = [];
      if (t.dataset.classes) parts.push(`${t.dataset.classes} classes`);
      if (t.dataset.images) parts.push(`${t.dataset.images.toLocaleString()} images`);
      const where = d.data ? `<a href="#ds-${t.dataset.id}">${esc(shortTitle(t.dataset.id))}</a>` : esc(shortTitle(t.dataset.id));
      ds = `<div class="ds"><b>In the data:</b> ${parts.length ? esc(parts.join(", ")) + " in the " : "the "}${where}${t.dataset.note ? ` <span class="muted">(${esc(t.dataset.note)})</span>` : ""}.</div>`;
    }
    box.innerHTML = `
      <span class="badge" style="background:${COLORS[t.group]}">${esc(t.group)}</span>
      <h3>${esc(t.name)}</h3>
      <p class="sub">${esc(t.subtitle)}</p>
      <dl class="facts-meta">
        <dt>Period</dt><dd>${esc(t.period)}</dd>
        <dt>Metal</dt><dd>${esc(t.metal)}</dd>
        <dt>Region</dt><dd>${esc(t.region)}</dd>
      </dl>
      <ul class="facts">${t.facts.map((f) => `<li>${esc(f)}</li>`).join("")}</ul>
      ${ds}
      <details open><summary>Sources (${t.sources.length})</summary>
        <ol class="sources">${t.sources.map(([n, u]) => `<li><a href="${esc(u)}" target="_blank" rel="noopener">${esc(n)}</a></li>`).join("")}</ol>
      </details>
      <div class="nav-row">
        <button class="btn" type="button" data-go="${prev.id}" aria-label="Previous tradition: ${esc(prev.name)}">← ${esc(prev.name)}</button>
        <button class="btn" type="button" data-go="${next.id}" aria-label="Next tradition: ${esc(next.name)}">${esc(next.name)} →</button>
      </div>`;
    box.querySelectorAll("[data-go]").forEach((b) => b.addEventListener("click", () => select(b.dataset.go, true)));
  }

  // The classifier collection for a dataset card, if its model is offered on the classifier page.
  function classifierFor(id) {
    const c = { ancient_bengal: "ancient-bengal", ne_india: "ne-india", sultanate: "bengal-sultanate" }[id];
    return c && (!Array.isArray(LINKS.collections) || LINKS.collections.includes(c)) ? c : "";
  }

  function shortTitle(id) {
    return { ancient_bengal: "Ancient Bengal dataset", ne_india: "North-East India dataset", sultanate: "Bengal Sultanate dataset" }[id] || id;
  }

  /* ---------- Dataset cards ---------- */
  function renderDatasets() {
    const box = document.getElementById("dataset-cards");
    box.innerHTML = "";
    for (const [id, d] of Object.entries(D)) {
      const card = el("article", { class: "card", id: `ds-${id}` });
      if (!d.data) {
        card.innerHTML = `<h3>${esc(d.title)}</h3><p class="meta">${esc(d.authors)} · ${esc(d.journal)}</p>
          <p class="pending">Images, classes and links will appear here when the dataset is published.</p>`;
        box.appendChild(card);
        continue;
      }
      const counted = d.groups.every((g) => typeof g[1] === "number");
      const max = counted ? Math.max(...d.groups.map((g) => g[1])) : 1;
      const color = { ne_india: COLORS["North-East India"], sultanate: COLORS["Bengal Sultanate"] }[id] || COLORS["Ancient Bengal"];
      const groupsHtml = counted
        ? `<div class="bars" role="table" aria-label="Composition by ${esc(d.groupUnit)}">
          <div class="muted" style="font-size:12.5px;margin-bottom:4px">${esc(d.groupLabel || (d.groupUnit === "classes" ? "Classes per tradition" : "Images per region"))}</div>
          ${d.groups.map(([n, v]) => `<div class="bar-row" role="row"><span role="cell">${esc(n)}</span>
            <span class="bar-track" role="presentation"><span class="bar-fill" style="display:block;width:${(100 * v / max).toFixed(1)}%;background:${color}"></span></span>
            <span class="n" role="cell">${v.toLocaleString()}</span></div>`).join("")}
        </div>`
        : `<div class="muted" style="font-size:12.5px;margin-bottom:6px">${d.groups.length} groups</div>
          <ul class="group-list">${d.groups.map(([n]) => `<li style="border-left:3px solid ${color}">${esc(n)}</li>`).join("")}</ul>`;
      card.innerHTML = `
        <h3>${esc(d.title)}</h3>
        <p class="meta">${esc(d.authors)} · <i>${esc(d.journal)}</i></p>
        <div class="stats">
          <div class="stat"><b>${d.images.toLocaleString()}</b><span>images</span></div>
          <div class="stat"><b>${d.classes}</b><span>classes</span></div>
          <div class="stat"><b>512²</b><span>px, TIFF</span></div>
        </div>
        ${groupsHtml}
        <p class="meta">Span: ${esc(d.span)} · Licence: ${esc(d.licence)}</p>
        ${d.note ? `<p class="note">${esc(d.note)}</p>` : ""}
        <div class="links">
          ${d.doi ? `<a class="btn primary" href="https://doi.org/${esc(d.doi)}" target="_blank" rel="noopener">Article</a>` : ""}
          <a class="btn${d.doi ? "" : " primary"}" href="${esc(d.data)}" target="_blank" rel="noopener">Images on Mendeley Data</a>
          ${classifierFor(id) ? `<a class="btn" href="classify.html#${esc(classifierFor(id))}">Classify a coin</a>` : ""}
        </div>`;
      box.appendChild(card);
    }
  }

  function renderKitButtons() {
    const box = document.getElementById("kit-buttons");
    // links.kaggle: one URL, or one URL per collection ({ "ancient-bengal": "...", "ne-india": "..." }).
    const KAGGLE_NAMES = { "ancient-bengal": "Ancient Bengal", "bengal-sultanate": "Bengal Sultanate", "ne-india": "North-East India" };
    const kaggle = typeof LINKS.kaggle === "string" ? [[LINKS.kaggle, "Open the Kaggle notebook", ""]]
      : Object.entries(LINKS.kaggle || {}).map(([id, u]) => [u, `Kaggle notebook: ${KAGGLE_NAMES[id] || id}`, ""]);
    const items = [
      ["classify.html", "Classify a coin", "primary"],
      ...kaggle,
      [LINKS.github ? `${LINKS.github}/blob/main/kit/bengal_coin_classifier.ipynb` : "", "Notebook on GitHub", ""],
      [LINKS.github, "Source code", ""],
    ];
    box.innerHTML = items.filter((i) => typeof i[0] === "string" && i[0]).map(([u, label, cls]) =>
      `<a class="btn ${cls}" href="${esc(u)}"${u.startsWith("http") ? ' target="_blank" rel="noopener"' : ""}>${esc(label)}</a>`).join("");
    // Show the "Model files" button only once a model has been published (the notebook writes the front-page README.md).
    if (LINKS.model && LINKS.modelPage && window.fetch) {
      fetch(LINKS.model + "README.md", { method: "HEAD" }).then((r) => {
        if (r.ok) box.insertAdjacentHTML("beforeend", `<a class="btn" href="${esc(LINKS.modelPage)}" target="_blank" rel="noopener">Model files</a>`);
      }).catch(() => {});
    }
    if (LINKS.zenodo || LINKS.github) {
      const u = LINKS.zenodo || LINKS.github;
      document.getElementById("cite-text").innerHTML =
        `Islam, A. (2026). <i>Bengal Numismatic Atlas</i> (Version 0.3.0) [Software]. ${LINKS.zenodo ? "Zenodo. " : ""}<a href="${esc(u)}">${esc(u.replace("https://", ""))}</a>`;
    }
    if (LINKS.author) document.getElementById("author-link").href = LINKS.author;
  }

  /* ---------- State ---------- */
  function select(id, moveYear) {
    const t = T.find((d) => d.id === id);
    if (!t) return;
    state.selected = id;
    if (moveYear && !isActive(t)) state.year = Math.round((t.start + Math.min(t.end, t.start + 100)) / 2 / 10) * 10;
    document.getElementById("year").value = state.year;
    if (history.replaceState) history.replaceState(null, "", `#t=${id}`);
    update();
  }

  function update() {
    document.getElementById("year-out").textContent = C.formatYear(state.year);
    renderChips();
    renderTimeline();
    renderMarkers();
    renderDetail();
  }

  function init() {
    const problems = C.validate(T, D, MAP);
    if (problems.length) console.warn("Atlas data problems:", problems);
    const m = /#t=([\w-]+)/.exec(location.hash);
    if (m && T.some((t) => t.id === m[1])) {
      state.selected = m[1];
      const t = T.find((d) => d.id === m[1]);
      state.year = Math.round((t.start + Math.min(t.end, t.start + 100)) / 2 / 10) * 10;
    }
    const slider = document.getElementById("year");
    slider.value = state.year;
    slider.addEventListener("input", () => {
      state.year = Number(slider.value);
      const sel = T.find((t) => t.id === state.selected);
      if (!isActive(sel)) {
        const now = C.activeIn(T.filter(visible), state.year);
        if (now.length) state.selected = now[0].id;
      }
      update();
    });
    renderMapBase();
    renderDatasets();
    renderKitButtons();
    update();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
