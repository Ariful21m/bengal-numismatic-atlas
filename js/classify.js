/* Coin classifier page: runs the exported ONNX model in the browser with ONNX Runtime Web.
   One model per collection, each in its own folder of the Hugging Face model repository (data/links.js). */
(function () {
  "use strict";
  const C = window.CoinCore;
  const LINKS = window.ATLAS_LINKS || {};
  const MODEL_ROOT = LINKS.model || "";
  const ORT_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
  const MAX_SIDE = 2048; // very large photos are first reduced to this size, to save memory

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (p) => `${(p * 100).toFixed(p >= 0.995 || p < 0.001 ? 0 : 1)}%`;
  // Collections shown in the picker: all of them, or the list in data/links.js (`collections`).
  const SHOWN = C.COLLECTIONS.filter((c) => !Array.isArray(LINKS.collections) || LINKS.collections.includes(c.id));
  const pick = (hash) => { const c = C.collectionFromHash(hash); return SHOWN.includes(c) ? c : SHOWN[0]; };
  const state = { session: null, meta: null, labels: null, busy: false, collection: pick(location.hash), loadId: 0 };
  const base = () => `${MODEL_ROOT}${state.collection.id}/`;
  const current = (id) => id === state.loadId;   // false once the visitor has switched to another collection

  function setStatus(text) { $("status").textContent = text; }

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = src; s.crossOrigin = "anonymous";
      s.onload = resolve; s.onerror = () => reject(new Error(`could not load ${src}`));
      document.head.appendChild(s);
    });
  }

  async function fetchWithProgress(url, onProgress) {
    const res = await fetch(url);
    if (!res.ok) throw Object.assign(new Error(`${res.status} for ${url}`), { status: res.status });
    const total = Number(res.headers.get("content-length")) || 0;
    if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
    const reader = res.body.getReader();
    const chunks = []; let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); got += value.length;
      onProgress(got, total);
    }
    const out = new Uint8Array(got); let o = 0;
    for (const c of chunks) { out.set(c, o); o += c.length; }
    return out;
  }

  function setInputEnabled(on) {
    $("drop").setAttribute("aria-disabled", on ? "false" : "true");
    $("file").disabled = !on;
    $("drop").style.opacity = on ? 1 : 0.5;
  }

  function notPublished(detail) {
    setInputEnabled(false);
    setStatus("");
    const name = state.collection.name;
    $("results").innerHTML = `<div class="empty-state"><h3>The ${esc(name)} model has not been published yet</h3>
      <p>Each collection's model is trained with the atlas's Kaggle notebook and then placed in its own folder of a free
      Hugging Face model repository. Once <code>${esc(state.collection.id)}/model.onnx</code> and <code>labels.json</code> are there,
      this page works automatically. Meanwhile, try another collection above.</p>
      <p class="muted" style="font-size:13px">Details: ${esc(detail)}</p>
      ${LINKS.github ? `<p><a class="btn" href="${esc(LINKS.github)}">How to train it (GitHub)</a></p>` : ""}</div>`;
    $("model-info").textContent = `No ${name} model yet.`;
  }

  function renderModelInfo(meta) {
    const r = meta.test_results || {};
    const rows = [
      ["Dataset", meta.dataset_name || meta.dataset || "?"],
      ["Classes", String(meta.classes.length)],
      ["Network", `${meta.model_name || "?"} at ${meta.input.size} px`],
    ];
    const level = groupWord();
    const named = [["group_accuracy", `${level}: test accuracy`], ["group_macro_f1", `${level}: test macro-F1`],
      ["accuracy", "Exact type or ruler: test accuracy"], ["top5_accuracy", "Exact type or ruler: right answer among the top 5"],
      ["macro_f1", "Exact type or ruler: test macro-F1"],
      ["clean_accuracy", "Exact type or ruler, photos without conflicting labels: test accuracy"],
      ["ece_before", "Calibration error (ECE) before scaling"],
      ["ece_after", "Calibration error (ECE) after scaling"]];
    for (const [k, label] of named) if (typeof r[k] === "number") rows.push([label, r[k].toFixed(3)]);
    if (r.test_images) rows.push(["Test images (never used in training)", String(r.test_images)]);
    if (meta.created) rows.push(["Trained", meta.created]);
    const demo = String(meta.dataset || "").startsWith("demo");
    $("model-info").innerHTML = (demo ? `<p class="note-box medium">This model was trained in demo mode on synthetic coins. Replace it with a model trained on real data.</p>` : "") +
      `<table class="meta-table">${rows.map(([a, b]) => `<tr><td>${esc(a)}</td><td>${esc(b)}</td></tr>`).join("")}</table>` +
      (meta.dataset_citation ? `<p class="muted" style="font-size:13px;margin-top:8px">Data: ${esc(meta.dataset_citation)}</p>` : "") +
      ((LINKS.modelPage || C.kaggleUrl(LINKS, state.collection.id)) ? `<p style="font-size:13.5px;margin-top:6px">${[
        LINKS.modelPage ? `<a href="${esc(`${LINKS.modelPage}/tree/main/${state.collection.id}`)}">Model files and model card</a>` : "",
        C.kaggleUrl(LINKS, state.collection.id) ? `<a href="${esc(C.kaggleUrl(LINKS, state.collection.id))}" target="_blank" rel="noopener">Training notebook on Kaggle</a>` : "",
      ].filter(Boolean).join(" · ")}</p>` : "");
  }

  function renderExamples(meta) {
    const ex = (meta.examples || []).filter((e) => e && e.file);
    if (!ex.length) return;
    const folder = base();
    $("examples-box").hidden = false;
    $("examples").innerHTML = ex.map((e, i) =>
      `<button type="button" data-i="${i}" title="True class: ${esc(e.label)}"><img src="${esc(folder + e.file)}" alt="Example coin ${i + 1}" loading="lazy" crossorigin="anonymous">${esc(C.cleanName(e.display || e.label || "").slice(0, 22))}</button>`).join("");
    $("examples").querySelectorAll("button").forEach((b) => b.addEventListener("click", async () => {
      const e = ex[Number(b.dataset.i)];
      try {
        const blob = await (await fetch(folder + e.file)).blob();
        classifyBlob(blob, e.label);
      } catch (err) { setStatus(`Could not load the example: ${err.message}`); }
    }));
    if (meta.dataset_citation) $("examples-credit").textContent = `Example images: ${meta.dataset_citation}`;
  }

  async function load(id) {
    if (!MODEL_ROOT) return notPublished("no model address is set in data/links.js");
    const folder = base();
    let meta;
    try {
      const res = await fetch(folder + "labels.json");
      if (!current(id)) return;
      if (!res.ok) return notPublished(`${state.collection.id}/labels.json was not found (${res.status})`);
      meta = await res.json();
    } catch (err) {
      if (current(id)) notPublished(`the model folder could not be reached (${err.message})`);
      return;
    }
    if (!current(id)) return;
    const problems = C.validateMeta(meta);
    if (problems.length) return notPublished(problems.join("; "));
    state.meta = meta;
    state.labels = C.displayLabels(meta);
    renderModelInfo(meta);
    renderExamples(meta);
    setInputEnabled(true);
    try {
      setStatus("Loading the inference engine…");
      if (!window.ort) await loadScript(ORT_BASE + "ort.wasm.min.js");
      window.ort.env.wasm.wasmPaths = ORT_BASE;
      window.ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
      const bytes = await fetchWithProgress(folder + "model.onnx", (got, total) => {
        if (current(id)) setStatus(`Downloading the model… ${Math.round((100 * got) / total)}% of ${(total / 1e6).toFixed(1)} MB (only the first time)`);
      });
      if (!current(id)) return;
      setStatus("Preparing the model…");
      const session = await window.ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
      if (!current(id)) { try { session.release(); } catch (e) { /* already gone */ } return; }
      state.session = session;
      setStatus(`Ready: ${state.collection.name}, ${meta.classes.length} coin types. Your photo stays on this device.`);
    } catch (err) {
      if (!current(id)) return;
      setStatus("");
      $("results").innerHTML = `<p class="note-box low">The model could not be loaded: ${esc(err.message)}. Try reloading the page, or use a recent Chrome, Edge, Firefox or Safari.</p>`;
    }
  }

  function renderPicker() {
    $("collections").innerHTML = SHOWN.map((c) => `<label class="pick">
        <input type="radio" name="collection" value="${esc(c.id)}"${c.id === state.collection.id ? " checked" : ""}>
        <span><b>${esc(c.name)}</b><small>${esc(c.span)}</small></span></label>`).join("");
    $("collections").querySelectorAll("input").forEach((r) => r.addEventListener("change", () => {
      if (r.checked) history.replaceState(null, "", `#${r.value}`), select(pick(r.value));
    }));
  }

  function select(collection) {
    if (state.session) { try { state.session.release(); } catch (e) { /* ignore */ } }
    Object.assign(state, { collection, session: null, meta: null, labels: null, busy: false, loadId: state.loadId + 1 });
    $("collections").querySelectorAll("input").forEach((r) => { r.checked = r.value === collection.id; });
    document.title = `${collection.name} coin classifier: Bengal Numismatic Atlas`;
    $("preview").style.display = "none";
    $("examples-box").hidden = true; $("examples").innerHTML = ""; $("examples-credit").textContent = "";
    $("results").innerHTML = `<p class="empty-state">Choose a photo of a ${esc(collection.name)} coin to see the most likely types.</p>`;
    $("model-info").textContent = "Loading…";
    setInputEnabled(true);
    setStatus("Loading the model…");
    load(state.loadId);
  }

  function imageFromBlob(blob) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => resolve({ img, url });
      img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("this file could not be read as an image")); };
      img.src = url;
    });
  }

  function pixelsOf(img) {
    let w = img.naturalWidth, h = img.naturalHeight;
    const k = Math.min(1, MAX_SIDE / Math.max(w, h));
    w = Math.max(1, Math.round(w * k)); h = Math.max(1, Math.round(h * k));
    const canvas = document.createElement("canvas");
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h);    // transparent areas become white, as in the notebook
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, 0, 0, w, h);
    return { data: ctx.getImageData(0, 0, w, h).data, w, h };
  }

  async function classifyBlob(blob, trueLabel) {
    if (state.busy) return;
    if (/\.tiff?$/i.test(blob.name || "") || blob.type === "image/tiff") {
      setStatus("Most browsers cannot open TIFF files. Please convert the photo to JPG or PNG first.");
      return;
    }
    if (!state.session) { setStatus("The model is still loading. Please wait a moment."); return; }
    const id = state.loadId;
    state.busy = true;
    try {
      const { img, url } = await imageFromBlob(blob);
      $("preview-img").src = url; $("preview").style.display = "block";
      setStatus("Classifying…");
      await new Promise((r) => setTimeout(r, 20));
      const t0 = performance.now();
      const { data, w, h } = pixelsOf(img);
      const s = state.meta.input.size;
      const rgb = C.resizeBicubicRGB(data, w, h, s, s);
      const x = C.toTensor(rgb, s, s, state.meta.input.mean, state.meta.input.std);
      const feeds = { [state.session.inputNames[0]]: new window.ort.Tensor("float32", x, [1, 3, s, s]) };
      const session = state.session;
      const out = await session.run(feeds);
      if (!current(id)) return;
      const probs = out[session.outputNames[0]].data;
      if (probs.length !== state.meta.classes.length) throw new Error(`the model gives ${probs.length} outputs but labels.json lists ${state.meta.classes.length} classes`);
      renderResults(probs, performance.now() - t0, trueLabel);
      setStatus("Done. Your photo stayed on this device.");
    } catch (err) {
      setStatus(`Sorry: ${err.message}.`);
    } finally {
      state.busy = false;
    }
  }

  function groupWord() {
    return { "bengal-sultanate": "Period", "ne-india": "Region" }[state.collection.id] || "Tradition";
  }

  function renderResults(probs, ms, trueLabel) {
    const meta = state.meta;
    const groups = C.groupsOf(meta);
    const top = C.topK(probs, Math.min(5, probs.length));
    const gp = C.groupProbabilities(probs, groups);
    const note = C.confidenceNote(top[0][1], state.labels[top[0][0]], gp[0][1], gp[0][0]);
    const bar = (p, c) => `<span class="bar-track" style="display:block;margin-top:3px"><span class="bar-fill" style="display:block;width:${Math.max(1, p * 100).toFixed(1)}%;background:${c}"></span></span>`;
    const truth = trueLabel ? `<p class="muted" style="font-size:13.5px">This test image's true class: <b>${esc(C.cleanName(String(trueLabel).split("/").pop()))}</b> (${esc(C.classPath(trueLabel))})</p>` : "";
    $("results").innerHTML = `
      <div class="note-box ${note.level}">${esc(note.text)}</div>${truth}
      <h3 style="font-size:1rem;margin:0 0 6px">${groupWord()}</h3>
      <div class="bar-list">${gp.slice(0, 4).map(([g, p]) => `<div class="bar-item"><div class="lab"><span>${esc(g)}</span><span>${pct(p)}</span></div>${bar(p, "#009E73")}</div>`).join("")}</div>
      <h3 style="font-size:1rem;margin:0 0 2px">Exact type or ruler: top candidates</h3>
      <p class="muted" style="font-size:12.5px;margin:0 0 6px">Coins of one ${groupWord().toLowerCase()} look alike; check the inscription, symbols and dots against these candidates.</p>
      <div class="bar-list">${top.map(([i, p]) => `<div class="bar-item"><div class="lab"><span>${esc(state.labels[i])}</span><span>${pct(p)}</span></div>
        <div class="sub">${esc(C.classPath(meta.classes[i]))}</div>${bar(p, "#0072B2")}</div>`).join("")}</div>
      <p class="muted" style="font-size:12.5px">Computed on this device in ${Math.round(ms)} ms.</p>`;
  }

  // Inputs: click, keyboard, drag and drop, paste
  $("file").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) classifyBlob(f); e.target.value = ""; });
  $("drop").addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); } });
  ["dragenter", "dragover"].forEach((ev) => $("drop").addEventListener(ev, (e) => { e.preventDefault(); $("drop").classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => $("drop").addEventListener(ev, (e) => { e.preventDefault(); $("drop").classList.remove("over"); }));
  $("drop").addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) classifyBlob(f); });
  window.addEventListener("paste", (e) => { const f = [...(e.clipboardData || {}).files || []][0]; if (f) classifyBlob(f); });

  window.addEventListener("hashchange", () => {
    const c = pick(location.hash);
    if (c.id !== state.collection.id) select(c);
  });
  renderPicker();
  select(state.collection);
})();
