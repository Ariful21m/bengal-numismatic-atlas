/*
 * Coin classifier helpers that run in the browser and in Node tests (no DOM here).
 * The resize reproduces Pillow's BICUBIC resampling (the notebook's evaluation transform),
 * so the web page gives the same probabilities as the notebook for the same image.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.CoinCore = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const PRECISION_BITS = 32 - 8 - 2; // as in Pillow's Resample.c
  const SCALE = Math.pow(2, PRECISION_BITS);

  function bicubic(x) {
    const a = -0.5;
    x = Math.abs(x);
    if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
    return 0;
  }

  /** Pillow's precompute_coeffs + normalize_coeffs_8bpc for one axis. */
  function coefficients(inSize, outSize) {
    const scale = inSize / outSize;
    const filterscale = Math.max(scale, 1);
    const support = 2 * filterscale;
    const ss = 1 / filterscale;
    const bounds = [];
    const weights = [];
    for (let xx = 0; xx < outSize; xx++) {
      const center = (xx + 0.5) * scale;
      let xmin = Math.trunc(center - support + 0.5);
      if (xmin < 0) xmin = 0;
      let xmax = Math.trunc(center + support + 0.5);
      if (xmax > inSize) xmax = inSize;
      xmax -= xmin;
      const k = new Array(xmax);
      let ww = 0;
      for (let x = 0; x < xmax; x++) {
        const w = bicubic((x + xmin - center + 0.5) * ss);
        k[x] = w;
        ww += w;
      }
      for (let x = 0; x < xmax; x++) {
        const v = ww !== 0 ? k[x] / ww : k[x];
        k[x] = v < 0 ? Math.trunc(v * SCALE - 0.5) : Math.trunc(v * SCALE + 0.5);
      }
      bounds.push([xmin, xmax]);
      weights.push(k);
    }
    return { bounds, weights };
  }

  const clip8 = (v) => {
    const r = Math.floor(v / SCALE);
    return r < 0 ? 0 : r > 255 ? 255 : r;
  };

  /**
   * Resize an RGBA pixel array (as from canvas getImageData) to outW x outH RGB with Pillow's BICUBIC.
   * Returns a Uint8ClampedArray of length outW*outH*3.
   */
  function resizeBicubicRGB(rgba, inW, inH, outW, outH) {
    // Same pass order as Pillow (src/libImaging/Resample.c): if the height shrinks by more than
    // twice as much as the width, the vertical pass runs first.
    const verticalFirst = inH - outH > 0 && inH - outH > (inW - outW) * 2;
    return verticalFirst ? resizeVerticalFirst(rgba, inW, inH, outW, outH) : resizeHorizontalFirst(rgba, inW, inH, outW, outH);
  }

  function resizeVerticalFirst(rgba, inW, inH, outW, outH) {
    // Transpose, resize horizontally first, transpose back.
    const t = new Uint8ClampedArray(inW * inH * 4);
    for (let y = 0; y < inH; y++) for (let x = 0; x < inW; x++) {
      const a = (y * inW + x) * 4, b = (x * inH + y) * 4;
      t[b] = rgba[a]; t[b + 1] = rgba[a + 1]; t[b + 2] = rgba[a + 2]; t[b + 3] = rgba[a + 3];
    }
    const o = resizeHorizontalFirst(t, inH, inW, outH, outW);
    const r = new Uint8ClampedArray(outW * outH * 3);
    for (let y = 0; y < outH; y++) for (let x = 0; x < outW; x++) {
      const a = (x * outH + y) * 3, b = (y * outW + x) * 3;
      r[b] = o[a]; r[b + 1] = o[a + 1]; r[b + 2] = o[a + 2];
    }
    return r;
  }

  function resizeHorizontalFirst(rgba, inW, inH, outW, outH) {
    const half = SCALE / 2;
    // Horizontal pass: inH rows x outW columns, 3 channels (a copy when the width does not change).
    const tmp = new Uint8ClampedArray(inH * outW * 3);
    if (inW === outW) {
      for (let i = 0; i < inW * inH; i++) { tmp[i * 3] = rgba[i * 4]; tmp[i * 3 + 1] = rgba[i * 4 + 1]; tmp[i * 3 + 2] = rgba[i * 4 + 2]; }
    }
    const ch = coefficients(inW, outW);
    for (let y = 0; y < inH && inW !== outW; y++) {
      const row = y * inW * 4;
      for (let xx = 0; xx < outW; xx++) {
        const [xmin, n] = ch.bounds[xx];
        const k = ch.weights[xx];
        let r = half, g = half, b = half;
        for (let x = 0; x < n; x++) {
          const p = row + (xmin + x) * 4;
          r += rgba[p] * k[x]; g += rgba[p + 1] * k[x]; b += rgba[p + 2] * k[x];
        }
        const o = (y * outW + xx) * 3;
        tmp[o] = clip8(r); tmp[o + 1] = clip8(g); tmp[o + 2] = clip8(b);
      }
    }
    // Vertical pass (none when the height does not change).
    if (inH === outH) return tmp;
    const cv = coefficients(inH, outH);
    const out = new Uint8ClampedArray(outW * outH * 3);
    for (let yy = 0; yy < outH; yy++) {
      const [ymin, n] = cv.bounds[yy];
      const k = cv.weights[yy];
      for (let xx = 0; xx < outW; xx++) {
        let r = half, g = half, b = half;
        for (let y = 0; y < n; y++) {
          const p = ((ymin + y) * outW + xx) * 3;
          r += tmp[p] * k[y]; g += tmp[p + 1] * k[y]; b += tmp[p + 2] * k[y];
        }
        const o = (yy * outW + xx) * 3;
        out[o] = clip8(r); out[o + 1] = clip8(g); out[o + 2] = clip8(b);
      }
    }
    return out;
  }

  /** RGB bytes (HWC) to a normalised float32 tensor in CHW order. */
  function toTensor(rgb, w, h, mean, std) {
    const plane = w * h;
    const t = new Float32Array(3 * plane);
    for (let i = 0; i < plane; i++) {
      for (let c = 0; c < 3; c++) {
        t[c * plane + i] = (rgb[i * 3 + c] / 255 - mean[c]) / std[c];
      }
    }
    return t;
  }

  /** Labels shown to people: the last folder name, made unique when two classes share it. */
  /** The three published collections; each has its own model folder in the Hugging Face repository. */
  const COLLECTIONS = [
    { id: "ancient-bengal", name: "Ancient Bengal", span: "5th c. BCE – 10th c. CE", dataset: "ancient_bengal" },
    { id: "bengal-sultanate", name: "Bengal Sultanate", span: "c. 1203 – 1576 CE", dataset: "sultanate" },
    { id: "ne-india", name: "North-East India", span: "9th c. – 1947", dataset: "ne_india" },
  ];

  /**
   * The Kaggle notebook URL for a collection. links.kaggle is either one URL for every collection
   * or an object with one URL per collection id; "" or a missing entry means none.
   */
  function kaggleUrl(links, id) {
    const k = links && links.kaggle;
    const u = typeof k === "string" ? k : (k && typeof k === "object" ? k[id] : "");
    return typeof u === "string" && /^https:\/\//.test(u.trim()) ? u.trim() : "";
  }

  /** The collection named in a URL hash such as "#bengal-sultanate", else the first one. */
  function collectionFromHash(hash) {
    const id = String(hash || "").replace(/^#/, "").trim().toLowerCase();
    return COLLECTIONS.find((c) => c.id === id) || COLLECTIONS[0];
  }

  /** Folder names as people read them: "6. Habshi , Sur_and Afghan" -> "Habshi, Sur and Afghan". */
  function cleanName(s) {
    return String(s).replace(/_/g, " ").replace(/^\s*\d+\.\s+/, "").replace(/\s+,/g, ",").replace(/\s{2,}/g, " ").trim();
  }

  function groupsOf(meta) {
    return meta.groups || meta.classes.map((c) => (c.includes("/") ? c.split("/")[0] : "all"));
  }

  function displayLabels(meta) {
    const names = (meta.display_names || meta.classes.map((c) => c.split("/").pop())).map(cleanName);
    const groups = groupsOf(meta);
    const counts = {};
    names.forEach((n) => (counts[n] = (counts[n] || 0) + 1));
    return names.map((n, i) => (counts[n] > 1 ? `${n} (${cleanName(groups[i])})` : n));
  }

  /** The folders above a class, for a sub-line: "Samatata/Type 1 - Kushan copies/SAM1D" -> "Samatata › Type 1 - Kushan copies". */
  function classPath(label) {
    return String(label).split("/").slice(0, -1).map(cleanName).join(" › ");
  }

  function topK(probs, k) {
    return Array.from(probs, (p, i) => [i, p]).sort((a, b) => b[1] - a[1]).slice(0, k);
  }

  function groupProbabilities(probs, groups) {
    const out = {};
    groups.forEach((g, i) => {
      const key = cleanName(g);
      out[key] = (out[key] || 0) + probs[i];
    });
    return Object.entries(out).sort((a, b) => b[1] - a[1]);
  }

  /**
   * What to tell the visitor. The tradition, region or period is read first: coins of one group look alike, and the
   * exact type or ruler depends on small inscription details, so the type is "confident" only when it really is.
   * p1/label: the top type; pg/group: the top group (optional).
   */
  function confidenceNote(p1, label, pg, group) {
    const pct = (p) => Math.round(p * 100);
    if (p1 >= 0.8) return { level: "high", text: `Confident: ${label} (${pct(p1)}%).` };
    if (group && pg >= 0.8) {
      return p1 >= 0.5
        ? { level: "medium", text: `${group} (${pct(pg)}%), probably ${label} (${pct(p1)}%). Check the inscription against the runners-up.` }
        : { level: "medium", text: `${group} (${pct(pg)}%). The exact type is uncertain: compare the inscription with the candidates below.` };
    }
    if (p1 >= 0.5) return { level: "medium", text: `Probably ${label} (${pct(p1)}%); check the runners-up.` };
    return {
      level: "low",
      text: "Low confidence. The coin may be worn, photographed unlike the training images, or of a type the model was not trained on.",
    };
  }

  /** Problems with a labels.json file, or [] when it can be used. */
  function validateMeta(meta) {
    const problems = [];
    if (!meta || typeof meta !== "object") return ["labels.json is not a JSON object"];
    if (!Array.isArray(meta.classes) || meta.classes.length < 2) problems.push("labels.json has no class list");
    const inp = meta.input || {};
    if (!(inp.size > 0)) problems.push("labels.json has no input size");
    if (!Array.isArray(inp.mean) || inp.mean.length !== 3) problems.push("labels.json has no mean");
    if (!Array.isArray(inp.std) || inp.std.length !== 3) problems.push("labels.json has no std");
    if (meta.groups && meta.groups.length !== (meta.classes || []).length) problems.push("groups and classes differ in length");
    return problems;
  }

  return { coefficients, resizeBicubicRGB, toTensor, COLLECTIONS, collectionFromHash, kaggleUrl, cleanName, groupsOf, displayLabels, classPath,
    topK, groupProbabilities, confidenceNote, validateMeta };
});
