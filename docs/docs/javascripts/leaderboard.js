// Leaderboard of docs/docs/guide/leaderboard.md, from the data files written by
// scripts/leaderboard/build_leaderboard.py (docs/docs/assets/leaderboard/). Every
// `.pm-ladder` element is filled once per page; with the instant navigation of the site, pages
// are swapped without reloading this script, so it re-runs on each page (document$).
(function () {
  "use strict";

  const SCRIPT = document.currentScript && document.currentScript.src;
  const BASE = new URL("../assets/leaderboard/", SCRIPT || window.location.href);
  let dataPromise = null;
  let configsPromise = null;

  const fetchJSON = (name) =>
    fetch(new URL(name, BASE)).then((r) => {
      if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
      return r.json();
    });
  const getData = () => (dataPromise = dataPromise || fetchJSON("leaderboard.json"));
  const getConfigs = () =>
    (configsPromise = configsPromise || fetchJSON("configs.json").catch((e) => {
      configsPromise = null;
      throw e;
    }));

  // ------------------------------------------------------------------ helpers

  function h(tag, attrs, ...children) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "text") el.textContent = v;
      else if (k === "html") el.innerHTML = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else if (k === "style" && typeof v === "object") {
        for (const [p, x] of Object.entries(v)) {
          if (p.startsWith("--")) el.style.setProperty(p, x);
          else el.style[p] = x;
        }
      }
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat()) {
      if (c === null || c === undefined || c === false) continue;
      el.appendChild(typeof c === "string" || typeof c === "number" ? document.createTextNode(String(c)) : c);
    }
    return el;
  }

  const isNum = (v) => typeof v === "number" && isFinite(v);
  const f3 = (v) => (isNum(v) ? v.toFixed(3) : "–");
  const f2 = (v) => (isNum(v) ? v.toFixed(2) : "–");
  const signed = (v) => (isNum(v) ? (v > 0 ? "+" : v < 0 ? "−" : "±") + Math.abs(v).toFixed(3) : "–");
  function fmtHp(v) {
    if (!isNum(v)) return v === null || v === undefined ? "–" : String(v);
    if (Number.isInteger(v)) return String(v);
    if (Math.abs(v) < 0.01) return v.toExponential().replace("e-", "e−").replace(/\.0+e/, "e");
    return String(v);
  }
  const fmtInt = (v) => (isNum(v) ? Math.round(v).toLocaleString("en-US") : "–");
  const fmtMin = (v) => (isNum(v) ? (v >= 60 ? `${Math.floor(v / 60)} h ${String(Math.round(v % 60)).padStart(2, "0")}` : `${v.toFixed(1)} min`) : "–");
  const pct = (v) => (isNum(v) ? `${Math.round(v * 100)}%` : "–");

  // Two-line header of a dataset column: CADETS / E3
  function dsLabel(d) {
    const i = d.lastIndexOf("_");
    return h("span", { class: "pm-lb-dslabel", title: d },
      h("span", { text: i > 0 ? d.slice(0, i) : d }), i > 0 ? h("small", { text: d.slice(i + 1) }) : null);
  }

  const ICON = {
    copy: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>',
    check: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 6 9 17l-5-5"/></svg>',
    close: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M18 6 6 18M6 6l12 12"/></svg>',
    chevron: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m9 18 6-6-6-6"/></svg>',
    sort: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m7 15 5 5 5-5M7 9l5-5 5 5"/></svg>',
    down: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>',
    up: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m18 15-6-6-6 6"/></svg>',
    arrow: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg>',
    chip: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 1v4M15 1v4M9 19v4M15 19v4M1 9h4M1 15h4M19 9h4M19 15h4"/></svg>',
    tag: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20.6 13.4 13.4 20.6a2 2 0 0 1-2.8 0L2 12V2h10l8.6 8.6a2 2 0 0 1 0 2.8z"/><circle cx="7" cy="7" r="1.5"/></svg>',
    commit: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="3.5"/><path d="M2 12h6.5M15.5 12H22"/></svg>',
    flame: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2s5 5 5 10a5 5 0 0 1-10 0c0-2 1-3.5 2-4.5 0 2 1 3 2 3 0-3 1-6 1-8.5z"/></svg>',
    graph: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="5" cy="6" r="2.5"/><circle cx="19" cy="6" r="2.5"/><circle cx="12" cy="18" r="2.5"/><path d="M7 7.5l3.5 8.5M17 7.5 13.5 16M7.5 6h9"/></svg>',
    calendar: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/></svg>',
    clock: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
  };
  const icon = (name, cls) => h("span", { class: `pm-lb-icon ${cls || ""}`, html: ICON[name] });

  async function copyText(text, btn) {
    try {
      await navigator.clipboard.writeText(text);
    } catch (e) {
      const ta = h("textarea", { style: { position: "fixed", opacity: "0" } });
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    if (btn) {
      btn.classList.add("is-done");
      btn.innerHTML = ICON.check + "<span>Copied</span>";
      setTimeout(() => {
        btn.classList.remove("is-done");
        btn.innerHTML = ICON.copy + "<span>Copy</span>";
      }, 1600);
    }
  }
  const copyButton = (getText, label) =>
    h("button", {
      type: "button", class: "pm-lb-copy", title: label || "Copy to clipboard",
      "aria-label": label || "Copy to clipboard", html: ICON.copy + "<span>Copy</span>",
      onclick: (e) => { e.stopPropagation(); copyText(getText(), e.currentTarget); },
    });

  // Minimal YAML highlighting (keys, scalars, comments), with the code colors of the theme
  function highlightYaml(text) {
    const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    const scalar = (v) => {
      const t = v.trim();
      if (!t) return esc(v);
      let cls = "s";
      if (/^(true|false|null|~)$/.test(t)) cls = "kc";
      else if (/^[-+]?(\d[\d_]*)?(\.\d+)?([eE][-+]?\d+)?$/.test(t) && /\d/.test(t)) cls = "m";
      else if (/^\{\}$|^\[\]$/.test(t)) cls = "p";
      return v.replace(t, `<span class="${cls}">${esc(t)}</span>`);
    };
    return text.split("\n").map((line) => {
      if (/^\s*#/.test(line)) return `<span class="c1">${esc(line)}</span>`;
      const m = line.match(/^(\s*)(- )?([^:#]+?):(\s|$)(.*)$/);
      if (m) return `${m[1]}${m[2] ? '<span class="p">- </span>' : ""}<span class="nt">${esc(m[3])}</span><span class="p">:</span>${m[4]}${scalar(m[5])}`;
      const l = line.match(/^(\s*)- (.*)$/);
      if (l) return `${l[1]}<span class="p">- </span>${scalar(l[2])}`;
      return esc(line);
    }).join("\n");
  }

  function codeBlock(text, { yaml = false, lang = "shell", wrap = false } = {}) {
    const code = h("code", {});
    if (yaml) code.innerHTML = highlightYaml(text);
    else code.textContent = text;
    return h("div", { class: `pm-lb-code${wrap ? " pm-lb-code--wrap" : ""}`, "data-lang": lang },
      h("pre", {}, code), copyButton(() => text));
  }

  // ------------------------------------------------------------------ model

  function buildModel(data) {
    const systems = data.systems.filter((s) => !s.excluded);
    const bySys = {};
    for (const s of systems) bySys[s.id] = { ...s, cells: {} };
    for (const e of Object.values(data.entries)) {
      if (bySys[e.system]) bySys[e.system].cells[e.dataset] = e;
    }
    const rows = Object.values(bySys);
    const others = (data.other_datasets || []).filter((d) => !data.datasets.includes(d));
    const isDone = (r, d) => r.cells[d] && r.cells[d].status === "done";
    for (const r of rows) {
      r.done = data.datasets.filter((d) => isDone(r, d));
      r.otherDone = others.filter((d) => isDone(r, d));
      r.running = data.datasets.filter((d) => r.cells[d] && r.cells[d].status === "running").length;
      r.failed = data.datasets.filter((d) => r.cells[d] && r.cells[d].status === "failed").length;
    }
    // Progress of the sweeps of the ranked datasets only
    const ranked = Object.values(data.entries).filter((e) => data.datasets.includes(e.dataset) && bySys[e.system]);
    return {
      data, datasets: data.datasets, others,
      total: ranked.length,
      finished: ranked.filter((e) => e.status === "done" || e.status === "failed").length,
      running: ranked.filter((e) => e.status === "running").length,
      ranked: rows.filter((r) => r.done.length > 0),
      waiting: rows.filter((r) => r.done.length === 0),
      excluded: data.systems.filter((s) => s.excluded),
    };
  }

  const MODES = {
    tuned: { label: "Tuned", value: (e) => e.best_metrics.adp_score, title: "adp_score of the best config of each sweep" },
    default: { label: "Default config", value: (e) => (e.default_metrics ? e.default_metrics.adp_score : null), title: "adp_score of the default config of each system" },
    gain: { label: "Gain", value: (e) => (e.tuned ? e.gain : null), title: "adp_score gained by tuning (best − default); Velox + SPIDER is not tuned" },
  };

  function cellValue(row, ds, mode) {
    const e = row.cells[ds];
    if (!e || e.status !== "done") return null;
    const v = MODES[mode].value(e);
    return isNum(v) ? v : null;
  }

  function rowMean(row, mode) {
    const vals = row.done.map((d) => cellValue(row, d, mode)).filter(isNum);
    return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
  }

  // Ranking: systems with all datasets first, by mean; then the others, by their mean over the
  // datasets they have (provisional). Ties: more datasets, then name.
  function ladder(model, mode, family) {
    const n = model.datasets.length;
    const rows = model.ranked.filter((r) => family === "all" || r.family === family)
      .map((r) => ({ row: r, mean: rowMean(r, mode), complete: r.done.length === n }));
    const cmp = (a, b) => (b.mean ?? -Infinity) - (a.mean ?? -Infinity) || b.row.done.length - a.row.done.length || a.row.name.localeCompare(b.row.name);
    const complete = rows.filter((x) => x.complete).sort(cmp);
    const partial = rows.filter((x) => !x.complete).sort(cmp);
    complete.forEach((x, i) => (x.rank = i + 1));
    partial.forEach((x, i) => (x.rank = complete.length + i + 1));
    return { complete, partial };
  }

  // Rank of each system on each dataset (1 = best), for the medals of the cells
  function datasetRanks(rows, model, mode) {
    const out = {};
    for (const d of model.datasets) {
      const vals = rows.map((x) => [x.row.id, cellValue(x.row, d, mode)]).filter(([, v]) => isNum(v));
      vals.sort((a, b) => b[1] - a[1]);
      out[d] = {};
      let rank = 0, prev = null;
      vals.forEach(([id, v], i) => {
        if (prev === null || v < prev - 1e-12) rank = i + 1;
        prev = v;
        out[d][id] = { rank, of: vals.length };
      });
    }
    return out;
  }

  // ------------------------------------------------------------------ tooltip

  let tip = null;
  function showTip(text, x, y) {
    if (!tip) {
      tip = h("div", { class: "pm-lb-tooltip", role: "tooltip" });
      document.body.appendChild(tip);
    }
    const [head, ...rest] = text.split("\n");
    tip.replaceChildren(h("strong", { text: head }), ...rest.map((l) => h("div", { text: l })));
    tip.style.display = "block";
    moveTip(x, y);
  }
  function moveTip(x, y) {
    if (!tip) return;
    const pad = 14, w = tip.offsetWidth, ht = tip.offsetHeight;
    const left = x + pad + w > window.innerWidth ? x - pad - w : x + pad;
    const top = y + pad + ht > window.innerHeight ? y - pad - ht : y + pad;
    tip.style.left = `${Math.max(4, left)}px`;
    tip.style.top = `${Math.max(4, top)}px`;
  }
  const hideTip = () => tip && (tip.style.display = "none");
  document.addEventListener("pointerover", (e) => {
    const t = e.target.closest && e.target.closest(".pm-ladder [data-tip]");
    if (t && e.pointerType !== "touch") showTip(t.getAttribute("data-tip"), e.clientX, e.clientY);
    else hideTip();
  });
  document.addEventListener("pointermove", (e) => tip && tip.style.display === "block" && moveTip(e.clientX, e.clientY));
  document.addEventListener("scroll", hideTip, { passive: true, capture: true });

  // ------------------------------------------------------------------ widget

  function render(root, model) {
    const state = { mode: "tuned", family: "all", sort: { key: "rank", dir: 1 } };
    const meta = model.data.meta;
    root.replaceChildren();

    // Header strip: what produced the numbers
    const commitUrl = meta.repo && meta.commit ? `${meta.repo}/commit/${meta.commit}` : null;
    const metaItem = (ic, label, value, href) =>
      h("div", { class: "pm-lb-meta__item" }, icon(ic),
        h("span", { class: "pm-lb-meta__label", text: label }),
        href ? h("a", { href, class: "pm-lb-meta__value", text: value, target: "_blank", rel: "noopener" })
          : h("span", { class: "pm-lb-meta__value", text: value }));
    const progress = model.total ? model.finished / model.total : 0;
    root.appendChild(h("div", { class: "pm-lb-meta" },
      metaItem("tag", "PIDSMaker", meta.pidsmaker || "–"),
      metaItem("commit", "Commit", meta.commit || "–", commitUrl),
      metaItem("flame", "PyTorch", [meta.torch, meta.cuda && `CUDA ${meta.cuda}`].filter(Boolean).join(" · ") || "–"),
      metaItem("graph", "PyG", meta.pyg || "–"),
      metaItem("chip", "GPU", meta.gpu || "–"),
      metaItem("calendar", "Results", meta.last_result || meta.generated || "–"),
      h("div", { class: "pm-lb-meta__progress", "data-tip": `Sweeps\n${model.finished} of ${model.total} finished\n${model.running} running` },
        h("span", { class: "pm-lb-meta__label", text: "Sweeps" }),
        h("span", { class: "pm-lb-meta__value", text: `${model.finished}/${model.total}` }),
        h("span", { class: "pm-lb-meta__bar" }, h("span", { style: { width: `${(progress * 100).toFixed(1)}%` } })))));

    // Controls
    const seg = (name, options, get, set) => h("div", { class: "pm-lb-seg", role: "radiogroup", "aria-label": name },
      options.map(([value, label, title]) => h("button", {
        type: "button", role: "radio", class: "pm-lb-seg__btn", "data-value": value, title,
        "aria-checked": String(get() === value),
        onclick: (e) => {
          set(value);
          e.currentTarget.parentElement.querySelectorAll("button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.value === value)));
          draw();
        },
      }, label)));
    const families = new Set(model.ranked.map((r) => r.family));
    const legend = h("div", { class: "pm-lb-legend", "aria-hidden": "true" });
    root.appendChild(h("div", { class: "pm-lb-controls" },
      seg("Scores", Object.entries(MODES).map(([k, m]) => [k, m.label, m.title]), () => state.mode, (v) => (state.mode = v)),
      families.size > 1 ? seg("Family", [["all", "All"], ["prov", "Provenance"], ["net", "Network"]], () => state.family, (v) => (state.family = v)) : null,
      legend));

    const scroller = h("div", { class: "pm-lb-scroll" });
    const caption = h("p", { class: "pm-lb-caption" });
    const after = h("div", { class: "pm-lb-after" });
    const otherBox = h("div", {});
    root.append(scroller, caption, after, otherBox);
    let otherOpen = false;

    // Datasets swept but not ranked: a collapsed table of their own, without ranks or means
    function drawOthers(mode) {
      otherBox.replaceChildren();
      const rows = model.ranked.concat(model.waiting)
        .filter((r) => r.otherDone.length && (state.family === "all" || r.family === state.family))
        .sort((a, b) => a.name.localeCompare(b.name));
      if (!model.others.length || !rows.length) return;
      const table = h("table", { class: "pm-lb-table pm-lb-table--other" },
        h("thead", {}, h("tr", {},
          h("th", { scope: "col", class: "pm-lb-col-sys" }, h("span", { class: "pm-lb-sort pm-lb-sort--static", text: "System" })),
          model.others.map((d) => h("th", { scope: "col", class: "pm-lb-col-ds" }, h("span", { class: "pm-lb-sort pm-lb-sort--static" }, dsLabel(d)))))),
        h("tbody", {}, rows.map((r) => {
          const open = () => openDetail(root, model, r, state.mode, r.done[0] || r.otherDone[0]);
          return h("tr", { class: "pm-lb-row", tabindex: "0", "aria-label": `${r.name}, open details`, onclick: open,
            onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } } },
            h("th", { scope: "row", class: "pm-lb-col-sys" }, h("span", { class: "pm-lb-sys" },
              h("span", { class: `pm-lb-fam pm-lb-fam--${r.family}` }), h("span", { class: "pm-lb-sys__name", text: r.name }),
              icon("chevron", "pm-lb-sys__chev"))),
            model.others.map((d) => dsCell(r, d, mode, null)));
        })));
      const det = h("details", { class: "pm-lb-other", ontoggle: (e) => (otherOpen = e.currentTarget.open) },
        h("summary", {}, h("strong", { text: "Other datasets" }),
          h("span", { class: "pm-lb-badge", text: "not ranked" }),
          h("span", { class: "pm-lb-other__sub", text: `${model.others.join(", ")}: results of the sweeps so far, outside the ranking and its mean` })),
        h("div", { class: "pm-lb-scroll" }, table));
      if (otherOpen) det.open = true;
      otherBox.appendChild(det);
    }

    // Awaiting and excluded systems
    function drawAfter() {
      after.replaceChildren();
      const waiting = model.waiting.filter((r) => state.family === "all" || r.family === state.family);
      if (waiting.length) {
        after.appendChild(h("div", { class: "pm-lb-after__group" },
          h("span", { class: "pm-lb-after__label", text: "Awaiting results" }),
          waiting.map((r) => h("span", {
            class: `pm-lb-pill pm-lb-pill--${r.running ? "running" : "queued"}`,
            "data-tip": `${r.name}\n${r.running ? `${r.running} dataset${r.running > 1 ? "s" : ""} running` : "queued"}${r.failed ? `\n${r.failed} failed` : ""}`,
          }, r.running ? h("span", { class: "pm-lb-pulse" }) : null, r.name))));
      }
      if (model.excluded.length) {
        after.appendChild(h("div", { class: "pm-lb-after__group" },
          h("span", { class: "pm-lb-after__label", text: "Not ranked" }),
          model.excluded.map((s) => h("span", { class: "pm-lb-pill pm-lb-pill--excluded", "data-tip": `${s.name}\n${s.excluded}` }, s.name, h("small", { text: s.excluded })))));
      }
    }

    function heatStyle(v, mode) {
      if (!isNum(v)) return null;
      const t = mode === "gain" ? Math.min(1, Math.max(0, v / 0.5)) : Math.min(1, Math.max(0, v));
      return { "--t": t.toFixed(3) };
    }

    function draw() {
      hideTip();
      const mode = state.mode;
      const { complete, partial } = ladder(model, mode, state.family);
      const all = complete.concat(partial);
      const dsRanks = datasetRanks(all, model, mode);
      legend.replaceChildren(
        h("span", { text: mode === "gain" ? "+0" : "0" }),
        h("span", { class: `pm-lb-legend__ramp pm-lb-legend__ramp--${mode === "gain" ? "gain" : "score"}` }),
        h("span", { text: mode === "gain" ? "+0.5" : "1" }),
        h("span", { class: "pm-lb-legend__name", text: mode === "gain" ? "adp gain" : "adp_score" }));

      // Sorting
      let ordered, grouped = state.sort.key === "rank";
      if (grouped) ordered = state.sort.dir === 1 ? all : all.slice().reverse();
      else {
        const key = state.sort.key;
        const val = (x) => (key === "mean" ? x.mean : key === "name" ? null : cellValue(x.row, key, mode));
        ordered = all.slice().sort((a, b) => {
          if (key === "name") return state.sort.dir * a.row.name.localeCompare(b.row.name);
          const va = val(a), vb = val(b);
          if (!isNum(va) && !isNum(vb)) return a.rank - b.rank;
          if (!isNum(va)) return 1;
          if (!isNum(vb)) return -1;
          return state.sort.dir * (vb - va) || a.rank - b.rank;
        });
      }

      const th = (key, label, cls, title) => {
        const active = state.sort.key === key;
        const dirAttr = active ? (state.sort.dir === 1 ? (key === "name" ? "ascending" : "descending") : (key === "name" ? "descending" : "ascending")) : "none";
        return h("th", { scope: "col", class: `${cls || ""}${active ? " is-sorted" : ""}`, "aria-sort": dirAttr },
          h("button", {
            type: "button", class: "pm-lb-sort", title: title || `Sort by ${typeof label === "string" ? label : key}`,
            onclick: () => {
              state.sort = active ? { key, dir: -state.sort.dir } : { key, dir: 1 };
              draw();
            },
          }, typeof label === "string" ? h("span", { text: label }) : label, icon(active ? (state.sort.dir === 1 ? "down" : "up") : "sort", "pm-lb-sort__icon")));
      };

      const table = h("table", { class: "pm-lb-table" });
      table.appendChild(h("thead", {}, h("tr", {},
        th("rank", "#", "pm-lb-col-rank", "Sort by rank (systems with all datasets first)"),
        th("name", "System", "pm-lb-col-sys"),
        th("mean", "Mean", "pm-lb-col-mean", `Sort by the mean ${mode === "gain" ? "gain" : "adp_score"} over the datasets`),
        model.datasets.map((d) => th(d, dsLabel(d), "pm-lb-col-ds", `Sort by ${d}`)))));
      const tbody = h("tbody", {});
      table.appendChild(tbody);

      const ncol = 3 + model.datasets.length;
      const divider = (text, sub) => h("tr", { class: "pm-lb-divider" }, h("td", { colspan: ncol },
        h("span", { class: "pm-lb-divider__inner" }, h("strong", { text }), sub ? h("span", { text: sub }) : null)));

      if (!all.length) tbody.appendChild(h("tr", {}, h("td", { colspan: ncol, class: "pm-lb-empty", text: "No finished sweep yet." })));
      ordered.forEach((x, i) => {
        if (grouped) {
          const first = state.sort.dir === 1 ? i === 0 : i === 0;
          const boundary = i > 0 && ordered[i - 1].complete !== x.complete;
          if ((first || boundary) && !x.complete && partial.length)
            tbody.appendChild(divider("Incomplete coverage", "provisional order: mean over the datasets finished so far"));
          if ((first || boundary) && x.complete && partial.length)
            tbody.appendChild(divider("All datasets", `ranked by the mean over the ${model.datasets.length} datasets`));
        }
        tbody.appendChild(rowEl(x, mode, dsRanks));
      });
      scroller.replaceChildren(table);

      const n = model.datasets.length;
      caption.replaceChildren(
        h("span", { text: `${MODES[mode].title}. ` }),
        h("span", { text: `Ranked by the mean over the ${n} datasets; systems that do not have all ${n} yet come after, by their mean so far. Click a system for its tuned hyperparameters, configs and commands.` }),
        h("span", { class: "pm-lb-key" },
          mode !== "gain" ? h("span", {}, h("i", { class: "pm-lb-dot pm-lb-dot--1" }), h("i", { class: "pm-lb-dot pm-lb-dot--2" }), h("i", { class: "pm-lb-dot pm-lb-dot--3" }), " top 3 on the dataset") : null,
          mode === "tuned" ? h("span", {}, h("i", { class: "pm-lb-kept" }), " default config kept") : null,
          h("span", {}, h("i", { class: "pm-lb-cover__ring pm-lb-key__ring", style: { "--p": "0.6" } }), " coverage, when incomplete")));
      drawAfter();
      drawOthers(mode);
    }

    function rowEl(x, mode, dsRanks) {
      const r = x.row, n = model.datasets.length;
      const open = () => openDetail(root, model, r, state.mode);
      let rankCell;
      if (x.complete && x.rank <= 3 && mode !== "gain") rankCell = h("span", { class: `pm-lb-medal pm-lb-medal--${x.rank}`, "aria-label": `Rank ${x.rank}`, text: x.rank });
      else rankCell = h("span", { class: `pm-lb-rank${x.complete ? "" : " is-provisional"}`, "data-tip": x.complete ? null : `Provisional\n${r.done.length} of ${n} datasets`, text: x.rank });

      const cover = h("span", {
        class: `pm-lb-cover${r.done.length === n ? " is-full" : ""}`,
        "data-tip": `${r.name}: ${r.done.length} of ${n} datasets${r.running ? `\n${r.running} running` : ""}${r.failed ? `\n${r.failed} failed` : ""}`,
      }, h("span", { class: "pm-lb-cover__ring", style: { "--p": (r.done.length / n).toFixed(3) } }), `${r.done.length}/${n}`);

      const tr = h("tr", {
        class: `pm-lb-row${x.complete ? "" : " is-incomplete"}`, tabindex: "0",
        "aria-label": `${r.name}, open details`,
        onclick: open, onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } },
      },
        h("td", { class: "pm-lb-col-rank" }, rankCell),
        h("th", { scope: "row", class: "pm-lb-col-sys" },
          h("span", { class: "pm-lb-sys" },
            h("span", { class: `pm-lb-fam pm-lb-fam--${r.family}`, title: r.family === "net" ? "Network IDS" : "Provenance IDS" }),
            h("span", { class: "pm-lb-sys__text" },
              h("span", { class: "pm-lb-sys__name", text: r.name }),
              r.done.length < n || !r.tuned ? h("span", { class: "pm-lb-sys__sub" }, r.done.length < n ? cover : null,
                r.tuned ? null : h("span", { class: "pm-lb-badge", "data-tip": "Not tuned\nHyperparameters of the SPIDER paper", text: "untuned" })) : null),
            icon("chevron", "pm-lb-sys__chev"))),
        h("td", { class: "pm-lb-col-mean" },
          h("span", { class: "pm-lb-mean" },
            h("span", { class: "pm-lb-mean__v", text: mode === "gain" ? signed(x.mean) : f3(x.mean) }),
            h("span", { class: `pm-lb-mean__bar pm-lb-mean__bar--${mode === "gain" ? "gain" : "score"}` },
              h("span", { style: { width: `${isNum(x.mean) ? Math.max(0, Math.min(1, mode === "gain" ? x.mean / 0.5 : x.mean)) * 100 : 0}%` } })))),
        model.datasets.map((d) => dsCell(r, d, mode, dsRanks)));
      return tr;
    }

    function dsCell(r, d, mode, dsRanks) {
      const e = r.cells[d];
      if (!e || e.status !== "done") {
        const st = e ? e.status : "none";
        const label = { running: "running", queued: "queued", failed: "failed", none: "–" }[st] || st;
        return h("td", { class: `pm-lb-cell pm-lb-cell--${st}`, "data-tip": `${r.name} · ${d}\n${st === "failed" ? "the sweep finished without any adp_score" : st === "running" ? "sweep running" : st === "queued" ? "sweep queued" : "no sweep"}` },
          st === "running" ? h("span", { class: "pm-lb-pulse" }) : null, h("span", { class: "pm-lb-cell__state", text: label }));
      }
      const v = cellValue(r, d, mode);
      if (mode === "gain" && !e.tuned)
        return h("td", { class: "pm-lb-cell pm-lb-cell--none", "data-tip": `${r.name} · ${d}\nnot tuned: no gain` }, h("span", { class: "pm-lb-cell__state", text: "–" }));
      const rk = dsRanks && dsRanks[d] ? dsRanks[d][r.id] : null;
      const b = e.best_metrics, df = e.default_metrics || {};
      const lines = [
        `${r.name} · ${d}`,
        `adp_score ${f3(b.adp_score)}${e.tuned ? `  (default config ${f3(df.adp_score)}, ${signed(e.gain)})` : "  (SPIDER paper hyperparameters)"}`,
        e.tuned ? (e.default_kept ? "default config kept" : `lr ${fmtHp(e.hp.lr.tuned)} · hid ${fmtHp(e.hp.node_hid_dim.tuned)} · out ${fmtHp(e.hp.node_out_dim.tuned)}`) : `lr ${fmtHp(e.hp.lr.tuned)} · hid ${fmtHp(e.hp.node_hid_dim.tuned)} · out ${fmtHp(e.hp.node_out_dim.tuned)}`,
        `discrimination ${f3(b.discrimination)} · AUC ${f3(b.auc)}`,
        rk ? `rank ${rk.rank} of ${rk.of} on this dataset` : null,
      ].filter(Boolean);
      const medal = rk && rk.rank <= 3 && rk.of > 1 && mode !== "gain" && isNum(v) && v > 0 ? h("span", { class: `pm-lb-dot pm-lb-dot--${rk.rank}`, "aria-label": `rank ${rk.rank} on ${d}` }) : null;
      const kept = mode === "tuned" && e.tuned && e.default_kept ? h("span", { class: "pm-lb-kept", title: "default config kept" }) : null;
      return h("td", { class: `pm-lb-cell pm-lb-heat pm-lb-heat--${mode === "gain" ? "gain" : "score"}${isNum(v) && (mode === "gain" ? v / 0.5 : v) > 0.55 ? " is-hi" : ""}`, style: heatStyle(v, mode), "data-tip": lines.join("\n") },
        h("span", { class: "pm-lb-cell__v", text: isNum(v) ? (mode === "gain" ? signed(v) : f3(v)) : "n/a" }), medal, kept);
    }

    draw();
  }

  // ------------------------------------------------------------------ detail panel

  function openDetail(root, model, row, mode, first) {
    const old = root.querySelector("dialog.pm-lb-dialog");
    if (old) old.remove();
    hideTip();
    const n = model.datasets.length;
    const dsDone = row.done;
    const dsOther = row.otherDone;
    let current = first || dsDone[0] || dsOther[0];

    const dlg = h("dialog", { class: "pm-lb-dialog", "aria-labelledby": "pm-lb-dlg-title" });
    const close = () => dlg.close();
    dlg.addEventListener("close", () => dlg.remove());
    dlg.addEventListener("click", (e) => { if (e.target === dlg) close(); });

    const means = Object.fromEntries(Object.keys(MODES).map((m) => [m, rowMean(row, m)]));
    const { complete, partial } = ladder(model, "tuned", "all");
    const me = complete.concat(partial).find((x) => x.row.id === row.id);

    const head = h("header", { class: "pm-lb-dlg__head" },
      h("div", { class: "pm-lb-dlg__title" },
        h("span", { class: `pm-lb-fam pm-lb-fam--${row.family}` }),
        h("h2", { id: "pm-lb-dlg-title", text: row.name }),
        h("span", { class: `pm-family pm-family--${row.family}`, text: row.family === "net" ? "Network" : "Provenance" }),
        row.tuned ? null : h("span", { class: "pm-lb-badge", text: "untuned" })),
      h("div", { class: "pm-lb-dlg__stats" },
        stat("Rank", me ? `${me.rank}${me.complete ? "" : " (prov.)"}` : "–"),
        stat(row.tuned ? "Mean tuned" : "Mean adp", f3(means.tuned), "is-accent"),
        row.tuned ? stat("Mean default", f3(means.default)) : null,
        row.tuned ? stat("Mean gain", signed(means.gain)) : null,
        stat("Coverage", `${dsDone.length}/${n}`, dsDone.length === n ? "" : "is-warn")),
      h("button", { type: "button", class: "pm-lb-dlg__close", "aria-label": "Close", html: ICON.close, onclick: close }));

    function stat(label, value, cls) {
      return h("div", { class: `pm-lb-stat ${cls || ""}` }, h("span", { class: "pm-lb-stat__v", text: value }), h("span", { class: "pm-lb-stat__l", text: label }));
    }

    // Tuned hyperparameters, per dataset
    const hpKeys = row.tuned ? ["lr", "node_hid_dim", "node_out_dim"] : ["lr", "node_hid_dim", "node_out_dim", "num_epochs"];
    const hpTable = h("table", { class: "pm-lb-hp" });
    hpTable.appendChild(h("thead", {}, h("tr", {},
      h("th", { text: "Dataset" }), hpKeys.map((k) => h("th", { text: k })),
      h("th", { text: row.tuned ? "adp_score: default → tuned" : "adp_score" }),
      row.tuned ? h("th", { text: "Gain" }) : null)));
    const hpBody = h("tbody", {});
    hpTable.appendChild(hpBody);
    const hpRows = {};
    const hpDatasets = model.datasets.concat(dsOther.length ? ["__other__"] : [], dsOther);
    for (const d of hpDatasets) {
      if (d === "__other__") {
        hpBody.appendChild(h("tr", { class: "pm-lb-hp__sep" }, h("td", { colspan: hpKeys.length + (row.tuned ? 3 : 2) },
          h("strong", { text: "Other datasets" }), " · not ranked")));
        continue;
      }
      const e = row.cells[d];
      if (!e || e.status !== "done") {
        hpBody.appendChild(h("tr", { class: "is-missing" }, h("th", { scope: "row", text: d }),
          h("td", { colspan: hpKeys.length + (row.tuned ? 2 : 1), class: "pm-lb-hp__missing", text: e ? e.status : "no sweep" })));
        continue;
      }
      const hpCell = (k) => {
        const p = e.hp[k];
        if (!p) return h("td", { text: "–" });
        const same = String(p.default) === String(p.tuned);
        if (same) return h("td", { class: "pm-lb-hp__same" }, h("span", { text: fmtHp(p.tuned) }));
        return h("td", { class: "pm-lb-hp__changed" },
          h("span", { class: "pm-lb-hp__from", text: fmtHp(p.default) }), icon("arrow", "pm-lb-hp__arrow"),
          h("span", { class: "pm-lb-hp__to", text: fmtHp(p.tuned) }),
          isNum(p.default) && isNum(p.tuned) && p.default ? h("span", { class: "pm-lb-hp__x", text: `×${+(p.tuned / p.default).toPrecision(2)}` }) : null);
      };
      const df = e.default_metrics || {};
      const tr = h("tr", {
        class: "pm-lb-hp__row", tabindex: "0", "data-ds": d, title: `Show ${d} below`,
        onclick: () => select(d), onkeydown: (ev) => { if (ev.key === "Enter") select(d); },
      },
        h("th", { scope: "row" }, h("span", { text: d }),
          row.tuned && e.default_kept ? h("span", { class: "pm-lb-keptchip", text: "default kept" }) : null),
        hpKeys.map(hpCell),
        h("td", { class: "pm-lb-hp__adp" }, row.tuned && !e.default_kept
          ? [h("span", { class: "pm-lb-hp__from", text: f3(df.adp_score) }), icon("arrow", "pm-lb-hp__arrow"), h("strong", { text: f3(e.best_metrics.adp_score) })]
          : h("strong", { text: f3(e.best_metrics.adp_score) })),
        row.tuned ? h("td", { class: `pm-lb-hp__gain${e.gain > 0 ? " is-up" : ""}`, text: signed(e.gain) }) : null);
      hpRows[d] = tr;
      hpBody.appendChild(tr);
    }

    const hpNote = row.tuned
      ? "Search: lr ×0.1, ×1 and ×10 of the default, then node_hid_dim ×0.5 and ×2 at the best lr (node_out_dim follows when it equals node_hid_dim by default). Struck-through values are the defaults; “default kept” marks the datasets where no config beat the default."
      : "Not tuned: one run per dataset with the hyperparameters of the SPIDER paper. The arrows compare them with the defaults of config/pretrained/pretrained_velox.yml.";

    // Per-dataset panel
    const tabs = h("div", { class: "pm-lb-tabs", role: "tablist", "aria-label": "Dataset" },
      dsDone.map((d) => h("button", { type: "button", role: "tab", class: "pm-lb-tab", "data-ds": d, onclick: () => select(d) }, d)),
      dsOther.length ? h("span", { class: "pm-lb-tabs__sep", text: "not ranked" }) : null,
      dsOther.map((d) => h("button", { type: "button", role: "tab", class: "pm-lb-tab is-other", "data-ds": d, title: "Not part of the ranking", onclick: () => select(d) }, d)));
    const panel = h("div", { class: "pm-lb-panel", role: "tabpanel" });

    function select(d) {
      current = d;
      tabs.querySelectorAll(".pm-lb-tab").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.ds === d)));
      Object.entries(hpRows).forEach(([k, tr]) => tr.classList.toggle("is-current", k === d));
      drawPanel();
      const t = tabs.querySelector(`[data-ds="${d}"]`);
      if (t && t.scrollIntoView) t.scrollIntoView({ block: "nearest", inline: "nearest" });
    }

    function drawPanel() {
      const e = row.cells[current];
      if (!e) { panel.replaceChildren(h("p", { text: "No finished sweep." })); return; }
      const b = e.best_metrics, df = e.default_metrics || {};
      const tile = (label, key, fmt, opts = {}) => h("div", { class: `pm-lb-tile${opts.big ? " pm-lb-tile--big" : ""}` },
        h("span", { class: "pm-lb-tile__l", text: label }),
        h("span", { class: "pm-lb-tile__v", text: fmt(b[key]) }),
        e.tuned && !e.default_kept ? h("span", { class: "pm-lb-tile__d", text: `default ${fmt(df[key])}` }) : h("span", { class: "pm-lb-tile__d", text: opts.note || " " }));
      const tiles = h("div", { class: "pm-lb-tiles" },
        tile("adp_score", "adp_score", f3, { big: true }),
        tile("Discrimination", "discrimination", f3),
        tile("AUC", "auc", f3),
        tile("AP", "ap", f3),
        tile("MCC", "mcc", f3),
        tile("Attacks detected", "percent_detected_attacks", pct),
        tile("TP / FP", "tp", () => `${fmtInt(b.tp)} / ${fmtInt(b.fp)}`),
        tile("Best epoch", "epoch", (v) => (isNum(v) ? String(v) : "–")),
        tile("Wall time", "wall_min", fmtMin, { note: e.tuned ? "of this config" : "of the run" }));

      // Configs tried
      const cfgTable = h("table", { class: "pm-lb-cfgs" },
        h("thead", {}, h("tr", {}, ["Config", "lr", "hid", "out", "adp_score", "discrim.", "AUC", "epoch", "wall"].map((t) => h("th", { text: t })))),
        h("tbody", {}, e.configs.map((c, i) => {
          const isBest = c.name === e.best, isDef = c.name === e.default;
          const failed = !c.ok || c.returncode !== 0 || c.timed_out;
          return h("tr", { class: `${isBest ? "is-best" : ""}${failed ? " is-failed" : ""}` },
            h("td", {}, h("code", { text: c.name }),
              isBest ? h("span", { class: "pm-lb-tag pm-lb-tag--best", text: "best" }) : null,
              isDef && e.tuned ? h("span", { class: "pm-lb-tag", text: "default" }) : null,
              failed ? h("span", { class: "pm-lb-tag pm-lb-tag--fail", text: c.timed_out ? "timed out" : `failed (${c.returncode})` }) : null,
              e.tuned ? h("span", { class: "pm-lb-stage", text: i < 3 ? "lr" : "width" }) : null),
            h("td", { text: fmtHp(c.lr) }), h("td", { text: fmtHp(c.node_hid_dim) }),
            h("td", { text: c.node_out_dim === null || c.node_out_dim === undefined ? fmtHp(e.hp.node_out_dim.default) : fmtHp(c.node_out_dim) }),
            h("td", { class: "pm-lb-num" }, h("strong", { text: f3(c.adp_score) })),
            h("td", { class: "pm-lb-num", text: f3(c.discrimination) }), h("td", { class: "pm-lb-num", text: f3(c.auc) }),
            h("td", { class: "pm-lb-num", text: isNum(c.epoch) ? String(c.epoch) : "–" }),
            h("td", { class: "pm-lb-num", text: fmtMin(c.wall_min) }));
        })));

      const spider = !row.tuned;
      const repro = h("div", { class: "pm-lb-repro" },
        h("h4", { text: "Reproduce" }),
        h("p", { class: "pm-lb-hint", html: spider
          ? "Loads <code>config/tuned_baselines/" + current.toLowerCase() + "/tuned_pretrained_velox.yml</code>. The weights folder is machine-specific: replace <code>&lt;weights dir&gt;</code> with the folder of the <a href=\"" + new URL("../../features/pretrained_encoders/#pretrained-weights", BASE).href + "\">SPIDER weights</a>."
          : "<code>--tuned</code> loads <code>config/tuned_baselines/" + current.toLowerCase() + "/tuned_" + e.model + ".yml</code>, which holds the hyperparameters below." }),
        codeBlock(e.cmd),
        h("p", { class: "pm-lb-hint", text: "Same run, with the overrides spelled out:" }),
        codeBlock(e.cmd_explicit, { wrap: true }));

      const cfgBox = h("div", { class: "pm-lb-yaml" });
      const tunedBox = h("div", { class: "pm-lb-yaml" });
      const loading = () => h("div", { class: "pm-lb-skeleton" }, h("span"), h("span"), h("span"));
      cfgBox.appendChild(loading());
      getConfigs().then((cfgs) => {
        if (current !== e.dataset) return;
        const c = cfgs[`${row.id}/${e.dataset}`];
        tunedBox.replaceChildren();
        cfgBox.replaceChildren();
        if (!c) { cfgBox.appendChild(h("p", { text: "Config not available." })); return; }
        if (c.tuned_file) tunedBox.append(h("h4", {}, "Tuned file ", h("code", { text: c.tuned_path })), codeBlock(c.tuned_file, { yaml: true, lang: "yaml" }));
        cfgBox.append(
          h("h4", { text: "Resolved config of the best run" }),
          h("p", { class: "pm-lb-hint", text: `${current} · ${e.best}. Resolved with PIDSMaker's config code from the run's arguments; the arguments of the methods the run does not use, and groups left unset, are omitted.` }),
          codeBlock(c.effective, { yaml: true, lang: "yaml" }));
      }).catch(() => { cfgBox.replaceChildren(h("p", { class: "pm-lb-hint", text: "The configs could not be loaded." })); });

      panel.replaceChildren(
        h("div", { class: "pm-lb-panel__head" },
          h("h3", { text: current }),
          model.datasets.includes(current) ? null : h("span", { class: "pm-lb-badge", text: "not ranked" }),
          h("span", { class: "pm-lb-hint", text: `${e.tuned ? (e.default_kept ? "Default config kept" : `Best config ${e.best}`) : "SPIDER paper hyperparameters"} · ${e.machine || ""}`.replace(/ · $/, "") })),
        tiles,
        e.tuned ? h("p", { class: "pm-lb-hint", text: "Wall time of one config: the first config of a sweep also builds the graphs and features, which the next ones reuse." }) : null,
        repro,
        h("h4", { text: e.tuned ? `Configs tried (${e.configs.length})` : "Run" }),
        h("div", { class: "pm-lb-scroll pm-lb-scroll--inner" }, cfgTable),
        tunedBox,
        cfgBox);
    }

    dlg.append(head, h("div", { class: "pm-lb-dlg__body" },
      h("section", { class: "pm-lb-hpbox" },
        h("h3", { text: row.tuned ? "Tuned hyperparameters" : "Hyperparameters (SPIDER paper)" }),
        h("div", { class: "pm-lb-scroll pm-lb-scroll--inner" }, hpTable),
        h("p", { class: "pm-lb-hint", text: hpNote })),
      dsDone.length || dsOther.length ? h("section", { class: "pm-lb-dsbox" }, tabs, panel) : null));
    root.appendChild(dlg);
    if (typeof dlg.showModal === "function") dlg.showModal();
    else dlg.setAttribute("open", "");
    if (current) select(current);
    dlg.querySelector(".pm-lb-dlg__close").focus({ preventScroll: true });
  }

  // ------------------------------------------------------------------ init

  function init() {
    document.querySelectorAll(".pm-ladder:not([data-ready])").forEach((root) => {
      root.setAttribute("data-ready", "");
      getData().then((data) => render(root, buildModel(data))).catch((err) => {
        root.replaceChildren(h("p", { class: "pm-lb-error", text: `The leaderboard could not be loaded (${err.message}).` }));
        dataPromise = null;
      });
    });
  }

  if (window.document$ && typeof window.document$.subscribe === "function") window.document$.subscribe(init);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
