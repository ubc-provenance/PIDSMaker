// Leaderboard of docs/docs/guide/leaderboard.md, from the data files written by
// `pidsmaker benchmark leaderboard` (or scripts/leaderboard/build_leaderboard.py) into
// docs/docs/assets/leaderboard/: one folder per version of the leaderboard (v1/, v2/, ...),
// listed in versions.json; the latest is shown unless the URL asks for another (?version=v1).
// Every `.pm-ladder` element is filled once per page; with the instant navigation of the site,
// pages are swapped without reloading this script, so it re-runs on each page (document$).
(function () {
  "use strict";

  const SCRIPT = document.currentScript && document.currentScript.src;
  const BASE = new URL("../assets/leaderboard/", SCRIPT || window.location.href);
  let DATA_BASE = BASE; // folder of the data of the version shown
  const cache = {};

  const fetchJSON = (name, base = DATA_BASE) =>
    fetch(new URL(name, base)).then((r) => {
      if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
      return r.json();
    });
  const cached = (name, base = DATA_BASE) => {
    const key = new URL(name, base).href;
    return (cache[key] = cache[key] || fetchJSON(name, base).catch((e) => {
      delete cache[key];
      throw e;
    }));
  };
  // The index of the versions; null for the data of an unversioned leaderboard
  const getVersions = () => cached("versions.json", BASE).catch(() => null);
  const getData = () => cached("leaderboard.json");
  const getConfigs = () => cached("configs.json");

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

  // Two-line header of a dataset column: CADETS / E3. In the narrow columns of the mean ladder,
  // CLEARSCOPE is written CLEARS (the tooltip of the column gives the full name).
  const ABBR = { CLEARSCOPE: "CLEARS" };
  function dsLabel(d, abbreviate) {
    const i = d.lastIndexOf("_");
    const name = i > 0 ? d.slice(0, i) : d;
    return h("span", { class: "pm-lb-dslabel" },
      h("span", { text: (abbreviate && ABBR[name]) || name }), i > 0 ? h("small", { text: d.slice(i + 1) }) : null);
  }

  // Collection of a dataset, for the group labels above the dataset columns
  const dsGroup = (d) => (/^optc/i.test(d) ? "DARPA OpTC" : /^atlas/i.test(d) ? "ATLASv2" : /_E[0-9]$/.test(d) ? "DARPA TC" : "Other");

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
    const rows = data.systems.map((s) => ({ ...s, cells: {} }));
    const bySys = Object.fromEntries(rows.map((r) => [r.id, r]));
    for (const e of Object.values(data.entries)) {
      if (bySys[e.system]) bySys[e.system].cells[e.dataset] = e;
    }
    const isDone = (r, d) => r.cells[d] && r.cells[d].status === "done";
    for (const r of rows) {
      r.done = data.datasets.filter((d) => isDone(r, d));
    }
    const entries = Object.values(data.entries);
    return {
      data, datasets: data.datasets, rows,
      total: entries.length,
      finished: entries.filter((e) => ["done", "failed", "no_adp"].includes(e.status)).length,
      running: entries.filter((e) => e.status === "running").length,
      noAdp: rows.filter((r) => r.no_adp),
    };
  }

  const MODES = {
    tuned: { label: "Tuned", metrics: (e) => e.best_metrics, title: "Best config of each sweep" },
    default: { label: "Default config", metrics: (e) => e.default_metrics, title: "Default config of each system (no selection on test labels)" },
  };

  // Metric that ranks the systems: the `rank_metric` of the data (adp_score by default), and the
  // "Rank by" menu of the page. Ties are broken by discrimination (by adp_score when ranking by
  // discrimination).
  let RANK = "adp_score";
  const TIEBREAK = () => (RANK === "discrimination" ? "adp_score" : "discrimination");
  const METRIC_LABELS = {
    adp_score: "adp_score", discrimination: "discrimination", auc: "AUC", ap: "AP", mcc: "MCC",
    precision: "precision", recall: "recall", percent_detected_attacks: "attacks detected",
  };
  const mlabel = (m) => METRIC_LABELS[m] || m;
  // Systems that are not tuned: Velox + SPIDER runs with the hyperparameters of its paper, the
  // others (e.g. `search: none` in a spec) with one config
  const isSpider = (id) => id === "velox_spider";
  const untunedWhat = (id) => (isSpider(id) ? "Hyperparameters of the SPIDER paper" : "One config per dataset, not searched");
  const untunedShort = (id) => (isSpider(id) ? "SPIDER paper" : "one config");
  const fstd = (v) => (isNum(v) ? `±${v.toFixed(3)}` : null);

  const metricsOf = (e, mode) => (e && e.status === "done" ? MODES[mode].metrics(e) || null : null);
  const scoreOf = (e, mode) => { const m = metricsOf(e, mode); return m && isNum(m[RANK]) ? m[RANK] : null; };

  // Ladder of one dataset: systems with a score, by adp_score, ties broken by discrimination
  // (as the selection of the sweeps); equal on both, they share the rank. Then the systems
  // without a score, by status.
  function datasetLadder(model, d, mode, family) {
    const rows = model.rows.filter((r) => family === "all" || r.family === family);
    const scored = [], rest = [];
    for (const r of rows) {
      const e = r.cells[d];
      const v = scoreOf(e, mode);
      if (isNum(v)) {
        const disc = metricsOf(e, mode)[TIEBREAK()];
        scored.push({ row: r, e, v, disc: isNum(disc) ? disc : -Infinity });
      } else {
        const status = e ? (e.status === "done" ? "no_score" : e.status) : "none";
        if (r.no_adp && status !== "running") rest.push({ row: r, e, status: "no_adp" });
        else rest.push({ row: r, e, status });
      }
    }
    scored.sort((a, b) => b.v - a.v || b.disc - a.disc || a.row.name.localeCompare(b.row.name));
    scored.forEach((x, i) => {
      const p = scored[i - 1];
      x.rank = p && p.v === x.v && p.disc === x.disc ? p.rank : i + 1;
      x.tied = (p && p.v === x.v) || (scored[i + 1] && scored[i + 1].v === x.v);
    });
    const order = { running: 0, pending: 1, failed: 2, no_score: 3, no_adp: 4, none: 5 };
    rest.sort((a, b) => order[a.status] - order[b.status] || a.row.name.localeCompare(b.row.name));
    return { scored, rest };
  }

  // Rank of each system on each dataset, for the overview and the detail panel
  function allRanks(model, mode, family) {
    const out = {};
    for (const d of model.datasets) {
      out[d] = {};
      const { scored } = datasetLadder(model, d, mode, family);
      for (const x of scored) out[d][x.row.id] = { rank: x.rank, of: scored.length };
    }
    return out;
  }

  // Mean view: systems with all datasets first, by their mean adp_score; then the others, by
  // their mean over the datasets they have (provisional). Ties: more datasets, then name.
  function meanLadder(model, mode, family) {
    const n = model.datasets.length;
    const rows = model.rows.filter((r) => family === "all" || r.family === family);
    const scored = [], rest = [];
    for (const r of rows) {
      const vals = model.datasets.map((d) => scoreOf(r.cells[d], mode)).filter(isNum);
      if (vals.length) scored.push({ row: r, v: vals.reduce((a, b) => a + b, 0) / vals.length, count: vals.length, complete: vals.length === n });
      else {
        const sts = model.datasets.map((d) => (r.cells[d] ? r.cells[d].status : "none"));
        const status = sts.includes("running") ? "running" : r.no_adp ? "no_adp" : sts.includes("pending") ? "pending" : sts.includes("failed") ? "failed" : "none";
        rest.push({ row: r, status });
      }
    }
    const cmp = (a, b) => b.v - a.v || b.count - a.count || a.row.name.localeCompare(b.row.name);
    const complete = scored.filter((x) => x.complete).sort(cmp);
    const partial = scored.filter((x) => !x.complete).sort(cmp);
    complete.concat(partial).forEach((x, i) => (x.rank = i + 1));
    const order = { running: 0, pending: 1, failed: 2, no_adp: 3, none: 4 };
    rest.sort((a, b) => order[a.status] - order[b.status] || a.row.name.localeCompare(b.row.name));
    return { complete, partial, rest };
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

  const STATUS = {
    running: ["running", "Sweep running"],
    pending: ["pending", "Sweep not started yet"],
    failed: ["failed", "Every config of the sweep failed"],
    no_score: ["no score", "No adp_score for this config"],
    no_adp: ["no adp_score", "The evaluation of this system produces no adp_score"],
    none: ["no sweep", "No sweep for this dataset"],
  };
  const MEAN = "__mean__";

  function render(root, model) {
    const state = { mode: "tuned", family: "all", ds: MEAN };
    const meta = model.data.meta;
    RANK = model.data.rank_metric || "adp_score";
    const selectMetric = (model.data.search && model.data.search.metric) || "adp_score";
    const N = model.datasets.length;
    root.replaceChildren();

    // Header strip: what produced the numbers
    const commitUrl = meta.repo && meta.commit ? `${meta.repo}/commit/${meta.commit}` : null;
    const metaItem = (ic, label, value, href) =>
      h("div", { class: "pm-lb-meta__item" }, icon(ic),
        h("span", { class: "pm-lb-meta__label", text: label }),
        href ? h("a", { href, class: "pm-lb-meta__value", text: value, target: "_blank", rel: "noopener" })
          : h("span", { class: "pm-lb-meta__value", text: value }));
    const progress = model.total ? model.finished / model.total : 0;
    // Version of the leaderboard: a menu when there are several
    const ver = model.version;
    const verText = (v) => `${v.id}${v.status === "in progress" ? " · in progress" : ""}${v.id === model.versions[0].id ? " (latest)" : ""}`;
    const versionItem = !ver ? null : model.versions.length > 1
      ? h("label", { class: "pm-lb-meta__item pm-lb-meta__item--version", "data-tip": "Version of the leaderboard\nThe results of a complete version do not change" },
        icon("clock"), h("span", { class: "pm-lb-meta__label", text: "Version" }),
        h("select", { class: "pm-lb-version", "aria-label": "Version of the leaderboard", onchange: (ev) => model.switchVersion(ev.target.value) },
          model.versions.map((v) => h("option", { value: v.id, text: verText(v), selected: v.id === ver.id }))))
      : h("div", { class: "pm-lb-meta__item pm-lb-meta__item--version", "data-tip": `Version of the leaderboard\n${ver.status === "in progress" ? "In progress: results are added as the sweeps finish" : "Complete: its results do not change"}` },
        icon("clock"), h("span", { class: "pm-lb-meta__label", text: "Version" }),
        h("span", { class: "pm-lb-meta__value", text: verText(ver) }));
    // The environment of the runs is folded behind a toggle, so that the ladder comes first
    const envItems = [
      metaItem("tag", "PIDSMaker", meta.pidsmaker || "–"),
      metaItem("commit", "Commit", meta.commit || "–", commitUrl),
      metaItem("flame", "PyTorch", [meta.torch, meta.cuda && `CUDA ${meta.cuda}`].filter(Boolean).join(" · ") || "–"),
      metaItem("graph", "PyG", meta.pyg || "–"),
      metaItem("chip", "GPU", meta.gpu || "–"),
    ];
    envItems.forEach((e) => e.classList.add("pm-lb-meta__item--env"));
    const envToggle = h("button", {
      type: "button", class: "pm-lb-meta__item pm-lb-meta__toggle", "aria-expanded": "false",
      "data-tip": "Environment of the runs\nPIDSMaker version and commit, PyTorch, PyG and GPU",
      onclick: (ev) => {
        const open = ev.currentTarget.getAttribute("aria-expanded") !== "true";
        ev.currentTarget.setAttribute("aria-expanded", String(open));
        ev.currentTarget.parentElement.classList.toggle("is-env-open", open);
      },
    }, icon("chip"), h("span", { class: "pm-lb-meta__value", text: "Environment" }), icon("chevron", "pm-lb-meta__chev"));
    root.appendChild(h("div", { class: "pm-lb-meta" },
      versionItem,
      metaItem("calendar", "Results", meta.last_result || meta.generated || "–"),
      meta.weights_repo ? metaItem("tag", "Weights", meta.weights_repo.repo, meta.weights_repo.url) : null,
      meta.wandb ? metaItem("graph", "W&B", meta.wandb.project, meta.wandb.url) : null,
      envToggle,
      ...envItems,
      h("div", { class: "pm-lb-meta__progress", "data-tip": `Sweeps\n${model.finished} of ${model.total} finished\n${model.running} running` },
        h("span", { class: "pm-lb-meta__label", text: "Sweeps" }),
        h("span", { class: "pm-lb-meta__value", text: `${model.finished}/${model.total}` }),
        h("span", { class: "pm-lb-meta__bar" }, h("span", { style: { width: `${(progress * 100).toFixed(1)}%` } })))));

    // The mean ladder opens first; its dataset columns open the ladder of each dataset
    const nDone = (d) => model.rows.filter((r) => r.cells[d] && r.cells[d].status === "done").length;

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
    const families = new Set(model.rows.map((r) => r.family));
    const metrics = model.data.metrics || ["adp_score", "discrimination", "auc", "ap", "mcc", "precision", "recall", "percent_detected_attacks"];
    const metricSelect = h("select", { class: "pm-lb-metric__select", "aria-label": "Metric that ranks the systems",
      onchange: (ev) => { RANK = ev.target.value; draw(); } },
    metrics.map((m) => h("option", { value: m, text: mlabel(m) })));
    metricSelect.value = RANK;
    root.appendChild(h("div", { class: "pm-lb-controls" },
      seg("Scores", Object.entries(MODES).map(([k, m]) => [k, m.label, m.title]), () => state.mode, (v) => (state.mode = v)),
      families.size > 1 ? seg("Family", [["all", "All"], ["prov", "Provenance"], ["net", "Network"]], () => state.family, (v) => (state.family = v)) : null,
      h("label", { class: "pm-lb-metric", "data-tip": `Metric that ranks the systems
The best config of each sweep is the one with the highest ${mlabel(selectMetric)}` },
        h("span", { text: "Rank by" }), metricSelect)));

    const board = h("div", { class: "pm-lb-board" });
    const caption = h("p", { class: "pm-lb-caption" });
    root.append(board, caption);

    function selectDs(d) {
      state.ds = d;
      draw();
      // Back to the top of the ladder when it was opened from further down
      const top = board.getBoundingClientRect().top;
      if (top < 0) window.scrollTo({ top: window.scrollY + top - 80, behavior: "smooth" });
    }

    const rankCell = (rank, medal, provisional, tipText) => h("span", { class: "pm-lb-lrow__rank" }, medal
      ? h("span", { class: `pm-lb-medal pm-lb-medal--${rank}`, text: rank })
      : h("span", { class: `pm-lb-rank${provisional ? " is-provisional" : ""}`, "data-tip": tipText || null, text: rank }));

    const sysCell = (r, extra) => h("span", { class: "pm-lb-lrow__sys" },
      h("span", { class: `pm-lb-fam pm-lb-fam--${r.family}`, title: r.family === "net" ? "Network IDS" : "Provenance IDS" }),
      h("span", { class: "pm-lb-sys__name", text: r.name }),
      r.tuned ? null : h("span", { class: "pm-lb-badge", "data-tip": `Not tuned\n${untunedWhat(r.id)}`, text: "untuned" }),
      extra);

    const scoreCell = (v, std) => h("span", { class: "pm-lb-lrow__score" },
      h("span", { class: "pm-lb-bar" }, h("span", { style: { width: `${Math.max(0.5, Math.min(1, v) * 100)}%` } })),
      h("strong", { class: "pm-lb-lrow__v", text: f3(v) }),
      fstd(std) ? h("small", { class: "pm-lb-lrow__std", "data-tip": "Standard deviation over the runs (seeds)", text: fstd(std) }) : null);

    const rowAttrs = (label, open, cls) => ({
      class: `pm-lb-lrow ${cls || ""}`, tabindex: "0", role: "button", "aria-label": `${label}. Open details`,
      onclick: open, onkeydown: (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); open(); } },
    });

    function hpInline(e) {
      const chip = (label, value, tipText) => h("span", { class: "pm-lb-hpi", "data-tip": tipText || null },
        h("span", { class: "pm-lb-hpi__k", text: label }), h("span", { class: "pm-lb-hpi__v", text: value }));
      const hid = e.hp.node_hid_dim, out = e.hp.node_out_dim;
      return [
        chip("lr", e.hp.lr ? fmtHp(e.hp.lr.tuned) : "–"),
        chip("hid/out", `${fmtHp(hid && hid.tuned)}/${fmtHp(out && out.tuned)}`, "node_hid_dim / node_out_dim"),
        !e.tuned ? h("span", { class: "pm-lb-keptchip", "data-tip": `Not tuned\n${untunedWhat(e.system)}`, text: untunedShort(e.system) })
          : e.default_kept ? h("span", { class: "pm-lb-keptchip", "data-tip": "Default kept\nNo config of the sweep beat the default", text: "default kept" }) : null,
      ];
    }

    // One row of a dataset ladder
    function ladderRow(x, mode) {
      const r = x.row, e = x.e, m = metricsOf(e, mode);
      const open = () => openDetail(root, model, r, state.ds);
      const gain = mode === "tuned" && e.tuned && isNum(e.gain) && RANK === selectMetric
        ? h("span", { class: `pm-lb-gain${e.gain > 0 ? " is-up" : ""}`, "data-tip": `Gain from tuning\ndefault config ${f3(e.default_metrics && e.default_metrics.adp_score)} → ${f3(e.best_metrics.adp_score)}`, text: signed(e.gain) })
        : h("span", { class: "pm-lb-gain is-none", text: "" });
      return h("li", rowAttrs(`Rank ${x.rank}: ${r.name}, ${mlabel(RANK)} ${f3(x.v)}`, open, x.rank <= 3 ? `is-top is-top-${x.rank}` : ""),
        rankCell(x.rank, x.rank <= 3),
        sysCell(r, x.tied ? h("span", { class: "pm-lb-tie", "data-tip": `Tie on ${mlabel(RANK)}\nBroken by ${mlabel(TIEBREAK())}`, text: "tie" }) : null),
        scoreCell(x.v, m[`${RANK}_std`]),
        h("span", { class: "pm-lb-lrow__gain" }, gain),
        h("span", { class: "pm-lb-lrow__sub" },
          h("span", { class: "pm-lb-lrow__hp" }, mode === "tuned" ? hpInline(e)
            : h("span", { class: "pm-lb-hint-inline", text: e.tuned ? `default config (${e.default})` : (isSpider(e.system) ? "SPIDER paper hyperparameters" : "one config, not searched") })),
          h("span", { class: "pm-lb-lrow__metrics" },
            h("span", { "data-tip": "Discrimination\nTie-break of the ranking" }, h("small", { text: "discr." }), f3(m.discrimination)),
            h("span", {}, h("small", { text: "AUC" }), f3(m.auc)),
            h("span", {}, h("small", { text: "epoch" }), isNum(m.epoch) ? String(m.epoch) : "–"))),
        icon("chevron", "pm-lb-lrow__chev"));
    }

    // One row of the mean ladder: the mean, and a heatmap strip of the datasets
    function meanRow(x, mode, ranks) {
      const r = x.row;
      const open = () => openDetail(root, model, r);
      const medal = x.complete && x.rank <= 3;
      const cover = h("span", {
        class: `pm-lb-cover${x.complete ? " is-full" : ""}`,
        "data-tip": `${r.name}: ${x.count} of ${N} datasets${x.complete ? "" : "\nProvisional: mean over these datasets only"}`,
      }, `${x.count}/${N}`);
      const strip = h("span", { class: "pm-lb-strip" }, model.datasets.map((d) => {
        const e = r.cells[d], v = scoreOf(e, mode), rk = ranks[d] && ranks[d][r.id];
        if (!isNum(v)) {
          const st = r.no_adp && (!e || e.status !== "running") ? "no_adp" : e ? (e.status === "done" ? "no_score" : e.status) : "none";
          return h("span", { class: `pm-lb-strip__cell is-${st}`, "data-tip": `${r.name} · ${d}\n${(STATUS[st] || [st, st])[1]}` },
            st === "running" ? h("span", { class: "pm-lb-pulse" }) : null);
        }
        return h("span", {
          class: `pm-lb-strip__cell pm-lb-heat--score${v > 0.55 ? " is-hi" : ""}`, style: { "--t": Math.max(0, Math.min(1, v)).toFixed(3) },
          "data-tip": `${r.name} · ${d}\n${mlabel(RANK)} ${f3(v)}${rk ? `\nrank ${rk.rank} of ${rk.of} on ${d}` : ""}\nClick for the details of ${r.name} on ${d}`,
          onclick: (ev) => { ev.stopPropagation(); openDetail(root, model, r, d, true); },
        }, h("span", { text: f2(v) }), rk && rk.rank <= 3 && rk.of > 1 ? h("i", { class: `pm-lb-dot pm-lb-dot--${rk.rank}` }) : null);
      }));
      return h("li", rowAttrs(`${x.complete ? "Rank" : "Provisional rank"} ${x.rank}: ${r.name}, mean ${mlabel(RANK)} ${f3(x.v)} over ${x.count} of ${N} datasets`, open,
        `pm-lb-lrow--mean${medal ? ` is-top is-top-${x.rank}` : ""}${x.complete ? "" : " is-partial"}`),
        rankCell(x.rank, medal, !x.complete, x.complete ? null : `Provisional\n${x.count} of ${N} datasets`),
        sysCell(r),
        scoreCell(x.v),
        h("span", { class: "pm-lb-lrow__gain" }, cover),
        h("span", { class: "pm-lb-lrow__sub" }, strip),
        icon("chevron", "pm-lb-lrow__chev"));
    }

    function restBox(rest, title) {
      if (!rest.length) return null;
      const groups = {};
      for (const x of rest) (groups[x.status] = groups[x.status] || []).push(x);
      return h("div", { class: "pm-lb-restwrap" }, h("p", { class: "pm-lb-rest__title", text: title }),
        h("div", { class: "pm-lb-rest" }, Object.keys(groups).map((st) => {
          const [label, tipText] = STATUS[st] || [st, st];
          return h("div", { class: "pm-lb-rest__group" },
            h("span", { class: `pm-lb-rest__label pm-lb-rest__label--${st}`, "data-tip": `${label}\n${tipText}` }, st === "running" ? h("span", { class: "pm-lb-pulse" }) : null, label),
            groups[st].map((x) => h("button", {
              type: "button", class: `pm-lb-pill pm-lb-pill--${st}`,
              "data-tip": `${x.row.name}\n${st === "no_adp" && x.row.no_adp ? x.row.no_adp : tipText}`,
              onclick: () => x.row.done.length && openDetail(root, model, x.row),
            }, h("span", { class: `pm-lb-fam pm-lb-fam--${x.row.family}` }), x.row.name)));
        })));
    }

    function drawMean(mode) {
      const { complete, partial, rest } = meanLadder(model, mode, state.family);
      const ranks = allRanks(model, mode, state.family);
      const all = complete.concat(partial);
      // The key of the cells sits in the head of the board, in view with the cells it explains
      board.appendChild(h("div", { class: "pm-lb-board__head" },
        h("h3", { text: "All datasets" }),
        h("span", { class: "pm-lb-hint", text: `mean ${mlabel(RANK)} over the ${N} datasets · ${MODES[mode].title.toLowerCase()}` }),
        h("span", { class: "pm-lb-key" },
          h("span", {}, h("i", { class: "pm-lb-dot pm-lb-dot--1" }), h("i", { class: "pm-lb-dot pm-lb-dot--2" }), h("i", { class: "pm-lb-dot pm-lb-dot--3" }), " top 3 on the dataset"),
          h("span", {}, h("i", { class: "pm-lb-legend__ramp pm-lb-legend__ramp--score" }), ` ${mlabel(RANK)} 0 → 1`),
          h("span", {}, h("i", { class: "pm-lb-strip__cell is-pending pm-lb-key__cell" }), " no result yet"))));
      const list = h("ol", { class: "pm-lb-ladder pm-lb-ladder--mean" });
      if (all.length) {
        // Column headers: one column per dataset, under the label of its collection (DARPA TC,
        // DARPA OpTC, ATLASv2); a click opens the ladder of the dataset
        const groups = [];
        for (const d of model.datasets) {
          const g = dsGroup(d), last = groups[groups.length - 1];
          if (last && last.name === g) last.n++;
          else groups.push({ name: g, n: 1 });
        }
        list.appendChild(h("li", { class: "pm-lb-lrow pm-lb-lrow--mean pm-lb-lrow--head" },
          h("span", { class: "pm-lb-lrow__sub pm-lb-colhead__ds" },
            h("span", { class: "pm-lb-strip pm-lb-strip--groups" }, groups.map((g) =>
              h("span", { class: `pm-lb-strip__group${g.n === 1 ? " is-single" : ""}`, style: { gridColumn: `span ${g.n}` }, title: g.name, text: g.name }))),
            h("span", { class: "pm-lb-strip pm-lb-strip--labels" },
              model.datasets.map((d) => h("button", { type: "button", class: "pm-lb-strip__label", "aria-label": `Ladder of ${d}`, "data-tip": `${d}\n${nDone(d)} system${nDone(d) === 1 ? "" : "s"} with results · click for its ladder`, onclick: () => selectDs(d) },
                dsLabel(d, true)))))));
      } else list.appendChild(h("li", { class: "pm-lb-empty", text: "No finished sweep yet." }));
      const divider = (strong, text) => h("li", { class: "pm-lb-ldivider" }, h("strong", { text: strong }), h("span", { text }));
      if (complete.length) {
        if (partial.length) list.appendChild(divider(`All ${N} datasets`, `ranked by their mean ${mlabel(RANK)}`));
        complete.forEach((x) => list.appendChild(meanRow(x, mode, ranks)));
      }
      if (partial.length) {
        list.appendChild(divider(complete.length ? "Partial coverage" : `No system has all ${N} datasets yet`,
          complete.length ? "provisional order: mean over the datasets finished so far" : "provisional order, by the mean over the datasets finished so far; medals go to systems with all datasets"));
        partial.forEach((x) => list.appendChild(meanRow(x, mode, ranks)));
      }
      board.appendChild(list);
      const box = restBox(rest, "No results yet");
      if (box) board.appendChild(box);
      caption.replaceChildren(
        h("span", { text: `Mean of the ${mode === "tuned" ? "best-config" : "default-config"} ${mlabel(RANK)} over the ${N} datasets${RANK !== selectMetric && mode === "tuned" ? ` (the best config of each sweep is the one with the highest ${mlabel(selectMetric)})` : ""}. Systems with all ${N} come first; the others follow by their mean so far, with their coverage. Each cell is the ${mlabel(RANK)} of the system on one dataset: click it for the details of that run, or click a dataset name for its ladder.` }));
    }

    function drawDataset(d, mode) {
      const { scored, rest } = datasetLadder(model, d, mode, state.family);
      const pick = h("select", { class: "pm-lb-metric__select", "aria-label": "Dataset", onchange: (ev) => selectDs(ev.target.value) },
        model.datasets.map((x) => h("option", { value: x, text: `${x} (${nDone(x)})` })));
      pick.value = d;
      board.appendChild(h("div", { class: "pm-lb-board__head" },
        h("button", { type: "button", class: "pm-lb-back", title: `Mean over the ${N} datasets`, onclick: () => selectDs(MEAN) },
          icon("arrow"), "All datasets"),
        h("h3", { text: d }),
        h("span", { class: "pm-lb-hint", text: `${scored.length} system${scored.length === 1 ? "" : "s"} with results · ${MODES[mode].title.toLowerCase()}` }),
        h("label", { class: "pm-lb-metric pm-lb-dspick", "data-tip": "Dataset\nThe number of systems with results is in brackets" },
          h("span", { text: "Dataset" }), pick)));
      const list = h("ol", { class: "pm-lb-ladder" });
      if (!scored.length) list.appendChild(h("li", { class: "pm-lb-empty", text: "No finished sweep on this dataset yet." }));
      scored.forEach((x) => list.appendChild(ladderRow(x, mode)));
      board.appendChild(list);
      const box = restBox(rest, "Not ranked on this dataset");
      if (box) board.appendChild(box);
      caption.replaceChildren(h("span", { text: `Ranked by ${mode === "tuned" ? `the ${mlabel(RANK)} of the best config of each sweep${RANK !== selectMetric ? ` (selected by ${mlabel(selectMetric)})` : ""}` : `the ${mlabel(RANK)} of the default config`}; ties broken by ${mlabel(TIEBREAK())}. Click a system for its tuned hyperparameters, metrics, config, command${model.data.meta.weights_repo ? ", weights" : ""} and score distribution.` }));
    }

    function draw() {
      hideTip();
      board.replaceChildren();
      if (state.ds === MEAN) drawMean(state.mode);
      else drawDataset(state.ds, state.mode);
    }

    draw();
  }

  // ------------------------------------------------------------------ detail panel

  // `first`: the dataset shown first; `toRun`: scroll to its run (from a cell of the mean ladder)
  function openDetail(root, model, row, first, toRun) {
    const old = root.querySelector("dialog.pm-lb-dialog");
    if (old) old.remove();
    hideTip();
    const n = model.datasets.length;
    const dsDone = row.done;
    let current = first && dsDone.includes(first) ? first : dsDone[0];

    const dlg = h("dialog", { class: "pm-lb-dialog", "aria-labelledby": "pm-lb-dlg-title" });
    const close = () => dlg.close();
    dlg.addEventListener("close", () => dlg.remove());
    dlg.addEventListener("click", (e) => { if (e.target === dlg) close(); });

    // Ranks on each dataset (all systems, tuned scores)
    const ranks = allRanks(model, "tuned", "all");
    const rankOf = (d) => ranks[d] && ranks[d][row.id];
    const ranked = dsDone.map(rankOf).filter(Boolean);
    const best = ranked.length ? Math.min(...ranked.map((r) => r.rank)) : null;
    const bestDs = dsDone.filter((d) => rankOf(d) && rankOf(d).rank === best);
    const podiums = ranked.filter((r) => r.rank <= 3).length;
    const helped = dsDone.filter((d) => row.cells[d].tuned && !row.cells[d].default_kept).length;

    const head = h("header", { class: "pm-lb-dlg__head" },
      h("div", { class: "pm-lb-dlg__title" },
        h("span", { class: `pm-lb-fam pm-lb-fam--${row.family}` }),
        h("h2", { id: "pm-lb-dlg-title", text: row.name }),
        h("span", { class: `pm-family pm-family--${row.family}`, text: row.family === "net" ? "Network" : "Provenance" }),
        row.tuned ? null : h("span", { class: "pm-lb-badge", text: "untuned" })),
      h("div", { class: "pm-lb-dlg__stats" },
        stat("Best rank", best ? `#${best}` : "–", "is-accent", best ? `on ${bestDs.join(", ")}` : null),
        stat("Top 3", `${podiums}`, "", `of ${dsDone.length} dataset${dsDone.length === 1 ? "" : "s"}`),
        row.tuned ? stat("Tuning helped", `${helped}/${dsDone.length}`, "", "datasets") : null,
        stat("Results", `${dsDone.length}/${n}`, dsDone.length === n ? "" : "is-warn", "ranked datasets")),
      h("button", { type: "button", class: "pm-lb-dlg__close", "aria-label": "Close", html: ICON.close, onclick: close }));

    function stat(label, value, cls, tipText) {
      return h("div", { class: `pm-lb-stat ${cls || ""}`, "data-tip": tipText ? `${label}\n${tipText}` : null },
        h("span", { class: "pm-lb-stat__v", text: value }), h("span", { class: "pm-lb-stat__l", text: label }));
    }

    // Tuned hyperparameters, per dataset
    const hpKeys = row.tuned ? ["lr", "node_hid_dim", "node_out_dim"] : ["lr", "node_hid_dim", "node_out_dim", "num_epochs"];
    const hpTable = h("table", { class: "pm-lb-hp" });
    hpTable.appendChild(h("thead", {}, h("tr", {},
      h("th", { text: "Dataset" }), h("th", { text: "Rank" }), hpKeys.map((k) => h("th", { text: k })),
      h("th", { text: row.tuned ? "adp_score: default → tuned" : "adp_score" }),
      row.tuned ? h("th", { text: "Gain" }) : null)));
    const hpBody = h("tbody", {});
    hpTable.appendChild(hpBody);
    const hpRows = {};
    for (const d of model.datasets) {
      const e = row.cells[d];
      if (!e || e.status !== "done") {
        hpBody.appendChild(h("tr", { class: "is-missing" }, h("th", { scope: "row", text: d }),
          h("td", { colspan: hpKeys.length + (row.tuned ? 3 : 2), class: "pm-lb-hp__missing", text: e ? (STATUS[e.status] || [e.status])[0] : "no sweep" })));
        continue;
      }
      const hpCell = (k) => {
        const p = e.hp[k];
        return h("td", { class: "pm-lb-hp__val" }, h("span", { text: p ? fmtHp(p.tuned) : "–" }));
      };
      const df = e.default_metrics || {};
      const tr = h("tr", {
        class: "pm-lb-hp__row", tabindex: "0", "data-ds": d, title: `Show ${d} below`,
        onclick: () => select(d), onkeydown: (ev) => { if (ev.key === "Enter") select(d); },
      },
        h("th", { scope: "row" }, h("span", { text: d }),
          row.tuned && e.default_kept ? h("span", { class: "pm-lb-keptchip", text: "default kept" }) : null),
        (() => {
          const rk = rankOf(d);
          if (!rk) return h("td", { text: "–" });
          return h("td", { class: "pm-lb-hp__rank" }, rk.rank <= 3
            ? h("span", { class: `pm-lb-medal pm-lb-medal--${rk.rank} pm-lb-medal--sm`, text: rk.rank })
            : h("span", { class: "pm-lb-rank", text: `${rk.rank}` }),
            h("small", { text: ` / ${rk.of}` }));
        })(),
        hpKeys.map(hpCell),
        h("td", { class: "pm-lb-hp__adp" }, row.tuned && !e.default_kept
          ? [h("span", { class: "pm-lb-hp__from", text: f3(df.adp_score) }), icon("arrow", "pm-lb-hp__arrow"), h("strong", { text: f3(e.best_metrics.adp_score) })]
          : h("strong", { text: f3(e.best_metrics.adp_score) })),
        row.tuned ? h("td", { class: `pm-lb-hp__gain${e.gain > 0 ? " is-up" : ""}`, text: signed(e.gain) }) : null);
      hpRows[d] = tr;
      hpBody.appendChild(tr);
    }

    const search = model.data.search || {};
    const hpNote = row.tuned
      ? `Search: ${search.description || "lr ×0.1, ×1 and ×10 of the default, then node_hid_dim ×0.5 and ×2 at the best lr"} (node_out_dim follows when it equals node_hid_dim by default)${search.metric && search.metric !== "adp_score" ? `, best by ${mlabel(search.metric)}` : ""}${search.n_runs > 1 ? `, each config run ${search.n_runs} times (mean ± std)` : ""}. The values are those of the best config; “default kept” marks the datasets where no config beat the default.`
      : isSpider(row.id) ? "Not tuned: one run per dataset with the hyperparameters of the SPIDER paper."
        : "Not tuned: one config per dataset, with the args of the benchmark.";

    // Per-dataset panel
    const tabs = h("div", { class: "pm-lb-tabs", role: "tablist", "aria-label": "Dataset" },
      dsDone.map((d) => h("button", { type: "button", role: "tab", class: "pm-lb-tab", "data-ds": d, onclick: () => select(d) }, d)));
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
        h("span", { class: "pm-lb-tile__v", text: fmt(b[key], b) }),
        e.tuned && !e.default_kept ? h("span", { class: "pm-lb-tile__d", text: `default ${fmt(df[key], df)}` }) : h("span", { class: "pm-lb-tile__d", text: opts.note || " " }));
      const tiles = h("div", { class: "pm-lb-tiles" },
        tile("adp_score", "adp_score", (v, m) => (fstd(m.adp_score_std) ? `${f3(v)} ${fstd(m.adp_score_std)}` : f3(v)),
          { big: true, note: e.n_runs > 1 ? `mean of ${e.n_runs} runs` : undefined }),
        tile("Discrimination", "discrimination", f3),
        tile("AUC", "auc", f3),
        tile("AP", "ap", f3),
        tile("MCC", "mcc", f3),
        tile("Attacks detected", "percent_detected_attacks", pct),
        tile("TP / FP", "tp", (v, m) => `${fmtInt(m.tp)} / ${fmtInt(m.fp)}`),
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

      const spider = !row.tuned && isSpider(row.id);
      const repro = h("div", { class: "pm-lb-repro" },
        h("h4", { text: "Reproduce" }),
        h("p", { class: "pm-lb-hint", html: spider
          ? "Loads <code>config/tuned_baselines/" + current.toLowerCase() + "/tuned_pretrained_velox.yml</code>. The weights folder is machine-specific: replace <code>&lt;weights dir&gt;</code> with the folder of the <a href=\"" + new URL("../../features/pretrained_encoders/#pretrained-weights", BASE).href + "\">SPIDER weights</a>."
          : "<code>--tuned</code> loads <code>config/tuned_baselines/" + current.toLowerCase() + "/tuned_" + e.model + ".yml</code>, which holds the hyperparameters below." }),
        codeBlock(e.cmd),
        h("p", { class: "pm-lb-hint", text: "Same run, with the overrides spelled out:" }),
        codeBlock(e.cmd_explicit, { wrap: true }),
        e.weights ? h("p", { class: "pm-lb-hint" }, "The weights, resolved config, command, scores and versions of this run are on ",
          h("a", { href: e.weights, target: "_blank", rel: "noopener", text: "Hugging Face" }), ".") : null,
        e.wandb ? h("p", { class: "pm-lb-hint" }, "Its training curves, per-epoch metrics, figures and GPU and CPU usage are on ",
          h("a", { href: e.wandb, target: "_blank", rel: "noopener", text: "Weights & Biases" }), ".") : null);

      // Score distribution of the best config (SVG written by the evaluation), inlined so that it
      // follows the theme of the page
      let figBox = null;
      if (e.figure) {
        const holder = h("div", { class: "pm-lb-figure__svg" }, h("div", { class: "pm-lb-skeleton" }, h("span"), h("span")));
        figBox = h("div", { class: "pm-lb-figure" },
          h("h4", { text: "Score distribution of the best config" }),
          h("p", { class: "pm-lb-hint", text: `Anomaly scores of the test ${e.dataset} items at the best epoch, min-max normalized, on a log scale: benign in gray, each attack in color, with a tick under the axis per malicious item. The dashed line is the detection threshold.` }),
          holder);
        fetch(new URL(e.figure, DATA_BASE)).then((r) => (r.ok ? r.text() : Promise.reject(new Error(r.status)))).then((text) => {
          if (current !== e.dataset) return;
          const svg = new DOMParser().parseFromString(text, "image/svg+xml").documentElement;
          if (svg.nodeName.toLowerCase() !== "svg") throw new Error("not an SVG");
          svg.removeAttribute("width");
          svg.removeAttribute("height");
          holder.replaceChildren(document.importNode(svg, true));
        }).catch(() => holder.replaceChildren(h("p", { class: "pm-lb-hint", text: "The figure could not be loaded." })));
      }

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

      panel.replaceChildren(...[
        h("div", { class: "pm-lb-panel__head" },
          h("h3", { text: current }),
          h("span", { class: "pm-lb-hint", text: `${e.tuned ? (e.default_kept ? "Default config kept" : `Best config ${e.best}`) : (isSpider(row.id) ? "SPIDER paper hyperparameters" : "One config")} · ${e.machine || ""}`.replace(/ · $/, "") })),
        tiles,
        e.tuned ? h("p", { class: "pm-lb-hint", text: "Wall time of one config: the first config of a sweep also builds the graphs and features, which the next ones reuse." }) : null,
        figBox,
        repro,
        h("h4", { text: e.tuned ? `Configs tried (${e.configs.length})` : "Run" }),
        h("div", { class: "pm-lb-scroll pm-lb-scroll--inner" }, cfgTable),
        tunedBox,
        cfgBox].filter(Boolean));
    }

    dlg.append(head, h("div", { class: "pm-lb-dlg__body" },
      h("section", { class: "pm-lb-hpbox" },
        h("h3", { text: row.tuned ? "Tuned hyperparameters" : isSpider(row.id) ? "Hyperparameters (SPIDER paper)" : "Hyperparameters" }),
        h("div", { class: "pm-lb-scroll pm-lb-scroll--inner" }, hpTable),
        h("p", { class: "pm-lb-hint", text: hpNote })),
      dsDone.length ? h("section", { class: "pm-lb-dsbox" }, tabs, panel) : null));
    root.appendChild(dlg);
    if (typeof dlg.showModal === "function") dlg.showModal();
    else dlg.setAttribute("open", "");
    if (current) select(current);
    dlg.querySelector(".pm-lb-dlg__close").focus({ preventScroll: true });
    const box = dlg.querySelector(".pm-lb-dsbox");
    if (toRun && box && current === first) box.scrollIntoView({ block: "start" });
  }

  // ------------------------------------------------------------------ init

  // Shows a version of the leaderboard in `root`: `wanted` (e.g. "v1"), else the one of the URL
  // (?version=v1), else the latest
  function load(root, wanted) {
    getVersions().then((index) => {
      const list = (index && index.versions) || [];
      const want = wanted || new URLSearchParams(window.location.search).get("version");
      const version = list.find((v) => v.id === want) || list.find((v) => v.id === index.latest) || list[0] || null;
      DATA_BASE = version ? new URL(version.path, BASE) : BASE;
      return getData().then((data) => {
        const model = buildModel(data);
        model.version = version;
        model.versions = list;
        model.switchVersion = (id) => {
          const url = new URL(window.location.href);
          if (id === index.latest) url.searchParams.delete("version");
          else url.searchParams.set("version", id);
          window.history.replaceState(window.history.state, "", url);
          load(root, id);
        };
        render(root, model);
      });
    }).catch((err) => {
      root.replaceChildren(h("p", { class: "pm-lb-error", text: `The leaderboard could not be loaded (${err.message}).` }));
    });
  }

  function init() {
    document.querySelectorAll(".pm-ladder:not([data-ready])").forEach((root) => {
      root.setAttribute("data-ready", "");
      load(root);
    });
  }

  if (window.document$ && typeof window.document$.subscribe === "function") window.document$.subscribe(init);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
