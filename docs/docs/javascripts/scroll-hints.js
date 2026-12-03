// Scroll hints: a table wider than the page (or the row of chips above the leaderboard on a
// phone) fades out on the side where content is hidden, so a cut column does not look like the
// end of the table. The classes pm-fade-start / pm-fade-end are styled in extra.css. Elements are
// picked up as they appear, so this works with the instant navigation and the leaderboard widget.
(function () {
  const SEL = ".md-typeset__scrollwrap, .pm-lb-meta";

  function update(el) {
    const max = el.scrollWidth - el.clientWidth;
    el.classList.toggle("pm-fade-start", max > 1 && el.scrollLeft > 1);
    el.classList.toggle("pm-fade-end", max > 1 && el.scrollLeft < max - 1);
  }

  const resize = "ResizeObserver" in window ? new ResizeObserver((entries) => entries.forEach((e) => update(e.target))) : null;
  const seen = new WeakSet();

  function scan() {
    document.querySelectorAll(SEL).forEach((el) => {
      if (!seen.has(el)) {
        seen.add(el);
        if (resize) resize.observe(el);
      }
      update(el);
    });
  }

  let queued = false;
  function queueScan() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      scan();
    });
  }

  // Scroll events do not bubble, but they reach a capturing listener on the document
  document.addEventListener("scroll", (ev) => {
    const el = ev.target;
    if (el instanceof Element && el.matches(SEL)) update(el);
  }, { capture: true, passive: true });
  window.addEventListener("resize", queueScan, { passive: true });

  function start() {
    scan();
    new MutationObserver(queueScan).observe(document.body, { childList: true, subtree: true });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
