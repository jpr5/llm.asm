// trustedinference.ai shared script for / and /developers/: model picker, copy buttons, the hero replay, the nav menu
(function () {
  "use strict";

  // Nav: a <details> menu below 1200px, where the ten links don't fit on one
  // line beside the brand; always open from 1200px up. Keep in step with site.css.
  var menu = document.querySelector(".nav-menu");
  var wide = window.matchMedia("(min-width: 1200px)");
  function syncMenu() { if (menu) menu.open = wide.matches; }
  syncMenu();
  if (wide.addEventListener) wide.addEventListener("change", syncMenu);
  if (menu) {
    menu.addEventListener("click", function (e) {
      if (!wide.matches && e.target.closest("a")) menu.open = false;
    });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && !wide.matches && menu.open) {
        menu.open = false;
        menu.querySelector("summary").focus();
      }
    });
  }

  // Model picker: rebuild the docker line.
  var model = document.getElementById("model");
  var exact = document.getElementById("exact");
  var run = document.getElementById("run-cmd");
  function buildCmd() {
    var opt = model.options[model.selectedIndex];
    var parts = ["docker run --rm -p 8080:8080"];
    if (exact.checked) parts.push("-e TIE_EXACT=1");
    if (opt.dataset.flags) parts.push(opt.dataset.flags);
    parts.push("ghcr.io/jpr5/tie:" + opt.value);
    run.textContent = parts.join(" ");
  }
  if (model && exact && run) {
    model.addEventListener("change", buildCmd);
    exact.addEventListener("change", buildCmd);
    buildCmd();
  }

  // Copy buttons.
  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text);
    return new Promise(function (resolve, reject) {
      var ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand("copy") ? resolve() : reject(); } catch (err) { reject(err); }
      document.body.removeChild(ta);
    });
  }
  document.querySelectorAll(".copy").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var src = document.getElementById(btn.dataset.copy);
      if (!src) return;
      copyText(src.textContent).then(function () {
        btn.textContent = "Copied";
        btn.setAttribute("data-done", "");
        setTimeout(function () { btn.textContent = "Copy"; btn.removeAttribute("data-done"); }, 1800);
      }, function () { btn.textContent = "Select it"; });
    });
  });

  // Cloud tabs: all panes show without JS; with it, one at a time.
  document.documentElement.classList.add("js");
  var tabs = [].slice.call(document.querySelectorAll(".cloud-tabs [role=tab]"));
  function pick(tab, focus) {
    tabs.forEach(function (t) {
      var on = t === tab;
      t.setAttribute("aria-selected", on ? "true" : "false");
      t.tabIndex = on ? 0 : -1;
      document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
    });
    if (focus) tab.focus();
  }
  if (tabs.length) {
    pick(tabs[0], false);
    tabs.forEach(function (t, i) {
      t.addEventListener("click", function () { pick(t, false); });
      t.addEventListener("keydown", function (e) {
        var n = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
        if (e.key === "Home") { pick(tabs[0], true); e.preventDefault(); }
        else if (e.key === "End") { pick(tabs[tabs.length - 1], true); e.preventDefault(); }
        else if (n) { pick(tabs[(i + n + tabs.length) % tabs.length], true); e.preventDefault(); }
      });
    });
  }

  // Hero: a past decision replayed on three machines. It plays once when it
  // first comes into view, then on the Replay button or a new example from the
  // switch. It pauses off screen. Without the script the box shows the finished
  // banking example; with reduced motion every change shows the finished state.
  var audit = document.querySelector(".audit");
  if (audit) heroReplay(audit);

  function heroReplay(fig) {
    var box = fig.querySelector(".audit-box");
    var rows = [].slice.call(fig.querySelectorAll(".again"));
    var verdict = fig.querySelector(".verdict");
    var said = verdict.textContent;
    var btn = fig.querySelector(".replay");
    var label = btn.querySelector(".replay-text");
    var still = window.matchMedia("(prefers-reduced-motion: reduce)");
    var steps = [], at = 0, timer = null, visible = false, played = false, running = false;
    var domains = fig.querySelector(".domains");
    var radios = domains ? [].slice.call(domains.querySelectorAll("input")) : [];
    // Cycle through the examples on its own until the reader picks one or
    // presses Replay; never with reduced motion.
    var auto = radios.length > 1 && !still.matches;
    // Illustrative examples. One fingerprint per example; the stripe is drawn
    // from it, two bits per bar, so a match shows without reading hex.
    var examples = {
      banking: { kind: "Transaction", text: "Wire of $48,200 to a new overseas account, three minutes after a password reset.", answer: "Hold for review", fp: "a71f3c9e" },
      insurance: { kind: "Claim", text: "Water damage on a policy that started nine days before the loss.", answer: "Refer to investigators", fp: "5d02b8e4" },
      healthcare: { kind: "Prior authorization", text: "Lumbar MRI after two weeks of back pain, with no prior therapy.", answer: "Needs more information", fp: "9c3e61a7" },
      legal: { kind: "Contract clause", text: "\u201cVendor may share customer data with its affiliates.\u201d", answer: "Flag: conflicts with policy", fp: "e48b07d2" }
    };
    function stripe(hex) {
      var d = "";
      for (var i = 0; i < hex.length; i++) {
        var n = parseInt(hex[i], 16);
        [n >> 2, n & 3].forEach(function (v, j) {
          var h = (v + 1) * 4, x = (i * 2 + j) * 4 + 0.75;
          d += "M" + x + " " + (8 - h / 2) + "h2.5v" + h + "h-2.5z";
        });
      }
      return d;
    }
    function show(key) {
      var ex = examples[key];
      fig.querySelector(".audit-kind").textContent = ex.kind;
      fig.querySelector(".audit-ticket").textContent = ex.text;
      fig.querySelectorAll(".r-ans b").forEach(function (b) { b.textContent = ex.answer; });
      fig.querySelectorAll(".fp-hex").forEach(function (c) { c.textContent = ex.fp.slice(0, 4) + " " + ex.fp.slice(4); });
      fig.querySelector("#fp-mark path").setAttribute("d", stripe(ex.fp));
    }

    function state(el, s) {
      el.classList.remove("pre", "wait", "going");
      if (s) el.classList.add(s);
    }
    function tick() {
      if (timer || !running || !visible || document.hidden || at >= steps.length) return;
      timer = setTimeout(function () {
        timer = null;
        steps[at++][1]();
        tick();
      }, steps[at][0]);
    }
    function halt() { if (timer) { clearTimeout(timer); timer = null; } }
    function start() {
      halt();
      running = true;
      btn.setAttribute("aria-disabled", "true");
      label.textContent = "Replaying";
      rows.forEach(function (r) { state(r, "wait"); });
      state(verdict, "wait");
      steps = [];
      rows.forEach(function (r, i) {
        steps.push([i ? 1050 : 500, function () { state(r, "going"); }]);
        steps.push([650, function () { state(r, null); }]);
      });
      steps.push([1100, finish]);
      if (auto) steps.push([4500, advance]);
      at = 0;
      tick();
    }
    function advance() {
      var i = 0;
      radios.forEach(function (r, j) { if (r.checked) i = j; });
      var n = radios[(i + 1) % radios.length];
      n.checked = true;
      show(n.value);
      start();
    }
    function finish() {
      running = auto; // keep ticking toward the next example while cycling
      state(verdict, null);
      // Refill the status line so screen readers announce it.
      if (!auto) {
        verdict.textContent = "";
        setTimeout(function () { verdict.textContent = said; }, 60);
      }
      btn.removeAttribute("aria-disabled");
      label.textContent = "Replay again";
    }

    fig.classList.add("live");
    btn.hidden = false;
    if (domains) {
      domains.hidden = false;
      domains.addEventListener("focusin", function () { auto = false; });
      domains.addEventListener("change", function (e) {
        auto = false;
        show(e.target.value);
        played = true;
        if (still.matches) {
          halt();
          running = false;
          rows.concat(verdict).forEach(function (el) { state(el, null); });
          btn.removeAttribute("aria-disabled");
          label.textContent = "Replay again";
        } else start();
      });
    }
    btn.addEventListener("click", function () {
      if (btn.getAttribute("aria-disabled") === "true") return;
      auto = false;
      played = true;
      start();
    });
    if (still.matches || !("IntersectionObserver" in window)) {
      rows.concat(verdict).forEach(function (el) { state(el, null); });
      played = true;
      visible = true;
    } else {
      rows.concat(verdict).forEach(function (el) { state(el, "wait"); });
    }
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (es) {
        visible = es[0].isIntersecting;
        if (visible && !played) { played = true; start(); }
        else if (visible) tick();
        else halt();
      }, { threshold: 0.35 }).observe(box);
    }
    document.addEventListener("visibilitychange", function () { if (document.hidden) halt(); else tick(); });
  }
})();
