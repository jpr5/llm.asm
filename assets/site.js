// trustedinference.ai shared script for / and /developers/: model picker, copy buttons, the hero replay
(function () {
  "use strict";

  // Model picker: rebuild the docker line.
  var model = document.getElementById("model");
  var exact = document.getElementById("exact");
  var run = document.getElementById("run-cmd");
  function buildCmd() {
    var opt = model.options[model.selectedIndex];
    var parts = ["docker run --rm -p 127.0.0.1:8080:8080 -e NO_API_KEY=1"];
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
})();
