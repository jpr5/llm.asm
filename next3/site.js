// trustedinference.ai /next3/: model picker, copy buttons, the hero reply, the nav menu
(function () {
  "use strict";

  // Nav: a <details> menu on small screens, always open from 900px up.
  var menu = document.querySelector(".nav-menu");
  var wide = window.matchMedia("(min-width: 900px)");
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

  // Hero reply: the recorded answer appears word by word once, when motion is allowed.
  var reply = document.querySelector(".ask-reply");
  var still = window.matchMedia("(prefers-reduced-motion: reduce)");
  if (reply && !still.matches) {
    var words = reply.textContent.split(/(\s+)/);
    reply.textContent = "";
    var n = 0;
    words.forEach(function (w) {
      if (/^\s+$/.test(w) || w === "") { reply.appendChild(document.createTextNode(w)); return; }
      var span = document.createElement("span");
      span.className = "w";
      span.style.setProperty("--i", n++);
      span.textContent = w;
      reply.appendChild(span);
    });
    requestAnimationFrame(function () { requestAnimationFrame(function () { reply.classList.add("shown"); }); });
  }
})();
