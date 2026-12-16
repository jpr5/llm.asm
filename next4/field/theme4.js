// /next4/field/ preview: light and dark. With no saved choice the page follows
// the system (prefers-color-scheme, in theme4.css). The switch in the nav sets
// data-theme on <html> and keeps the choice in localStorage. This file loads
// in <head>, before the page paints, so a saved choice never flashes the other
// theme first. It tells the field when the theme changes ('themechange').
(function () {
  "use strict";
  var KEY = "tie-theme";
  var root = document.documentElement;
  var sys = window.matchMedia("(prefers-color-scheme: dark)");
  var saved = null;
  try { saved = localStorage.getItem(KEY); } catch (e) { saved = null; }
  if (saved === "dark" || saved === "light") root.setAttribute("data-theme", saved);

  function current() { return root.getAttribute("data-theme") || (sys.matches ? "dark" : "light"); }

  document.addEventListener("DOMContentLoaded", function () {
    var btn = document.querySelector(".theme-switch");
    var metas = [].slice.call(document.querySelectorAll('meta[name="theme-color"]'));
    function paint() {
      var dark = current() === "dark";
      if (btn) btn.setAttribute("aria-pressed", dark ? "true" : "false");
      // the browser's own chrome follows the page, not only the system
      metas.forEach(function (m) { m.setAttribute("content", dark ? "#13131c" : "#f9fafd"); });
    }
    paint();
    if (sys.addEventListener) sys.addEventListener("change", paint);
    if (!btn) return;
    btn.hidden = false;
    btn.addEventListener("click", function () {
      var next = current() === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem(KEY, next); } catch (e) { /* private mode: the choice lasts for this page */ }
      paint();
      document.dispatchEvent(new CustomEvent("themechange", { detail: next }));
    });
  });
})();
