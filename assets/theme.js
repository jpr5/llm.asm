// light and dark: the page follows the system (prefers-color-scheme, in
// theme.css). This file loads in <head>, before the page paints. It keeps the
// browser's own chrome in step with the page (the field follows the system
// itself). A choice saved by the old switch is cleared.
(function () {
  "use strict";
  var root = document.documentElement;
  var sys = window.matchMedia("(prefers-color-scheme: dark)");
  try { localStorage.removeItem("tie-theme"); } catch (e) { /* no storage: nothing saved */ }
  root.removeAttribute("data-theme");

  document.addEventListener("DOMContentLoaded", function () {
    var metas = [].slice.call(document.querySelectorAll('meta[name="theme-color"]'));
    function paint() {
      var dark = sys.matches;
      metas.forEach(function (m) { m.setAttribute("content", dark ? "#13131c" : "#f9fafd"); });
    }
    paint();
    if (sys.addEventListener) sys.addEventListener("change", paint);
    else if (sys.addListener) sys.addListener(paint);
  });
})();
