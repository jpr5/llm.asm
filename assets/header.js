// The header's menu, on every page (header.css has the layout)
(function () {
  "use strict";
  // Nav: a <details> menu below 1200px, where the ten links don't fit on one
  // line beside the brand; always open from 1200px up. Keep in step with header.css.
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
})();
