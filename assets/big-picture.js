// The "Big Picture" pop-up beside the roadmap. #big-picture in the address
// opens it, so a link to it works, and the Back button closes it. Without this
// script big-picture.css shows it in the page.
(function () {
  "use strict";
  var HASH = "#big-picture";
  var box = document.getElementById("big-picture");
  var link = document.querySelector(".bp-open");
  if (!box || !link || !box.showModal) return;
  document.documentElement.classList.add("js");
  link.setAttribute("aria-haspopup", "dialog");

  function show() {
    if (box.open) return;
    box.showModal();
    box.scrollTop = 0;
  }
  function sync() {
    if (location.hash === HASH) show();
    else if (box.open) box.close();
  }

  link.addEventListener("click", function (e) {
    if (e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    history.pushState({ bigPicture: true }, "", HASH);
    show();
  });
  window.addEventListener("popstate", sync);
  window.addEventListener("hashchange", sync);

  // Close, Escape and a click outside all end here.
  box.addEventListener("close", function () {
    link.focus({ preventScroll: true });
    if (location.hash !== HASH) return;
    if (history.state && history.state.bigPicture) history.back();
    else history.replaceState(null, "", location.pathname + location.search);
  });
  box.querySelector(".bp-close").addEventListener("click", function () { box.close(); });
  var outside = false;
  function isOutside(e) {
    var r = box.getBoundingClientRect();
    return e.target === box && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom);
  }
  box.addEventListener("pointerdown", function (e) { outside = isOutside(e); });
  box.addEventListener("click", function (e) { if (outside && isOutside(e)) box.close(); });

  if (location.hash === HASH) {
    document.getElementById("roadmap").scrollIntoView({ behavior: "instant" });
    show();
  }
})();
