// trustedinference.ai /next3/: model picker, copy buttons, the hero account, the nav menu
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

  // Hero: tickets routed inside the buyer's account, at the pace we measured
  // (one 8-vCPU server, 0.293 tickets a second). The day's count runs from
  // midnight Pacific. Without the script the box shows one routed ticket.
  var acct = document.querySelector(".acct");
  if (acct) heroAccount(acct);

  function heroAccount(fig) {
    var RATE = 0.293, STEP = 1000 / RATE;
    var SHARE = { Billing: 0.34, Shipping: 0.27, Accounts: 0.21, Technical: 0.18 };
    var TICKETS = [
      ["I was charged twice for order 4471. Please refund one of them.", "Billing"],
      ["The tracking page has said \u2018label created\u2019 for six days.", "Shipping"],
      ["The password reset email never arrives, so I can\u2019t sign in.", "Accounts"],
      ["Exporting to CSV times out on anything over 10,000 rows.", "Technical"],
      ["Can you send an invoice with our VAT number on it?", "Billing"],
      ["The box arrived crushed and the lamp inside is broken.", "Shipping"],
      ["Please give two people on our team admin access.", "Accounts"],
      ["Sync stopped working after yesterday\u2019s app update.", "Technical"],
      ["Our card expired. How do I update it before we renew?", "Billing"],
      ["I moved last week. Can you change the delivery address?", "Shipping"]
    ];
    var box = fig.querySelector(".acct-box");
    var body = fig.querySelector(".t-body");
    var text = fig.querySelector(".t-text");
    var route = fig.querySelector(".t-route");
    var routeTo = route.querySelector("strong");
    var totalN = fig.querySelector(".total-n");
    var totalText = fig.querySelector(".total-text");
    var pause = fig.querySelector(".acct-pause");
    var clouds = fig.querySelector(".acct-clouds");
    var where = document.getElementById("acct-where");
    var noun = fig.querySelector(".noun");
    var queues = {};
    fig.querySelectorAll(".queues li").forEach(function (li) { queues[li.dataset.q] = { li: li, n: li.querySelector(".q-n"), count: 0 }; });
    var still = window.matchMedia("(prefers-reduced-motion: reduce)");
    var fmt = new Intl.NumberFormat("en-US");

    // Seconds since midnight, Pacific.
    function pacificSeconds() {
      var parts = new Intl.DateTimeFormat("en-US", { timeZone: "America/Los_Angeles", hour: "numeric", minute: "numeric", second: "numeric", hourCycle: "h23" }).formatToParts(new Date());
      var get = function (t) { return +(parts.filter(function (p) { return p.type === t; })[0] || { value: 0 }).value; };
      return get("hour") * 3600 + get("minute") * 60 + get("second");
    }
    var total = Math.floor(pacificSeconds() * RATE);
    var given = 0;
    Object.keys(SHARE).forEach(function (q, i, all) {
      var c = i === all.length - 1 ? total - given : Math.round(total * SHARE[q]);
      queues[q].count = c; given += c;
    });
    function paint() {
      totalN.textContent = fmt.format(total);
      Object.keys(queues).forEach(function (q) { queues[q].n.textContent = fmt.format(queues[q].count); });
    }
    totalText.textContent = "routed since midnight Pacific by one 8-vCPU server";
    paint();

    // The cloud switch only renames the boundary: the account is the buyer's either way.
    clouds.hidden = false;
    clouds.querySelectorAll("button").forEach(function (btn) {
      btn.addEventListener("click", function () {
        clouds.querySelectorAll("button").forEach(function (b) { b.setAttribute("aria-pressed", b === btn ? "true" : "false"); });
        where.textContent = btn.dataset.cloud;
        noun.textContent = btn.dataset.noun;
      });
    });

    var i = 0, timer = null, playing = false, visible = true;
    function hit(q) {
      Object.keys(queues).forEach(function (k) { queues[k].li.classList.toggle("hit", k === q); });
    }
    hit("Billing");
    function show(t, animate) {
      text.textContent = "\u201c" + t[0] + "\u201d";
      routeTo.textContent = t[1];
      if (!animate) { route.classList.remove("waiting"); land(t[1]); return; }
      route.classList.add("waiting");
      hit(null);
      setTimeout(function () { route.classList.remove("waiting"); land(t[1]); }, 1100);
    }
    function land(q) {
      queues[q].count++; total++;
      hit(q); paint();
    }
    function next() {
      i = (i + 1) % TICKETS.length;
      var t = TICKETS[i];
      if (still.matches) { show(t, false); return; }
      body.classList.add("leaving");
      setTimeout(function () {
        body.classList.remove("leaving");
        body.classList.add("arriving");
        show(t, true);
        requestAnimationFrame(function () { requestAnimationFrame(function () { body.classList.remove("arriving"); }); });
      }, 350);
    }
    function run() {
      var on = playing && visible && !document.hidden;
      if (on && !timer) timer = setInterval(next, STEP);
      if (!on && timer) { clearInterval(timer); timer = null; }
    }
    function setPlaying(p) {
      playing = p;
      pause.textContent = p ? "Pause" : "Play";
      pause.setAttribute("aria-pressed", p ? "false" : "true");
      run();
    }
    fig.classList.add("live");
    pause.hidden = false;
    pause.addEventListener("click", function () { setPlaying(!playing); });
    document.addEventListener("visibilitychange", run);
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (es) { visible = es[0].isIntersecting; run(); }).observe(box);
    }
    // With reduced motion it waits for Play, and tickets swap without movement.
    setPlaying(!still.matches);
  }
})();
