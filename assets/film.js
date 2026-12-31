// The film at the top of the front page: one made-up case, four computers, first with vLLM, then with llama.cpp, then with TIE.
// Every answer is a recorded one (scripts/flip in the repository has the cases, the answers and how to repeat them).
// It plays through the cases until somebody picks one, stops off screen, and with reduced motion shows the last picture only.
// Without this script the picture in the page stays: TIE's answers for the first case.
(function () {
  var root = document.querySelector(".film");
  if (!root) return;
  var svg = root.querySelector(".film-screen"), tabs = root.querySelector(".film-cases");
  var LEN = 26, TIE = 12.4, STILL = 16.5;
  // a case with vLLM has that part first: AHEAD seconds of its own, then the rest from its second JOIN on
  var AHEAD = 8.8, JOIN = 1;
  var RED = "#c8323a", GREEN = "#1f8a5b", EMBER = "#e8803a", LINE = "#3a404b", EDGE = "#4a515e", INK = "#e9ebef", MUTE = "#9aa1ad", DARK = "#12151b";
  var UNITS = ["Intel", "AMD", "ARM", "NVIDIA GPU"];
  // when each computer has its answer: at first, with TIE, and asked again later
  var ON = [[2.2, 3.3, 4.4, 5.5], [14, 14.35, 14.7, 15.05], [22.4, 22.55, 22.7, 22.85]];

  function clamp(x, a, b) { return Math.min(b, Math.max(a, x)); }
  function part(t, from, length) { var x = clamp((t - from) / length, 0, 1); return x < 0.5 ? 2 * x * x : 1 - Math.pow(2 - 2 * x, 2) / 2; }
  function text(x, y, words, size, o) {
    o = o || {};
    return '<text x="' + x + '" y="' + y + '" font-size="' + size + '" font-family="' + (o.mono ? "'JetBrains Mono',monospace" : "Inter,sans-serif") + '" font-weight="' + (o.weight || 400) +
      '" fill="' + (o.fill || INK) + '" text-anchor="' + (o.anchor || "start") + '"' + (o.opacity != null ? ' opacity="' + o.opacity + '"' : "") + ">" + words + "</text>";
  }
  function box(x, y, w, h, fill, line, width) {
    return '<rect x="' + x + '" y="' + y + '" width="' + w + '" height="' + h + '" fill="' + fill + '" stroke="' + (line || LINE) + '" stroke-width="' + (width == null ? 2 : width) + '"/>';
  }

  // The drawing under a record: a scale with a mark, or a heart's rhythm
  function scale(o) {
    return function (x, y, w, t) {
      var at = function (v) { return x + w * (v - o.from) / (o.to - o.from); }, pulse = 0.5 + 0.5 * Math.sin(t * 4), s = "";
      for (var v = o.from; v <= o.to; v += o.step) s += '<path d="M' + at(v) + " " + (y + 92) + 'v9" stroke="#7d8593" stroke-width="2"/>';
      s = text(x, y + 22, o.label, 23, { fill: MUTE }) + box(x, y + 46, w, 38, "#1b1f27", EDGE) +
        '<rect x="' + x + '" y="' + (y + 46) + '" width="' + (at(o.value) - x) + '" height="38" fill="#aeb5c0"/>' + s;
      if (o.value > o.mark) s += '<rect x="' + at(o.mark) + '" y="' + (y + 46) + '" width="' + (at(o.value) - at(o.mark)) + '" height="38" fill="' + EMBER + '"/>';
      s += '<path d="M' + at(o.mark) + " " + (y + 34) + 'v66" stroke="' + EMBER + '" stroke-width="' + (3 + pulse * 2) + '"/>';
      return s + text(x, y + 138, o.first, 23, { fill: MUTE }) + (o.last ? text(x + w, y + 138, o.last, 23, { fill: MUTE, anchor: "end" }) : "") +
        text(at(o.mark), y + 138, o.name, 23, { fill: EMBER, weight: 600, anchor: "middle" });
    };
  }
  function beat(u) {
    u = u - Math.floor(u);
    function bump(c, w, a) { return a * Math.exp(-Math.pow((u - c) / w, 2)); }
    return bump(0.2, 0.03, 0.16) - bump(0.315, 0.011, 0.2) + bump(0.345, 0.013, 1) - bump(0.38, 0.013, 0.32) + bump(0.47, 0.05, 0.22) + bump(0.6, 0.06, 0.34);
  }
  function rhythm(x, y, w, t) {
    y += 4;
    var h = 142, grid = "", d = "", head = (t * 150) % w, i;
    function level(at) { return y + h * 0.66 - beat(at / 118 + 9) * h * 0.52; }
    for (i = 0; i <= w; i += 26) grid += "M" + (x + i) + " " + y + "v" + h;
    for (i = 0; i <= h; i += 26) grid += "M" + x + " " + (y + i) + "h" + w;
    var gap = true;
    for (i = 0; i <= w; i += 2) {
      if (i > head && i < head + 34) { gap = true; continue; }
      d += (gap ? "M" : "L") + (x + i) + " " + level((i > head ? i - w : i) - head + t * 150).toFixed(1);
      gap = false;
    }
    return '<path d="' + grid + '" stroke="#262b34" stroke-width="1.5"/><path d="' + d + '" fill="none" stroke="#dfe3ea" stroke-width="3" stroke-linejoin="round"/>' +
      '<circle cx="' + (x + head) + '" cy="' + level(t * 150) + '" r="5" fill="#fff"/>';
  }

  // a page of the contract; the clause that somebody changed is marked
  function contract(clause) { return function (x, y, w, t) {
    var pulse = 0.5 + 0.5 * Math.sin(t * 4), h;
    function lines(top, widths, color) { return widths.map(function (k, n) { return '<path d="M' + (x + 26) + " " + (top + n * 15) + "h" + (w - 52) * k + '" stroke="' + color + '" stroke-width="5"/>'; }).join(""); }
    h = lines(y - 4, [1, 0.86], "#4a515e") + lines(y + 134, [0.97, 0.6], "#4a515e");
    h += '<rect x="' + x + '" y="' + (y + 28) + '" width="' + w + '" height="86" fill="#2a2119" stroke="' + EMBER + '" stroke-width="' + (2 + pulse * 2) + '"/><rect x="' + x + '" y="' + (y + 28) + '" width="8" height="86" fill="' + EMBER + '"/>';
    return h + text(x + 26, y + 62, clause, 25, { weight: 600 }) + text(x + 26, y + 95, "Not our template\u2019s wording", 23, { fill: "#ffb27c" });
  }; }

  // right: which of the four gave the answer that TIE gives, with llama.cpp; vllm: the same with vLLM; code: how the SHA-256 of TIE's text starts
  var CASES = [
    { tab: "Aircraft", head: "Line maintenance", id: "Note 7468", yes: "Ground it", no: "Safe to fly", vllm: [0, 0, 1, 0], right: [0, 0, 1, 1], code: "6cc8 d484 c251",
      rows: [["Engine 1", "Fan blade nick"], ["Measured", "104% of the limit"], ["Seen before", "Twice this month"], ["Action taken", "None yet"], ["Departs in", "25 minutes"]],
      draw: scale({ from: 60, to: 110, step: 5, value: 104, mark: 100, name: "Limit", label: "Nick in the fan blade, engine 1", first: "60%" }),
      first: ["One aircraft. One AI. Four computers.", "vLLM: three say safe to fly. One says ground it."],
      lines: ["The same four computers, with llama.cpp.", "Two say safe to fly. Two say ground it.", "Would you get on?", "The investigator asks why. Run it again."] },
    { tab: "Hospital", head: "Emergency department", id: "Triage note 11852", yes: "Send home", no: "Treat now", vllm: [0, 0, 1, 0], right: [0, 1, 1, 0], code: "0f25 bca3 2e38",
      rows: [["Complaint", "Stomach pain"], ["How long", "4 days, gone now"], ["Pain", "0 of 10"], ["Exam", "Normal"], ["History", "Anxiety"]],
      draw: rhythm,
      first: ["One patient. One AI. Four computers.", "vLLM: three say treat now. One says send home."],
      lines: ["The same four computers, with llama.cpp.", "Two say treat now. Two say send home.", "Which computer is on duty tonight?", "The review board asks why. Run it again."] },
    { tab: "Legal", head: "Contract review", id: "Contract 30462", yes: "Sign", no: "Send to legal", vllm: [0, 1, 0, 1], right: [0, 1, 0, 1], code: "4b8c 2b0b c079",
      rows: [["Contract", "Raw materials"], ["Value", "$103,000 a year"], ["Renews itself", "No"], ["Liability", "Up to 1 year of fees"], ["Changed", "Notice period"]],
      draw: contract("Notice period"),
      first: ["One contract. One AI. Four computers.", "vLLM: two say sign. Two say send it to legal."],
      lines: ["The same four computers, with llama.cpp.", "Again two against two.", "Would you put your name on it?", "Your lawyer asks why. Run it again."] },
    { tab: "Loan", head: "Consumer lending", id: "Application 40808", yes: "Deny", no: "Approve", vllm: [1, 0, 0, 1], right: [1, 1, 1, 0], code: "e134 49e3 d07a",
      rows: [["Purpose", "Wedding"], ["Amount", "$11,500"], ["Income", "$3,150 a month"], ["Same job", "4 years"], ["Late payments", "None"]],
      draw: scale({ from: 300, to: 850, step: 50, value: 622, mark: 622, name: "622", label: "Credit score", first: "300", last: "850" }),
      first: ["One applicant. One AI. Four computers.", "vLLM: two approve. Two deny."],
      lines: ["The same four computers, with llama.cpp.", "Three deny. One approves.", "Which one do you put in the letter?", "The auditor asks why. Run it again."] }
  ];

  // Two layouts: side by side, and for a phone the record on top of the computers
  var WIDE = { w: 1200, h: 800, frame: [24, 52, 1152, 612], rec: [52, 112, 392], top: 112, step: 132, unit: 508, plate: 852, plateW: 296, big: 36, line: [600, 732, 43, 0], note: 778, bus: 476, from: [444, 366] };
  var TALL = { w: 680, h: 1290, frame: [16, 44, 648, 1086], rec: [44, 92, 592], top: 632, step: 122, unit: 64, plate: 404, plateW: 232, big: 31, line: [340, 1194, 36, 27], note: 1272, bus: 44, from: [44, 600] };
  var L = WIDE, now = CASES[0], H = 112;

  function computer(i, t, vllm) {
    var x = L.unit, y = L.top + i * L.step, tie = t >= TIE + 0.15 + i * 0.17, k, q;
    var h = box(x, y, 328, H, "#1b1f27", EDGE) + box(x, y, 16, H, "#262b35", EDGE, 1.5) + box(x + 312, y, 16, H, "#262b35", EDGE, 1.5);
    [x + 8, x + 320].forEach(function (a) { [y + 16, y + H - 16].forEach(function (b) { h += '<circle cx="' + a + '" cy="' + b + '" r="4" fill="#0c0e12" stroke="#5b6371" stroke-width="1.5"/>'; }); });
    if (i < 3) for (k = 0; k < 4; k++) h += box(x + 30 + k * 35, y + 58, 29, 40, DARK, EDGE, 1.5) + '<path d="M' + (x + 35 + k * 35) + " " + (y + 66) + 'h19" stroke="#5b6371" stroke-width="2"/>';
    else {
      h += box(x + 30, y + 56, 134, 45, DARK, EDGE, 1.5);
      for (q = 0; q < 15; q++) h += '<path d="M' + (x + 38 + q * 8.4) + " " + (y + 62) + 'v33" stroke="' + EDGE + '" stroke-width="2"/>';
    }
    var busy = ON.some(function (on) { return t > on[i] - 0.75 && t < on[i]; });
    h += text(x + 30, y + 39, UNITS[i], 27, { weight: 600 });
    h += '<rect x="' + (x + 252) + '" y="' + (y + 22) + '" width="46" height="10" fill="' + (busy ? (Math.floor(t * 4) % 2 ? EMBER : "#5a3a22") : tie ? GREEN : EDGE) + '"/>';
    return h + box(x + 176, y + 54, 126, 48, tie ? EMBER : "#2b313c", tie ? EMBER : EDGE, tie ? 0 : 1.5) + text(x + 239, y + 86, tie ? "TIE" : vllm ? "vLLM" : "llama.cpp", 24, { weight: tie ? 700 : 600, anchor: "middle", fill: tie ? "#16100b" : INK });
  }
  function answer(i, t, vllm) {
    var x = L.plate, w = L.plateW, y = L.top + i * L.step, tie = t >= TIE, at = t >= ON[2][i] - 0.75 ? ON[2][i] : tie ? ON[1][i] : ON[0][i];
    var p = clamp((t - at + 0.75) / 0.75, 0, 1), good = tie || (vllm ? now.vllm : now.right)[i], h = box(x, y, w, H, DARK, EDGE);
    if (t < at) return p > 0 ? h + '<rect x="' + (x + 1) + '" y="' + (y + H - 9) + '" width="' + (w - 2) * p + '" height="8" fill="' + EMBER + '"/>' + text(x + 20, y + 64, "Deciding", 26, { fill: MUTE }) : h;
    h += '<rect x="' + x + '" y="' + y + '" width="' + w + '" height="' + H + '" fill="' + (good ? GREEN : RED) + '" opacity="' + clamp((t - at) / 0.18, 0, 1) + '"/>';
    h += text(x + 20, y + (tie ? 50 : 67), good ? now.yes : now.no, L.big, { weight: 700, fill: "#fff" });
    return tie ? h + text(x + 20, y + 88, now.code, L === WIDE ? 24 : 21, { mono: true, fill: "#d5efe2" }) : h;
  }
  function record(t) {
    var x = L.rec[0], y = L.rec[1], w = L.rec[2];
    var h = '<g opacity="' + part(t, 0.1, 0.5) + '">' + box(x, y, w, 508, "#e8eaee", "#e8eaee", 0) + '<rect x="' + x + '" y="' + y + '" width="' + w + '" height="82" fill="#2b313c"/>' +
      text(x + 20, y + 36, now.head, 26, { weight: 600 }) + text(x + 20, y + 67, now.id, 23, { fill: "#b9bfc9" });
    now.rows.forEach(function (r, i) {
      var ry = y + 124 + i * 42;
      h += text(x + 20, ry, r[0], 24, { fill: "#5b6371" }) + text(x + w - 20, ry, r[1], 24, { weight: 600, fill: "#14171d", anchor: "end" }) + '<path d="M' + (x + 20) + " " + (ry + 14) + "h" + (w - 40) + '" stroke="#c6cbd3" stroke-width="1.5"/>';
    });
    return h + box(x, y + 318, w, 190, DARK, DARK, 0) + now.draw(x + 20, y + 338, w - 40, t) + "</g>";
  }
  // the lines from the record to the computers, and the case on its way
  function feed(t) {
    var x0 = L.from[0], y0 = L.from[1], bus = L.bus, end = L.unit, mid = function (i) { return L.top + i * L.step + H / 2; };
    var h = '<path d="M' + x0 + " " + y0 + "H" + bus + "M" + bus + " " + Math.min(y0, mid(0)) + "V" + mid(3) + '" stroke="' + EDGE + '" stroke-width="3" fill="none"/>';
    for (var i = 0; i < 4; i++) {
      var y = mid(i), a = Math.abs(bus - x0), b = Math.abs(y - y0), all = a + b + end - bus;
      h += '<path d="M' + bus + " " + y + "H" + end + '" stroke="' + EDGE + '" stroke-width="3"/>';
      ON.forEach(function (on) {
        var p = (t - on[i] + 1.25) / 0.55, d = p * all;
        if (p <= 0 || p >= 1) return;
        var px = d < a ? x0 + d : d < a + b ? bus : bus + d - a - b, py = d < a ? y0 : d < a + b ? y0 + (y > y0 ? 1 : -1) * (d - a) : y;
        h += '<rect x="' + (px - 8) + '" y="' + (py - 8) + '" width="16" height="16" fill="' + EMBER + '"/>';
      });
    }
    return h;
  }
  function wrapped(x, y, words, size, most, opacity) {
    var o = { weight: 600, anchor: "middle", opacity: opacity };
    if (!most || words.length <= most) return text(x, y, words, size, o);
    var cut = words.lastIndexOf(" ", most), stopAt = words.lastIndexOf(". ", most);
    if (stopAt > 8) cut = stopAt + 1;
    return text(x, y - 22, words.slice(0, cut), size, o) + text(x, y + 22, words.slice(cut + 1), size, o);
  }
  function draw(t) {
    var all = length(), end = t, vllm = !!now.vllm && t < AHEAD;
    if (now.vllm && !vllm) t += JOIN - AHEAD;
    var f = L.frame, out = part(t, 17.6, 0.5) * (1 - part(t, 21.1, 0.4)), small = L === WIDE ? 27 : 25;
    var h = '<rect width="' + L.w + '" height="' + L.h + '" fill="#111318"/>' + box(f[0], f[1], f[2], f[3], "#15181e", out > 0.02 ? EMBER : "#5b6371", 3 + out * 3);
    var right = f[0] + f[2] - 32, rw = L === WIDE ? 302 : 280;
    h += '<rect x="' + (f[0] + 20) + '" y="' + (f[1] - 18) + '" width="' + (L === WIDE ? 196 : 182) + '" height="38" fill="#111318"/>' + text(f[0] + 32, f[1] + 10, "Your network", small, { weight: 600 });
    h += '<rect x="' + (right - rw + 12) + '" y="' + (f[1] - 18) + '" width="' + rw + '" height="38" fill="#111318"/>' + text(right, f[1] + 10, "Sent outside: 0 bytes", small, { weight: 600, anchor: "end", fill: out > 0.02 ? "#ffb27c" : INK });
    h += record(now.vllm && !vllm ? t + 1 : t) + feed(t);
    for (var i = 0; i < 4; i++) h += computer(i, t, vllm) + answer(i, t, vllm);
    if (t > TIE && t < TIE + 1) h += '<path d="M' + (L.unit - 14) + " " + (L.top - 14 + (t - TIE) * 4 * L.step) + "h" + (L.plate + L.plateW - L.unit + 28) + '" stroke="' + EMBER + '" stroke-width="5"/>';
    var said = vllm ? [[0.3, now.first[0]], [5.8, now.first[1]]] : [[now.vllm ? JOIN : 0.3, now.lines[0]], [5.8, now.lines[1]], [9.2, now.lines[2]], [TIE, "The same four computers, with TIE."], [15.3, "One answer. The one you tested."], [17.7, "Nothing leaves your network."], [21.2, now.lines[3]], [23.2, "Same answer, byte for byte."]];
    var line = [0, ""];
    said.forEach(function (s) { if (t >= s[0]) line = s; });
    h += wrapped(L.line[0], L.line[1], line[1], L.line[2], L.line[3], part(t, line[0], 0.25));
    if (t > 2.2) h += text(L.line[0], L.note, t >= TIE ? "The same model, on TIE." : vllm ? "Real vLLM answers." : "Real llama.cpp answers.", L === WIDE ? 24 : 22, { anchor: "middle", fill: MUTE, opacity: part(t, t < TIE ? 2.2 : TIE, 0.4) });
    var fade = Math.max(1 - part(end, 0, 0.35), part(end, all - 0.4, 0.4));
    if (fade > 0) h += '<rect width="' + L.w + '" height="' + L.h + '" fill="#111318" opacity="' + fade + '"/>';
    svg.innerHTML = h;
  }

  var still = window.matchMedia("(prefers-reduced-motion: reduce)"), narrow = window.matchMedia("(max-width: 599px)");
  var t = 0, playing = !still.matches, seen = false, last = 0, picked = false, asked = 0;
  function length() { return now.vllm ? LEN + AHEAD - JOIN : LEN; }
  function rest() { return now.vllm ? STILL + AHEAD - JOIN : STILL; }
  function fit() { L = narrow.matches ? TALL : WIDE; svg.setAttribute("viewBox", "0 0 " + L.w + " " + L.h); draw(t); }
  function choose(i) {
    now = CASES[i];
    [].forEach.call(tabs.children, function (b, k) { b.setAttribute("aria-pressed", k === i ? "true" : "false"); });
  }
  function frame(n) {
    asked = 0;
    if (!playing || !seen) return;
    t += Math.min(0.1, (n - last) / 1000); last = n;
    if (t >= length()) { t = 0; if (!picked) choose((CASES.indexOf(now) + 1) % CASES.length); }
    draw(t); go();
  }
  function go() { if (!asked && playing && seen) asked = requestAnimationFrame(frame); }
  CASES.forEach(function (c, i) {
    var b = document.createElement("button");
    b.type = "button"; b.textContent = c.tab;
    b.addEventListener("click", function () { picked = true; choose(i); t = playing ? 0 : rest(); draw(t); });
    tabs.appendChild(b);
  });
  tabs.hidden = false;
  choose(0); if (!playing) t = rest(); fit();
  narrow.addEventListener("change", fit);
  new IntersectionObserver(function (e) { seen = e[0].isIntersecting; last = performance.now(); go(); }, { threshold: 0.25 }).observe(root);
  root.film = { seek: function (x, i, tall) { playing = false; if (i != null) choose(i); if (tall != null) L = tall ? TALL : WIDE; t = x; fit(); } };
})();
