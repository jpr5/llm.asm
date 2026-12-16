// the homepage's compute field (/field.js) as the ground
// the hero stands on, behind the copy and the audit replay. Adapted from
// an earlier field variant; nothing here is shared with them, and the
// live field.js is untouched.
//
// Pace: the field moves at the homepage's tempo. These are field.js's own
// numbers: lanes carry pulses at 2.2 to 5.2 cells a second (the shader), with
// 34 to 64 cells between pulses on a busy lane; about a third of the lanes are
// busy (field.js lights lanes where a hash passes 0.68, so 32%); a job lands
// every 5 to 10 seconds, its ring runs out at 7.5 cells a second; a pulse,
// a ring and the pointer raise blocks to full height; the camera follows the
// pointer by 0.14 rad of yaw and 1.8 cells of lift, easing at 0.9 a second.
//
// Look: in light mode the blocks are pale paper, lit in the lane's colour; in
// dark mode the field is the homepage's own: dark ground, idle blocks in their
// lane colour at low brightness, gold to blue across the lanes. The CSS says
// which (--field-look on the host) and gives the ground colour (--field-bg),
// and the scene is rebuilt when either changes (system theme, the nav toggle).
const PACE = {
  busy: 0.32, period: [34, 30], ring: 1, hs: 1, ambient: [5, 10, 0.55, 0.8], yaw: 0.14, lift: 1.8,
};
const FIELD_MODES = {
  // the floor under the whole hero, from 1000px wide
  ground: {
    grid: [72, 72], ramp: [1.75, 0.02], busy: PACE.busy, idle: 1, job: 1, ring: PACE.ring,
    ambient: PACE.ambient, click: true, idleLanes: true, spot: [0.04, 0.96, 0.8, 0.99], jobAmp: 1, pop: 1.1, hs: PACE.hs, period: PACE.period,
    light: [0.97, 0.885, 0.8], tint: 0.05, weights: [1.1, 0.95, 0.9, 1.2], fog: [34, 96],
    cam: { tx: 40, tz: 40, r: 46 * Math.SQRT2, y: 15, a: 1.25, fov: [0.62, 0.9], shift: -0.42, shiftX: 0.0, yaw: PACE.yaw, lift: PACE.lift },
    fadeB: 0,
    dark: { light: null, fog: [34, 112] },
  },
  // one column: a strip of floor between the copy and the replay box, looking down the lanes
  'ground-narrow': {
    grid: [40, 96], ramp: [2.4, 0.7], rampFit: 5.2, busy: PACE.busy, idle: 1, job: 1, ring: PACE.ring,
    ambient: PACE.ambient, click: true, idleLanes: true, spot: [0.1, 0.9, 0.35, 0.7], jobAmp: 1, pop: 1.1, hs: PACE.hs, period: PACE.period,
    light: [0.97, 0.885, 0.8], tint: 0.05, weights: [1.1, 0.95, 0.9, 1.2], fog: [24, 56],
    cam: { tx: 16, tz: 48, r: 22, y: 10, a: 1.0, fov: [0.42, 0.62], shift: 0.0, shiftX: 0, yaw: PACE.yaw, lift: PACE.lift * 0.5 },
    fadeB: 0,
    dark: { light: null, fog: [24, 60] },
  },
};

function createScene(canvas, pointer, M, bgc) {
  const gl = canvas.getContext('webgl', { antialias: true, alpha: false, depth: true, powerPreference: 'low-power' });
  if (!gl) return null;
  const [NX, NZ] = M.grid, N = NZ, RIPS = 8;
  const BG = `vec3(${bgc.map((v) => v.toFixed(4)).join(', ')})`;
  const f = (v) => Number(v).toFixed(4);
  // fog distances, how far a landing job jumps, and how tall anything lit grows
  // and the gap between pulses on a busy lane, in cells
  const FOG = M.fog || [34, 112], POP = M.pop || 0, HS = M.hs || 1, PER = M.period || [34, 30];
  // the light page's colouring, compiled in only for presets that ask for it
  const LIGHT = M.light ? `
  {
    vec4 wt = vec4(${M.weights.map(f).join(', ')});
    float lit = clamp(pulse * wt.x + ring * wt.y + lens * wt.z + run * wt.w, 0.0, 1.0);
    vec3 pale = mix(vec3(${f(M.light[0])}), hue, ${f(M.tint)} + 0.03 * swell);
    vec3 top = mix(pale, hue, lit);
    float shade = face < 0.5 ? 1.0 : (face < 1.5 ? ${f(M.light[1])} : ${f(M.light[2])});
    if (face > 0.5) shade *= mix(0.9, 1.0, a_corner.y);
    col = top * shade;
  }` : '';

  const vs = `
attribute vec3 a_corner;
attribute vec3 a_cell;
uniform mat4 u_mvp;
uniform vec3 u_eye;
uniform float u_t;
uniform float u_n;
uniform vec3 u_hover;
uniform vec4 u_rip[${RIPS}];
uniform float u_busy;
uniform float u_idle;
uniform float u_job;
uniform float u_ring;
uniform vec2 u_ramp;
varying vec3 v_col;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
vec3 ramp(float x) {
  x = clamp(x, 0.0, 1.0) * 5.0;
  vec3 c0 = vec3(0.949, 0.757, 0.306), c1 = vec3(0.933, 0.541, 0.235), c2 = vec3(0.886, 0.341, 0.298);
  vec3 c3 = vec3(0.706, 0.369, 0.659), c4 = vec3(0.541, 0.435, 0.878), c5 = vec3(0.357, 0.553, 0.937);
  if (x < 1.0) return mix(c0, c1, x);
  if (x < 2.0) return mix(c1, c2, x - 1.0);
  if (x < 3.0) return mix(c2, c3, x - 2.0);
  if (x < 4.0) return mix(c3, c4, x - 3.0);
  return mix(c4, c5, x - 4.0);
}
void main() {
  vec2 c = a_cell.xy;
  vec2 cc = c + 0.5;
  float face = a_cell.z;
  float lane = hash(vec2(c.y, 3.17));
  // u_busy < 0: the homepage's lanes; otherwise that share of lanes, picked
  // by a sequence the script can repeat to land jobs in the idle ones
  float busy = u_busy < 0.0 ? step(0.68, hash(vec2(c.y, 8.31))) : step(1.0 - u_busy, fract(c.y * 0.6180339 + 0.137));
  float speed = 2.2 + 3.0 * lane;
  float period = ${f(PER[0])} + ${f(PER[1])} * hash(vec2(c.y, 1.91));
  float since = mod(c.x + u_t * speed + lane * 211.0, period); // heads travel toward the viewer
  float pulse = busy * exp(-since * 0.16) * step(since, period);
  float swell = 0.5 + 0.5 * sin((c.x + c.y) * 0.09 - u_t * 0.22);
  float skyline = 0.12 + 0.42 * floor(hash(c) * 4.0) / 4.0 * hash(c + 7.3);

  // rings from jobs dropped into the field, and the patch each job keeps lit while it runs
  float ring = 0.0, run = 0.0, pop = 0.0;
  for (int i = 0; i < ${RIPS}; i++) {
    vec4 r = u_rip[i];
    float age = u_t - r.z;
    if (age > 0.0 && age < 12.0) {
      float d = distance(cc, r.xy);
      float front = (d - age * 7.5) / 2.6;
      // a click stores its strength negative: it sends out a ring only, as the
      // original homepage's did; a job also holds its patch lit while it runs
      ring += abs(r.w) * exp(-front * front) * exp(-age * 0.32) * (0.35 + 0.65 * exp(-d * 0.015));
      // a job takes a small block of idle cells, a few wide, and holds it lit while it runs
      vec2 jd = abs(cc - floor(r.xy) - 0.5);
      vec2 jh = vec2(1.0 + floor(fract(r.x * 0.37) * 3.0), 1.0 + floor(fract(r.y * 0.53) * 2.0));
      float cell = step(jd.x, jh.x - 0.5) * step(jd.y, jh.y - 0.5) * step(0.0, r.w);
      run += cell * smoothstep(0.0, 0.4, age) * (1.0 - smoothstep(4.0, 6.0, age));
      // as it lands, the job's blocks jump up and settle
      pop += cell * smoothstep(0.0, 0.12, age) * exp(-age * 2.4);
    }
  }
  run *= u_job;
  pop *= u_job;
  ring *= u_ring;
  // the blocks under the pointer
  vec2 dh = cc - u_hover.xy;
  float lens = u_hover.z * exp(-dot(dh, dh) / 30.0);

  float hgt = skyline + 0.14 * swell + ${f(HS)} * (1.9 * pulse + 1.3 * ring + 1.2 * lens + 0.8 * run + ${f(POP)} * pop);
  hgt = max(0.125, floor(hgt * 16.0 + 0.5) / 16.0);

  vec3 p = vec3(c.x + 0.11 + a_corner.x * 0.78, a_corner.y * hgt, c.y + 0.11 + a_corner.z * 0.78);
  gl_Position = u_mvp * vec4(p, 1.0);

  vec3 bg = ${BG};
  vec3 hue = ramp(c.y / u_n * u_ramp.x - u_ramp.y);
  // idle blocks carry their lane colour at low brightness, breathing with the swell
  vec3 idle = mix(vec3(0.15, 0.13, 0.22), hue, (0.42 + 0.16 * swell) * u_idle) * (0.7 + 0.22 * swell) * mix(0.55, 1.0, u_idle);
  float lit = clamp(pulse * 1.6 + ring * 1.5 + lens * 1.1 + run * 1.2, 0.0, 1.0);
  vec3 hot = hue * 1.18 + vec3(0.06, 0.04, 0.02);
  vec3 top = mix(idle, mix(hot, vec3(1.0, 0.96, 0.88), lit * lit * 0.28), lit);
  float shade = face < 0.5 ? 1.0 : (face < 1.5 ? mix(0.5, 0.8, lit) : mix(0.32, 0.62, lit));
  if (face > 0.5) shade *= 0.4 + 0.6 * a_corner.y;
  vec3 col = top * shade;${LIGHT}
  float dist = length(p - u_eye);
  float fog = smoothstep(${f(FOG[0])}, ${f(FOG[1])}, dist);
  v_col = mix(col, bg, fog);
}`;
  // The bottom edge can fade into the band at full resolution, on an eased curve.
  const fs = `
precision highp float;
varying vec3 v_col;
uniform float u_h;
uniform float u_fade;
void main() {
  vec3 bg = ${BG};
  float e = 1.0;
  if (u_fade > 0.0) {
    e = smoothstep(0.0, u_fade, gl_FragCoord.y / u_h);  // 0 at the bottom edge
    e = e * e * (3.0 - 2.0 * e);
  }
  gl_FragColor = vec4(mix(bg, v_col, e), 1.0);
}`;

  const sh = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  gl.useProgram(prog);

  // top face, the face toward -x, the face toward -z: the three a corner camera sees
  const faces = [
    [[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 0], [1, 1, 1], [0, 1, 1]],
    [[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 0], [0, 1, 1], [0, 0, 1]],
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0], [1, 1, 0], [0, 1, 0]],
  ];
  const data = new Float32Array(NX * NZ * 18 * 6);
  let o = 0;
  for (let j = 0; j < NZ; j++) for (let i = 0; i < NX; i++) for (let f = 0; f < 3; f++) for (const v of faces[f]) {
    data[o++] = v[0]; data[o++] = v[1]; data[o++] = v[2]; data[o++] = i; data[o++] = j; data[o++] = f;
  }
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  const aCorner = gl.getAttribLocation(prog, 'a_corner'), aCell = gl.getAttribLocation(prog, 'a_cell');
  gl.enableVertexAttribArray(aCorner); gl.vertexAttribPointer(aCorner, 3, gl.FLOAT, false, 24, 0);
  gl.enableVertexAttribArray(aCell); gl.vertexAttribPointer(aCell, 3, gl.FLOAT, false, 24, 12);
  const U = (n) => gl.getUniformLocation(prog, n);
  const uRamp = U('u_ramp'), uMvp = U('u_mvp'), uEye = U('u_eye'), uT = U('u_t'), uHover = U('u_hover'), uRip = U('u_rip'), uH = U('u_h');
  gl.uniform1f(U('u_n'), N);
  gl.uniform1f(U('u_busy'), M.busy);
  gl.uniform1f(U('u_idle'), M.idle);
  gl.uniform1f(U('u_job'), M.job);
  gl.uniform1f(U('u_ring'), M.ring);
  gl.uniform1f(U('u_fade'), M.fadeB);
  gl.enable(gl.DEPTH_TEST);
  gl.clearColor(bgc[0], bgc[1], bgc[2], 1);

  const perspective = (fovy, aspect, near, far) => {
    const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
  };
  const basis = (e, c, up) => {
    let zx = e[0] - c[0], zy = e[1] - c[1], zz = e[2] - c[2];
    let l = Math.hypot(zx, zy, zz); zx /= l; zy /= l; zz /= l;
    let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
    l = Math.hypot(xx, xy, xz); xx /= l; xy /= l; xz /= l;
    const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
    return [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]];
  };
  const lookAt = (e, b) => {
    const [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = b;
    return [xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
      -(xx * e[0] + xy * e[1] + xz * e[2]), -(yx * e[0] + yy * e[1] + yz * e[2]), -(zx * e[0] + zy * e[1] + zz * e[2]), 1];
  };
  const mul = (a, b) => {
    const r = new Array(16);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
      r[j * 4 + i] = a[i] * b[j * 4] + a[4 + i] * b[j * 4 + 1] + a[8 + i] * b[j * 4 + 2] + a[12 + i] * b[j * 4 + 3];
    }
    return r;
  };

  const C = M.cam, LENS_SHIFT = C.shift;
  let w = 1, h = 1, yaw = 0, lift = 0, clock = 14;
  let cam = null;                       // eye, basis, f, aspect of the last frame
  const hover = [NX / 2, NZ / 2, 0];            // smoothed ground point and strength
  const rips = new Float32Array(RIPS * 4);
  let ripNext = 0, nextAmbient = 1.2, lastDown = pointer.down;
  for (let i = 0; i < RIPS; i++) rips[i * 4 + 2] = -100;

  const camera = () => {
    const aspect = w / h;
    const fov = aspect < 1 ? C.fov[1] : C.fov[0];
    const target = [C.tx, 0, C.tz], a = Math.PI * C.a + yaw;
    const eye = [target[0] + Math.cos(a) * C.r, C.y + lift, target[2] + Math.sin(a) * C.r];
    return { eye, b: basis(eye, target, [0, 1, 0]), fov, aspect, f: 1 / Math.tan(fov / 2) };
  };
  // where the pointer meets the tops of the idle blocks, in cell units
  const ground = (px, py) => {
    if (!cam) return null;
    const nx = px * 2 - 1, ny = 1 - py * 2;
    const vx = (nx - C.shiftX) * cam.aspect / cam.f, vy = (ny + LENS_SHIFT) / cam.f;
    const [X, Y, Z] = cam.b;
    const dx = vx * X[0] + vy * Y[0] - Z[0], dy = vx * X[1] + vy * Y[1] - Z[1], dz = vx * X[2] + vy * Y[2] - Z[2];
    if (dy > -1e-3) return null;
    const s = (0.35 - cam.eye[1]) / dy;
    const gx = cam.eye[0] + s * dx, gz = cam.eye[2] + s * dz;
    if (gx < -2 || gz < -2 || gx > NX + 2 || gz > NZ + 2) return null;
    return [gx, gz];
  };
  const drop = (x, z, amp) => {
    const k = ripNext * 4; ripNext = (ripNext + 1) % RIPS;
    rips[k] = x; rips[k + 1] = z; rips[k + 2] = clock; rips[k + 3] = amp;
  };
  // the same lane sequence as the shader's, to put jobs in lanes with no work
  const idleLane = (j) => (j * 0.6180339 + 0.137) % 1 < 1 - M.busy;
  // a point on the ground near the middle of the view, for ambient jobs
  const spot = () => {
    for (let k = 0; k < 12; k++) {
      const [x0, x1, y0, y1] = M.spot || [0.12, 0.88, 0.3, 0.9];
      const p = ground(x0 + Math.random() * (x1 - x0), y0 + Math.random() * (y1 - y0));
      if (!p || p[0] < 4 || p[1] < 4 || p[0] > NX - 4 || p[1] > NZ - 4) continue;
      if (M.idleLanes && !idleLane(Math.floor(p[1]))) continue;
      return p;
    }
    return [NX * (0.15 + Math.random() * 0.7), NZ * (0.15 + Math.random() * 0.7)];
  };

  return {
    pitch: 5,
    resize(nw, nh) {
      w = nw; h = nh; gl.viewport(0, 0, w, h); gl.uniform1f(uH, h); cam = camera();
      // the strip sees fewer lanes on a narrow screen: squeeze the ramp so it still runs gold to blue
      const k = M.rampFit ? Math.min(2.5, Math.max(1, M.rampFit / (w / h))) : 1;
      gl.uniform2f(uRamp, M.ramp[0] * k, M.rampFit ? M.ramp[0] * k * 0.5 - 0.5 : M.ramp[1]);
    },
    update(dt) {
      clock += dt;
      const ty = pointer.inside ? (pointer.x - 0.5) * C.yaw : 0;
      const tl = pointer.inside ? (0.5 - pointer.y) * C.lift : 0;
      yaw += (ty - yaw) * Math.min(1, dt * 0.9);
      lift += (tl - lift) * Math.min(1, dt * 0.9);
      const g = pointer.inside ? ground(pointer.x, pointer.y) : null;
      if (g) {
        const k = Math.min(1, dt * 4);
        hover[0] += (g[0] - hover[0]) * k; hover[1] += (g[1] - hover[1]) * k;
        hover[2] += (1 - hover[2]) * Math.min(1, dt * 1.5);
      } else hover[2] += (0 - hover[2]) * Math.min(1, dt * 3);
      if (pointer.down !== lastDown) {
        lastDown = pointer.down;
        const p = M.click === false ? null : ground(pointer.x, pointer.y);
        if (p) drop(p[0], p[1], -1.1);
      }
      nextAmbient -= dt;
      if (M.ambient && nextAmbient <= 0) {
        const [g0, g1, a0, a1] = M.ambient;
        nextAmbient = g0 + Math.random() * (g1 - g0);
        const p = spot();
        drop(p[0], p[1], a0 + Math.random() * (a1 - a0));
      }
    },
    // reduced motion: one frame with a few jobs caught mid-run
    still() {
      cam = camera();
      for (let i = 0; i < RIPS; i++) rips[i * 4 + 2] = -100;
      const ages = M.job ? [0.9, 2.2, 3.1, 1.6] : [1.1, 0.5];
      ages.forEach((age, i) => {
        const p = spot();
        drop(p[0], p[1], i ? 0.8 : 1);
        rips[((ripNext + RIPS - 1) % RIPS) * 4 + 2] = clock - age;
      });
    },
    // a job from outside (the hero's ticket widget): it lands in an idle spot
    // now, or, in a still frame, shows already landed and running
    job(settled) {
      if (!cam) cam = camera();
      const p = spot();
      drop(p[0], p[1], M.jobAmp || 0.9);
      if (settled) rips[((ripNext + RIPS - 1) % RIPS) * 4 + 2] = clock - 1.4;
    },
    draw() {
      cam = camera();
      const proj = perspective(cam.fov, cam.aspect, 0.5, 220);
      proj[9] = LENS_SHIFT; proj[8] = -C.shiftX; // lens shift: slide the image so the field sits where the band wants it
      gl.uniformMatrix4fv(uMvp, false, mul(proj, lookAt(cam.eye, cam.b)));
      gl.uniform3f(uEye, cam.eye[0], cam.eye[1], cam.eye[2]);
      gl.uniform1f(uT, clock);
      gl.uniform3f(uHover, hover[0], hover[1], hover[2]);
      gl.uniform4fv(uRip, rips);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.drawArrays(gl.TRIANGLES, 0, NX * NZ * 18);
    },
  };
}

// Driver, as on the homepage: at most 30 frames a second while the band is on
// screen, nothing once it has scrolled off or the tab is hidden, a single
// still frame for reduced motion, and a static CSS background if WebGL can't
// start. The ground's colour comes from its CSS (--field-bg), so the canvas and
// the page match exactly, and so does the look (--field-look: light or dark).
// Optional on the host: data-field-narrow names the preset to use up to
// data-field-narrow-max px wide (699 if not given), and data-field-skip lists
// what a click on should not drop a job. The scene is rebuilt when the width
// crosses that line or the theme changes. A 'field:job' event on the host
// lands a job, for scripts that drive the field.
const FRAME_MS = 1000 / 30;
const reduce = matchMedia('(prefers-reduced-motion: reduce)');
const darkScheme = matchMedia('(prefers-color-scheme: dark)');
const narrowAt = (host) => matchMedia('(max-width: ' + (+host.dataset.fieldNarrowMax || 699) + 'px)');

function fieldColour(host) {
  const c = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
  c.fillStyle = '#f9fafd';            // kept if the browser can't parse the CSS colour
  c.fillStyle = getComputedStyle(host).getPropertyValue('--field-bg').trim() || '#f9fafd';
  c.fillRect(0, 0, 1, 1);
  const d = c.getImageData(0, 0, 1, 1).data;
  return [d[0] / 255, d[1] / 255, d[2] / 255];
}

// which preset, in which look, on which ground: the scene is rebuilt when this changes
function fieldWants(host) {
  const name = (host.dataset.fieldNarrow && narrowAt(host).matches) ? host.dataset.fieldNarrow : host.dataset.field;
  const dark = getComputedStyle(host).getPropertyValue('--field-look').trim() === 'dark';
  const bg = fieldColour(host);
  return { name, dark, bg, key: name + (dark ? ':dark:' : ':light:') + bg.map((v) => v.toFixed(3)).join(',') };
}

function bootField(host, canvas, want) {
  const base = FIELD_MODES[want.name] || FIELD_MODES.ground;
  const M = want.dark ? Object.assign({}, base, base.dark) : base;
  const band = host.closest('[data-field-band]') || host.closest('section') || host.parentElement;
  const skip = 'a, button, select, input, pre, label' + (host.dataset.fieldSkip ? ', ' + host.dataset.fieldSkip : '');
  const pointer = { x: 0.5, y: 0.5, inside: false, down: 0 };
  const off = new AbortController(), on = { signal: off.signal, passive: true };

  let scene = null;
  try { scene = createScene(canvas, pointer, M, want.bg); } catch (e) { console.warn('field unavailable:', e); }
  if (!scene) { host.classList.add('fallback'); canvas.remove(); return null; }
  host.classList.remove('fallback');
  host.style.setProperty('--pitch', scene.pitch + 'px');

  let W = 0, H = 0;
  const resize = () => {
    const r = canvas.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
    if (w === W && h === H) return false;
    W = w; H = h;
    canvas.width = w; canvas.height = h;
    scene.resize(w, h);
    return true;
  };

  // pointer: events store client coordinates; they're mapped once per frame
  let cx = 0, cy = 0, fresh = false;
  const mapPointer = () => {
    if (!fresh) return;
    fresh = false;
    const r = canvas.getBoundingClientRect();
    pointer.x = (cx - r.left) / r.width;
    pointer.y = (cy - r.top) / r.height;
  };
  const note = (e) => { cx = e.clientX; cy = e.clientY; fresh = true; pointer.inside = true; };
  band.addEventListener('pointermove', (e) => { if (e.isPrimary) note(e); }, on);
  band.addEventListener('pointerdown', (e) => {
    if (!e.isPrimary || e.target.closest(skip)) return;
    note(e); mapPointer(); pointer.down++;
  }, on);
  band.addEventListener('pointerleave', () => { pointer.inside = false; }, on);
  addEventListener('scroll', () => { fresh = pointer.inside; }, on);

  let raf = 0, last = 0, visible = true, acc = 0;
  const running = () => visible && !reduce.matches && !document.hidden;
  const tick = (now) => {
    raf = running() ? requestAnimationFrame(tick) : 0;
    const dt = last ? Math.min(0.1, (now - last) / 1000) : 1 / 30;
    last = now; acc += dt * 1000;
    if (acc < FRAME_MS) return;
    const step = Math.min(0.1, acc / 1000); acc = acc % FRAME_MS;
    mapPointer();
    scene.update(step);
    scene.draw();
  };
  const still = () => { scene.still(); scene.draw(); };
  const start = () => {
    if (running()) { if (!raf) { last = 0; acc = FRAME_MS; raf = requestAnimationFrame(tick); } }
    else { cancelAnimationFrame(raf); raf = 0; if (reduce.matches) still(); }
  };
  // a job from the page; with reduced motion it shows up already running, in one new frame
  host.addEventListener('field:job', () => {
    if (reduce.matches) { scene.job(true); scene.draw(); } else scene.job(false);
  }, { signal: off.signal });

  const ro = new ResizeObserver(() => { if (resize() && !running()) { if (reduce.matches) still(); else scene.draw(); } });
  ro.observe(host);
  const io = new IntersectionObserver(([e]) => { visible = e.isIntersecting; start(); });
  io.observe(band);
  reduce.addEventListener('change', start, { signal: off.signal });
  document.addEventListener('visibilitychange', start, { signal: off.signal });
  canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); cancelAnimationFrame(raf); raf = 0; }, { signal: off.signal });
  canvas.addEventListener('webglcontextrestored', () => location.reload(), { signal: off.signal });

  resize();
  if (reduce.matches) still(); else start();

  return () => {
    off.abort(); ro.disconnect(); io.disconnect();
    cancelAnimationFrame(raf); raf = 0;
  };
}

document.querySelectorAll('.field').forEach((host) => {
  let canvas = host.querySelector('canvas');
  if (!canvas) return;
  let want = fieldWants(host);
  let stop = bootField(host, canvas, want);
  // crossing the narrow width or switching theme swaps the preset or its look:
  // a fresh canvas, so the old context can go
  const swap = () => {
    const next = fieldWants(host);
    if (next.key === want.key) return;
    want = next;
    if (stop) stop();
    const old = canvas;
    canvas = document.createElement('canvas');
    if (old.isConnected) {
      const gl = old.getContext('webgl');
      const lose = gl && gl.getExtension('WEBGL_lose_context');
      old.replaceWith(canvas);
      if (lose) lose.loseContext();
    } else host.prepend(canvas);
    stop = bootField(host, canvas, want);
  };
  if (host.dataset.fieldNarrow) narrowAt(host).addEventListener('change', swap);
  darkScheme.addEventListener('change', swap);
  // the nav's theme switch says when it has changed the page's theme
  document.addEventListener('themechange', swap);
});
