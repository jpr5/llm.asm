// The pinned header: clear over the homepage hero until the page scrolls, and
// marks the link of the section in view (a section runs to the next h2).
(() => {
  const bar = document.querySelector('.site-header');
  if (!bar) return;
  const nav = bar.querySelector('nav');
  const links = [...nav.querySelectorAll('a[href^="#"]')];
  const heads = links.map(a => document.getElementById(decodeURIComponent(a.hash.slice(1))));
  const h2s = [...document.querySelectorAll('h2')];
  const ends = heads.map(t => {
    const h = t && (t.tagName === 'H2' ? t : t.querySelector('h2'));
    return h ? h2s[h2s.indexOf(h) + 1] : null;
  });
  let cur = null, queued = false;
  const tick = () => {
    queued = false;
    bar.classList.toggle('at-top', scrollY < 4);
    const line = bar.offsetHeight + 40;
    let on = null;
    heads.forEach((t, i) => {
      if (t && t.getBoundingClientRect().top <= line && (!ends[i] || ends[i].getBoundingClientRect().top > line)) on = links[i];
    });
    if (on === cur) return;
    if (cur) { cur.classList.remove('on'); cur.removeAttribute('aria-current'); }
    cur = on;
    if (!on) return;
    on.classList.add('on');
    on.setAttribute('aria-current', 'location');
    if (nav.scrollWidth > nav.clientWidth) nav.scrollTo({ left: on.offsetLeft - nav.offsetLeft - 16, behavior: 'smooth' });
  };
  addEventListener('scroll', () => { if (!queued) { queued = true; requestAnimationFrame(tick); } }, { passive: true });
  tick();
})();

// The full name beside the mark until it would meet the first menu item;
// past that, just TIE. Measured, so it holds for any nav and any font.
(() => {
  const bar = document.querySelector('.site-header');
  const brand = bar && bar.querySelector('.brand');
  const nav = bar && bar.querySelector('nav');
  if (!brand || !nav || !brand.querySelector('.brand-name')) return;
  const GAP = 24;
  const fit = () => {
    bar.classList.remove('brand-short');
    const first = nav.firstElementChild;
    const crowded = nav.scrollWidth > nav.clientWidth + 1 || bar.scrollWidth > bar.clientWidth + 1 ||
      (first && brand.getBoundingClientRect().right + GAP > first.getBoundingClientRect().left);
    bar.classList.toggle('brand-short', crowded);
  };
  let queued = false;
  addEventListener('resize', () => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; fit(); }); } });
  if (document.fonts) document.fonts.ready.then(fit);
  fit();
})();

// Phones: the menu folds behind a button. Without the script the links stay a
// sideways strip in the bar.
(() => {
  const bar = document.querySelector('.site-header');
  const nav = bar && bar.querySelector('nav');
  if (!nav) return;
  nav.id = nav.id || 'site-nav';
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'menu-btn';
  btn.setAttribute('aria-controls', nav.id);
  btn.setAttribute('aria-expanded', 'false');
  btn.setAttribute('aria-label', 'Menu');
  btn.innerHTML = '<svg class="ico-menu" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h16M4 12h16M4 17h16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>' +
    '<svg class="ico-x" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>';
  bar.insertBefore(btn, nav);
  bar.classList.add('has-menu');
  const set = open => {
    bar.classList.toggle('menu-open', open);
    btn.setAttribute('aria-expanded', String(open));
    btn.setAttribute('aria-label', open ? 'Close menu' : 'Menu');
  };
  btn.addEventListener('click', () => set(!bar.classList.contains('menu-open')));
  nav.addEventListener('click', e => { if (e.target.closest('a')) set(false); });
  document.addEventListener('click', e => { if (!bar.contains(e.target)) set(false); });
  addEventListener('keydown', e => { if (e.key === 'Escape' && bar.classList.contains('menu-open')) { set(false); btn.focus(); } });
  matchMedia('(min-width: 761px)').addEventListener('change', e => { if (e.matches) set(false); });
})();
