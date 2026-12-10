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
