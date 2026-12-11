// Long lists fold to their first three items on phones, with a button for the rest.
(() => {
  for (const list of document.querySelectorAll('[data-more]')) {
    const items = [...list.querySelectorAll(':scope > ' + (list.dataset.moreItems || '*'))];
    if (items.length <= 4) continue;
    items.slice(3).forEach(el => el.classList.add('more-hidden'));
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'more-btn';
    btn.textContent = list.dataset.more.replace('{n}', items.length);
    btn.setAttribute('aria-expanded', 'false');
    btn.addEventListener('click', () => { list.classList.remove('folded'); btn.remove(); });
    list.append(btn);
    list.classList.add('folded');
  }
})();
