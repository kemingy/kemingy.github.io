(function () {
  const root = document.documentElement;
  const saved = localStorage.getItem('theme');
  if (saved) root.dataset.theme = saved;
  const toggle = document.querySelector('[data-theme-toggle]');
  if (toggle) toggle.addEventListener('click', function () {
    const next = root.dataset.theme === 'dark' ? 'light' : 'dark';
    root.dataset.theme = next;
    localStorage.setItem('theme', next);
  });
  const input = document.querySelector('#search-input');
  const results = document.querySelector('#search-results');
  if (!input || !results) return;
  fetch('/index.json').then(r => r.json()).then(posts => {
    function render(query) {
      const q = query.trim().toLowerCase();
      const found = q ? posts.filter(p => (p.title + ' ' + (p.text || p.summary)).toLowerCase().includes(q)) : [];
      const esc = s => s.replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
      results.innerHTML = found.map(p => '<article class="post-row"><time>' + p.date.replaceAll('-', '.') + '</time><div><h3><a href="' + p.url + '">' + esc(p.title) + '</a></h3><p>' + esc(p.summary) + '</p></div><span class="row-arrow">↗</span></article>').join('') || (q ? '<p class="empty">No matching posts.</p>' : '');
    }
    input.addEventListener('input', e => render(e.target.value));
  });
})();
