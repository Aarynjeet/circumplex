(() => {
  const system = matchMedia('(prefers-color-scheme: dark)');
  const key = 'circumplex.theme';
  let choice, button, fadeTimer;
  try {
    const saved = localStorage.getItem(key);
    if (saved === 'dark' || saved === 'light') choice = saved;
  } catch { /* Storage can be blocked in embedded previews. */ }

  function render() {
    const mode = choice ?? (system.matches ? 'dark' : 'light');
    document.documentElement.dataset.theme = mode;
    if (!button) return;
    button.setAttribute('aria-pressed', String(mode === 'dark'));
    button.title = mode === 'dark' ? 'Switch to light mode' : 'Switch to dark mode';
    document.querySelector('meta[name=theme-color]').content =
      getComputedStyle(document.documentElement).getPropertyValue('--page').trim();
  }
  render();
  system.addEventListener('change', render);
  document.addEventListener('DOMContentLoaded', () => {
    button = document.querySelector('#theme');
    render();
    button.onclick = () => {
      const root = document.documentElement;
      clearTimeout(fadeTimer);
      root.classList.add('theme-fade');
      choice = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      render();
      // Keep the transition scoped to this toggle, including rapid reversals.
      fadeTimer = setTimeout(() => root.classList.remove('theme-fade'), 450);
      try { localStorage.setItem(key, choice); } catch { /* Keep the in-memory choice. */ }
    };
  });
})();
