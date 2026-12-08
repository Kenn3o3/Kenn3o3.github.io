/* Resolve the theme before styles load; bind the same state to header controls. */
(() => {
  const root = document.documentElement;
  const storageKey = 'kenny-theme';
  const system = matchMedia('(prefers-color-scheme: dark)');
  const valid = value => ['light', 'dark', 'system'].includes(value) ? value : 'system';
  let preference = 'system';
  let picker;
  try { preference = valid(localStorage.getItem(storageKey)); } catch { /* System remains the default. */ }

  function apply() {
    const theme = preference === 'system' ? (system.matches ? 'dark' : 'light') : preference;
    root.dataset.theme = theme;
    root.dataset.themePreference = preference;
    root.style.colorScheme = theme;
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', theme === 'dark' ? '#15171b' : '#ffffff');
    picker?.querySelectorAll('[data-theme-choice]').forEach(button => {
      button.setAttribute('aria-pressed', String(button.dataset.themeChoice === preference));
    });
    window.dispatchEvent(new CustomEvent('themechange', { detail: { theme, preference } }));
  }

  function choose(value) {
    preference = valid(value);
    try { localStorage.setItem(storageKey, preference); } catch { /* The choice still works for this page. */ }
    apply();
  }

  function bind() {
    picker = document.querySelector('.theme-picker');
    if (!picker) return;
    picker.addEventListener('click', event => {
      const button = event.target.closest('[data-theme-choice]');
      if (button && picker.contains(button)) choose(button.dataset.themeChoice);
    });
    apply();
    picker.hidden = false;
  }

  apply();
  system.addEventListener('change', () => { if (preference === 'system') apply(); });
  window.addEventListener('storage', event => {
    if (event.key === storageKey || event.key === null) {
      preference = valid(event.newValue);
      apply();
    }
  });
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', bind, { once: true });
  else bind();
})();
