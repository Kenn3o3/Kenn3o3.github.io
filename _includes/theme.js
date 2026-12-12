/* Resolve the palette before styles load and share the preference between tabs. */
(() => {
  const root = document.documentElement;
  const storageKey = 'kenny-theme';
  const system = matchMedia('(prefers-color-scheme: dark)');
  const valid = value => ['light', 'dark'].includes(value) ? value : 'system';
  let preference = 'system';
  let picker, toggle;
  try { preference = valid(localStorage.getItem(storageKey)); } catch { /* System remains the default. */ }

  function apply() {
    const theme = preference === 'system' ? (system.matches ? 'dark' : 'light') : preference;
    root.dataset.theme = theme;
    root.dataset.themePreference = preference;
    document.querySelector('meta[name="theme-color"]').content = theme === 'dark' ? '#0d1619' : '#fafaf7';
    picker?.querySelectorAll('[data-theme-choice]').forEach(button => {
      button.setAttribute('aria-pressed', String(button.dataset.themeChoice === preference));
    });
    if (toggle) toggle.title = 'Switch to ' + (theme === 'dark' ? 'light' : 'dark') + ' theme';
    window.dispatchEvent(new CustomEvent('themechange', { detail: { theme, preference } }));
  }

  function choose(value) {
    preference = valid(value);
    try { localStorage.setItem(storageKey, preference); } catch { /* This page only. */ }
    if (!document.startViewTransition || matchMedia('(prefers-reduced-motion: reduce)').matches) {
      apply();
      return;
    }
    const box = toggle.getBoundingClientRect();
    root.style.setProperty('--theme-origin', (box.x + box.width / 2) + 'px ' + (box.y + box.height / 2) + 'px');
    root.classList.add('changing-theme');
    document.startViewTransition(apply).finished.finally(() => root.classList.remove('changing-theme'));
  }

  function bind() {
    picker = document.querySelector('.theme-picker');
    if (!picker) return;
    toggle = picker.querySelector('.theme-toggle');
    const options = picker.querySelector('.theme-options');
    const choices = picker.querySelector('#theme-choices');
    function show(open) {
      choices.hidden = !open;
      options.setAttribute('aria-expanded', String(open));
    }
    toggle.addEventListener('click', () => {
      show(false);
      choose(root.dataset.theme === 'dark' ? 'light' : 'dark');
    });
    options.addEventListener('click', () => show(choices.hidden));
    choices.addEventListener('click', event => {
      const choice = event.target.closest('[data-theme-choice]');
      if (!choice) return;
      show(false);
      options.focus();
      choose(choice.dataset.themeChoice);
    });
    picker.addEventListener('keydown', event => {
      if (event.key === 'Escape' && !choices.hidden) {
        show(false);
        options.focus();
      }
    });
    picker.addEventListener('focusout', event => { if (!picker.contains(event.relatedTarget)) show(false); });
    document.addEventListener('click', event => { if (!picker.contains(event.target)) show(false); });
    apply();
  }

  apply();
  system.addEventListener('change', () => { if (preference === 'system') apply(); });
  window.addEventListener('storage', event => {
    if (event.key === storageKey || event.key === null) {
      preference = valid(event.newValue);
      apply();
    }
  });
  document.addEventListener('DOMContentLoaded', bind, { once: true });
})();
