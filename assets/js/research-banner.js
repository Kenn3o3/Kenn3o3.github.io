/* Experimental footage stays still until the visitor chooses Play. */
(() => {
  const banner = document.querySelector('.experiment-banner');
  if (!banner) return;
  const video = banner.querySelector('video');
  const button = banner.querySelector('button');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let enabled = false;
  let request = 0;
  button.hidden = false;
  const updateButton = () => {
    button.textContent = enabled ? 'Pause' : 'Play';
    button.setAttribute('aria-label', `${enabled ? 'Pause' : 'Play'} experimental footage`);
    button.setAttribute('aria-pressed', String(enabled));
  };
  const play = () => {
    const current = ++request;
    video.play().catch(error => {
      if (current !== request || error.name === 'AbortError') return;
      enabled = false;
      updateButton();
    });
  };
  const pause = () => { request++; video.pause(); };
  button.addEventListener('click', () => {
    enabled = !enabled;
    updateButton();
    if (enabled) play();
    else pause();
  });
  reduced.addEventListener('change', () => {
    if (reduced.matches) { enabled = false; updateButton(); pause(); }
  });
  new IntersectionObserver(entries => {
    if (entries[0].isIntersecting && enabled) play();
    else pause();
  }).observe(banner);
})();
