/* Ambient footage runs only while visible and motion is welcome. */
(() => {
  const banner = document.querySelector('.experiment-banner');
  if (!banner) return;
  const video = banner.querySelector('video');
  if (!video) return;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let visible = false;
  let pending = false;
  let request = 0;
  video.muted = true;
  video.defaultMuted = true;

  const pause = () => {
    request++;
    pending = false;
    video.pause();
  };
  const update = () => {
    if (!visible || document.hidden || reduced.matches) {
      pause();
      return;
    }
    if (pending || !video.paused) return;
    const current = ++request;
    pending = true;
    // Autoplay restrictions or an interrupted request leave the poster visible.
    video.play().catch(() => {}).finally(() => {
      if (current === request) pending = false;
    });
  };

  pause();
  reduced.addEventListener('change', update);
  document.addEventListener('visibilitychange', update);
  window.addEventListener('pagehide', pause);
  window.addEventListener('pageshow', update);
  new IntersectionObserver(entries => {
    visible = entries[0].isIntersecting && entries[0].intersectionRatio > 0;
    update();
  }, { threshold: [0, 0.01] }).observe(banner);
})();
