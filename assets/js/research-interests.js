/* Progressive enhancement: research text and contact details also work without JS. */
(() => {
  const topics = document.querySelector('.research-topics');
  if (!topics) return;
  const selector = topics.querySelector('.topic-selector');
  const tabs = [...selector.querySelectorAll('.topic-tab')];
  const panels = [...topics.querySelectorAll('.topic-panel')];

  const selectTopic = selected => {
    tabs.forEach((tab, index) => {
      const active = index === selected;
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
      panels[index].hidden = !active;
    });
  };

  selector.setAttribute('role', 'tablist');
  tabs.forEach((tab, index) => {
    tab.setAttribute('role', 'tab');
    panels[index].setAttribute('role', 'tabpanel');
    panels[index].setAttribute('aria-labelledby', tab.id);
    panels[index].tabIndex = 0;
    tab.addEventListener('click', () => selectTopic(index));
    tab.addEventListener('keydown', event => {
      let next;
      switch (event.key) {
        case 'ArrowRight': next = (index + 1) % tabs.length; break;
        case 'ArrowLeft': next = (index + tabs.length - 1) % tabs.length; break;
        case 'Home': next = 0; break;
        case 'End': next = tabs.length - 1; break;
        default: return;
      }
      event.preventDefault();
      selectTopic(next);
      tabs[next].focus();
    });
  });
  selectTopic(0);
  selector.hidden = false;
  topics.classList.add('topics-ready');

  const accounts = [...document.querySelectorAll('.contact-account')];
  accounts.forEach(account => {
    account.addEventListener('toggle', () => {
      if (account.open) accounts.forEach(other => { if (other !== account) other.open = false; });
    });
    account.addEventListener('keydown', event => {
      if (event.key === 'Escape') {
        account.open = false;
        account.querySelector('summary').focus();
      }
    });
  });
  document.addEventListener('click', event => {
    accounts.forEach(account => { if (!account.contains(event.target)) account.open = false; });
  });
  document.querySelectorAll('.copy-contact').forEach(button => {
    button.hidden = false;
    button.addEventListener('click', async () => {
      const status = button.parentElement.querySelector('.copy-status');
      try {
        await navigator.clipboard.writeText(button.dataset.copy);
        status.textContent = 'Username copied.';
      } catch {
        status.textContent = 'Select and copy the username above.';
      }
    });
  });
})();
