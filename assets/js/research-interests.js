/* Contact details remain usable without JavaScript. */
(() => {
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
