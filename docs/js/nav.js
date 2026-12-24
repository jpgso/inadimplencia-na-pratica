// O índice que acompanha a leitura: marca a parte que está na tela.

import { $ } from './dom.js';

export function setupNav() {
  const nav = $('partes');
  const links = new Map([...nav.querySelectorAll('a')].map((a) => [a.hash.slice(1), a]));
  const seen = new Map();
  const observer = new IntersectionObserver((entries) => {
    for (const { target, isIntersecting } of entries) seen.set(target.id, isIntersecting);
    const current = [...links.keys()].findLast((id) => seen.get(id));
    for (const [id, link] of links) {
      const here = id === current;
      if (here === (link.getAttribute('aria-current') === 'true')) continue;
      if (here) link.setAttribute('aria-current', 'true');
      else link.removeAttribute('aria-current');
      // Só o índice anda para o lado; a página fica onde está.
      if (here) nav.scrollTo({ left: link.offsetLeft - nav.clientWidth / 2 + link.offsetWidth / 2 });
    }
  }, { rootMargin: '-30% 0px -65%' });
  for (const id of links.keys()) observer.observe($(id));
}
