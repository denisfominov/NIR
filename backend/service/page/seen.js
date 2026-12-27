// Журнал показов: новости, которые секунду были на экране хотя бы наполовину, и переходы по ссылкам. По нему видно,
// что пользователь пропустил, а до чего не долистал. На порядок ленты журнал не влияет.
let sheet = null;                          // что показано в открытой ленте и еще не отправлено
const timers = new WeakMap();

export function newSheet(about) {
  flush();
  sheet = about && {about, news: [], known: new Set()};
}

export function record(n, action) {
  if (!sheet || !n || sheet.known.has(n.id + action)) return;
  sheet.known.add(n.id + action);
  sheet.news.push({id: n.id, action, place: n.rank || 0, score: n.score, context: n.context});
}

// смотрит за блоком новости, `look` вызывается, когда он пробыл на экране секунду
export function watchBlock(block, look) {
  observer.unobserve(block);
  timers.set(block, {look});
  observer.observe(block);
}

const observer = new IntersectionObserver(entries => entries.forEach(({target, isIntersecting}) => {
  const timer = timers.get(target);
  clearTimeout(timer.id);
  if (isIntersecting) timer.id = setTimeout(() => document.hidden || timer.look(target.dataset.id), 1000);
}), {threshold: 0.5});

function flush() {
  if (!sheet?.news.length) return;
  const body = JSON.stringify({...sheet.about, news: sheet.news});
  navigator.sendBeacon("/api/shown", new Blob([body], {type: "application/json"}));
  sheet.news = [];
}
setInterval(flush, 10000);
addEventListener("visibilitychange", () => document.hidden && flush());
addEventListener("pagehide", flush);
