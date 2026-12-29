// Дайджест: показанные новости можно скопировать с форматированием или скачать в Word.
import {$, esc, send, short, time} from "./common.js";

export const KINDS = {opportunity: "Возможность", risk: "Риск", both: "Возможность и риск", none: "Последствий не найдено"};
const START = "В дайджест попадают новости, которые сейчас видны в ленте, кроме отмеченных «неважно», вместе с готовыми " +
  "разборами влияния.";

// предложение с условием и точкой: модель ставит их по-разному, а условие бывает уже в самом выводе
export const ended = (text, condition = "") => (text.replace(/[\s.]+$/, "") +
  (condition && !text.includes(", если ") ? ", если " + condition.replace(/[\s.]+$/, "") : "") + ".").replace(/^./, first => first.toUpperCase());
// разбор строками «подпись, текст», одинаково для письма, мессенджера и Word
const lines = r => [["Возможность.", r.gain], ["Риск.", r.loss]].filter(([, side]) => side)
  .map(([title, side]) => [title, ended(side.how, side.if)]).concat(r.do.map(step => ["Что сделать.", ended(step.what)]),
    r.check ? [["Проверить:", r.check]] : []);

// `feed` – что взять из ленты: новости, оценку влияния новости, запрос новой оценки, номер ленты, название и период
export function digestActions(feed) {
  const say = text => { $("panel-note").textContent = text; };
  const digest = () => ({...feed.title(), entries: feed.news().map(n => ({title: n.title, url: n.url, source: n.source,
    published_at: n.published_at, reasons: n.why.map(w => short(w.reason)),
    impact: feed.impact(n) ? {kind: KINDS[feed.impact(n).kind], lines: lines(feed.impact(n))} : null}))});
  say(START);

  const empty = () => !feed.news().length && (say("В ленте сейчас нет новостей."), true);
  $("copy").onclick = async () => {
    if (empty()) return;
    const d = digest(), html = toHtml(d), blob = (text, type) => new Blob([text], {type});
    try {
      await navigator.clipboard.write([new ClipboardItem({"text/html": blob(html, "text/html"),
                                                          "text/plain": blob(toText(d), "text/plain")})]);
    } catch {  // браузер не дал доступ к буферу: копирование через выделение, так тоже сохраняются ссылки и жирный
      const box = Object.assign(document.createElement("div"), {innerHTML: html});
      document.body.append(box);
      getSelection().selectAllChildren(box);
      document.execCommand("copy");
      getSelection().removeAllRanges();
      box.remove();
    }
    say(`Скопировано новостей: ${d.entries.length}. Вставьте в письмо или в Word.`);
  };

  $("word").onclick = async () => {
    if (empty()) return;
    const d = digest(), response = await fetch("/api/digest.docx", send(d)).catch(() => null);
    if (!response?.ok) return say("Файл не собрался: " + (response ? `ошибка сервера ${response.status}.`
                                                                   : "сервер не отвечает."));
    const link = Object.assign(document.createElement("a"), {href: URL.createObjectURL(await response.blob()),
                                                             download: `Дайджест ${d.company}.docx`});
    link.click();
    URL.revokeObjectURL(link.href);
    say(`Скачан файл «${link.download}», новостей: ${d.entries.length}.`);
  };

  $("assess").onclick = async () => {
    const request = feed.request(), todo = feed.news().filter(n => !feed.impact(n));
    let failed = 0;
    $("assess").disabled = true;
    for (const [i, n] of todo.entries()) {  // по одной: локальная модель все равно отвечает на запросы по очереди
      if (request !== feed.request()) break;  // открыли другую ленту
      say(`Разобрано ${i} из ${todo.length}, 20–40 секунд на новость…`);
      if (!await feed.ask(n)) failed++;
    }
    $("assess").disabled = false;
    if (request === feed.request()) say(`Разобрано новостей: ${todo.length - failed} из ${todo.length}` +
      `${failed ? ", причина отказа указана под новостью" : ""}. Разборы войдут в дайджест.`);
  };
}

function toHtml(d) {
  const title = e => e.url ? `<a href="${esc(e.url)}">${esc(e.title)}</a>` : esc(e.title);
  const entry = (e, i) => `<p><b>${i + 1}. ${title(e)}</b><br>
    <small>${esc(e.source)}, ${time(e.published_at)}. Связь: ${esc(e.reasons.join(", "))}</small>
    ${e.impact ? `<br><b>${e.impact.kind}</b>${e.impact.lines.map(([title, text]) =>
      `<br><b>${title}</b> ${esc(text)}`).join("")}` : ""}</p>`;
  return `<h3>Новости для компании ${esc(d.company)}</h3><p>${esc(d.period)}</p>${d.entries.map(entry).join("")}`;
}

// то же без форматирования: для мессенджеров
function toText(d) {
  const impact = i => [i.kind, ...i.lines.map(line => line.join(" "))].join("\n");
  const entry = (e, i) => [`${i + 1}. ${e.title}`,
    `${e.source}, ${time(e.published_at)}. Связь: ${e.reasons.join(", ")}`, e.impact && impact(e.impact), e.url]
    .filter(Boolean).join("\n");
  return [`Новости для компании ${d.company}\n${d.period}`, ...d.entries.map(entry)].join("\n\n");
}
