// Начальная страница: недавно открытые компании, список по отраслям и поиск новой компании в реестре ФНС и Википедии.
import {$, api, esc, plural} from "./common.js";
import "./notify.js";                                // уведомления приходят и с этой страницы

const {ok, body: companies} = await api("/api/companies");
if (!ok) $("companies").textContent = companies.detail;

function show() {
  const asked = $("q").value.trim().toLowerCase(), groups = {};
  for (const c of ok ? companies : [])
    if ([c.name, c.inn ?? "", ...c.aliases].some(name => name.toLowerCase().includes(asked))) (groups[c.industry || "Отрасль не указана"] ??= []).push(c);
  $("companies").innerHTML = Object.keys(groups).sort().map(industry => `<tr><th>${esc(industry)}</th><td>` +
    groups[industry].map(c => `<a href="feed.html?company=${esc(c.id)}">${esc(c.name)}</a>`).join(" ") +
    "</td></tr>").join("");
}
show();
$("q").oninput = show;

// компании, ленты которых открывали в этом браузере (`lastVisit` в feed.js), и что появилось с тех пор
async function recent() {
  const visits = (ok ? companies : []).map(c => ({...c, last: JSON.parse(localStorage.getItem("visit:" + c.id))?.last}))
    .filter(c => c.last).sort((a, b) => b.last - a.last).slice(0, 5);
  $("recent").hidden = !visits.length;
  $("recent").innerHTML = visits.map(c => `<tr><th>${c === visits[0] ? "Вы открывали" : ""}</th>
    <td><a href="feed.html?company=${esc(c.id)}">${esc(c.name)}</a> <span id="new-${esc(c.id)}"></span></td></tr>`).join("");
  for (const c of visits) {
    const {ok, body} = await api(`/api/feed/${c.id}/new?since=${new Date(c.last).toISOString()}`);
    if (ok) $("new-" + c.id).innerHTML = body.new
      ? `<b>${plural(body.new, "новая", "новые", "новых")}</b>${body.new > 1 ? ", важнее всех" : ""}: ${esc(body.title)}`
      : '<span class="note">новых нет</span>';
  }
}
recent();

let searches = 0;                                    // ответ на прежний запрос может прийти позже нового
$("search").onsubmit = async event => {
  event.preventDefault();
  const asked = $("q").value.trim(), turn = ++searches;
  $("found").hidden = true;
  $("note").textContent = asked.length < 2 ? "Введите хотя бы две буквы названия или ИНН."
    : "Ищу в реестре ФНС и в Википедии…";
  if (asked.length < 2) return;
  const {ok, body} = await api("/api/registry?q=" + encodeURIComponent(asked));
  if (turn !== searches) return;
  const some = ok && body.found.length + body.articles.length;
  $("note").textContent = !ok ? body.detail : (some
    ? "Выберите компанию: сервис соберет профиль, вы сможете его поправить. Если нужной нет, введите ИНН."
    : "Ничего не нашлось. Проверьте название или введите ИНН.") +
    (!ok || body.complete ? "" : " Один из источников сейчас не отвечает, в списке могут быть не все компании. Повторите позже.");
  $("found").hidden = !some;
  if (!some) return;
  const link = (one, draft) => one.company ? "feed.html?company=" + esc(one.company)      // уже есть в сервисе
    : "company.html?" + new URLSearchParams(draft);
  const article = a => `<tr><td><a href="${link(a, {article: a.title})}">${esc(a.title)}</a></td>
    <td>Википедия</td><td colspan="2">${esc(a.about)}</td></tr>`;
  const record = c => `<tr><td><a href="${link(c, {inn: c.inn})}">${esc(c.name)}</a>
    ${c.active ? "" : '<span class="note">не действует</span>'}</td><td>ИНН ${esc(c.inn)}</td><td>${esc(c.region)}</td>
    <td>${esc(c.industry)}</td></tr>`;
  $("found").innerHTML = [...body.found.filter(c => c.exact).map(record), ...body.articles.map(article),
    ...body.found.filter(c => !c.exact).map(record)].join("");
};
