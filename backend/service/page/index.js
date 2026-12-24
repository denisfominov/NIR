// Начальная страница: список компаний по отраслям и поиск новой компании в реестре ФНС.
import {$, api, esc} from "./common.js";

const {ok, body: companies} = await api("/api/companies");
if (!ok) $("companies").textContent = companies.detail;

function show() {
  const asked = $("q").value.trim().toLowerCase(), groups = {};
  for (const c of ok ? companies : [])
    if (`${c.name} ${c.inn}`.toLowerCase().includes(asked)) (groups[c.industry || "Отрасль не указана"] ??= []).push(c);
  $("companies").innerHTML = Object.keys(groups).sort().map(industry => `<tr><th>${esc(industry)}</th><td>` +
    groups[industry].map(c => `<a href="feed.html?company=${esc(c.id)}">${esc(c.name)}</a>`).join(" ") +
    "</td></tr>").join("");
}
show();
$("q").oninput = show;

$("search").onsubmit = async event => {
  event.preventDefault();
  const asked = $("q").value.trim();
  $("note").textContent = asked.length < 3 ? "Введите хотя бы три буквы названия или ИНН." : "Ищу в реестре ФНС…";
  if (asked.length < 3) return;
  const {ok, body} = await api("/api/registry?q=" + encodeURIComponent(asked));
  $("note").textContent = !ok ? body.detail : (body.found.length
    ? "Выберите компанию: сервис соберет профиль, вы сможете его поправить. Если нужной нет, введите ИНН."
    : "В реестре ничего не нашлось. Проверьте название или введите ИНН.") +
    (body.complete ? "" : " Один из двух реестров ФНС сейчас не отвечает, в списке могут быть не все компании.");
  $("found").hidden = !ok || !body.found.length;
  const link = c => {                                // компания, которая уже есть в сервисе, открывается сразу
    const known = companies.find(one => one.inn === c.inn);
    return known ? "feed.html?company=" + esc(known.id) : "company.html?inn=" + esc(c.inn);
  };
  $("found").innerHTML = ok ? body.found.map(c => `<tr><td><a href="${link(c)}">${esc(c.name)}</a>
    ${c.active ? "" : '<span class="note">не действует</span>'}</td><td>ИНН ${esc(c.inn)}</td><td>${esc(c.region)}</td>
    <td>${esc(c.industry)}</td></tr>`).join("") : "";
};
