// Форма профиля: компания из реестра (?inn=), имеющаяся компания (?id=) или пустая форма.
import {$, api, esc, send} from "./common.js";

const GROUPS = {products: ["Продукция", "Что компания производит, продает или делает."],
                inputs: ["Сырье и затраты", "Что она закупает и от чего зависят ее расходы."],
                markets: ["Рынки", "Где и на каких рынках работает."],
                customers: ["Покупатели", "Кто у нее покупает."],
                suppliers: ["Поставщики", "У кого закупает."]};
const params = new URLSearchParams(location.search);
const USER = "user", split = text => text.split(",").map(part => part.trim()).filter(Boolean);
let options, profile;

async function open() {
  if (params.has("id")) {
    const {ok, body} = await api("/api/company/" + encodeURIComponent(params.get("id")));
    if (!ok) return fail(body.detail);
    $("title").textContent = "Профиль: " + body.name;
    $("back").href = "feed.html?company=" + body.profile.id;
    $("remove").hidden = !body.origin;
    $("remove").textContent = body.origin === "added" ? "Удалить компанию" : "Вернуть исходный профиль";
    return body.profile;
  }
  if (!params.has("inn")) return {id: "new", okved: "", topics: [], sources: []};
  $("note").textContent = "Загружаю сведения из реестра ФНС…";
  const {ok, body} = await api("/api/draft/" + encodeURIComponent(params.get("inn")));
  if (!ok) return fail(body.detail);
  $("note").textContent = "Название, вид деятельности и регион взяты из реестра ФНС, темы – по отрасли. Проверьте их " +
    "и добавьте продукцию и сырье: без них сервис находит в основном общие новости.";
  return body;
}

function fail(text) {
  $("note").textContent = text;
  $("note").className = "warn";
  document.querySelectorAll(".field, .bar").forEach(part => { part.hidden = true; });
}

function fill() {
  for (const field of ["name", "description"]) $(field).value = profile[field] || "";
  $("aliases").value = (profile.aliases || []).join(", ");
  // отрасль и подотрасль с самым длинным подходящим началом кода, как на сервере
  const fits = o => Math.max(0, ...o.codes.filter(code => profile.okved.startsWith(code)).map(code => code.length));
  const field = profile.okved && options.okved.reduce((best, o) => fits(o) > fits(best) ? o : best);
  $("okved").innerHTML = `<option value="">выберите</option>` + options.okved.map(o => {
    const own = o === field && fits(o);
    return `<option value="${own ? profile.okved : o.codes[0]}" ${own ? "selected" : ""}>${esc(o.name)}</option>`;
  }).join("");
  $("region").innerHTML = `<option value="">не указан</option>` +
    options.regions.map(name => `<option>${esc(name)}</option>`).join("");
  $("region").value = profile.region || "";
  $("groups").innerHTML = Object.entries(GROUPS).map(([group, [title, about]]) => `<div class="field">
    <span>${title}</span><table class="facts">
    <thead><tr><th>${about}</th><th>Какие слова искать, через запятую</th><th></th></tr></thead>
    <tbody id="${group}"></tbody>
    <tfoot><tr><td><button type="button" class="link" data-group="${group}">Добавить строку</button></td></tr></tfoot>
    </table></div>`).join("");
  for (const group in GROUPS) (profile[group] || []).forEach(fact => addRow(group, fact));
  profile.chosen = {topics: profile.topics.map(topic => topic.key), countries: profile.countries || [],
                    operating_regions: profile.operating_regions || []};
  picker("topics", options.topics);
  picker("operating_regions", Object.fromEntries(options.regions.map(name => [name, name])));
  picker("countries", options.countries);
  sources();
  check();
}

// выбранное из словаря, у каждого значения кнопка «убрать», и список, из которого можно добавить еще
function picker(id, all) {
  const chosen = profile.chosen[id];
  $(id).innerHTML = `<div class="chosen">${chosen.map((value, i) => `<span>${esc(all[value])}<button type="button"
    data-i="${i}" title="Убрать">×</button></span>`).join("")}</div><select><option value="">добавить…</option>
    ${Object.entries(all).filter(([value]) => !chosen.includes(value)).map(([value, name]) =>
      `<option value="${esc(value)}">${esc(name)}</option>`).join("")}</select>`;
  $(id).onclick = event => {
    if (event.target.dataset.i) { chosen.splice(event.target.dataset.i, 1); picker(id, all); }
  };
  $(id).onchange = event => { chosen.push(event.target.value); picker(id, all); };
}

function addRow(group, fact = {value: "", terms: []}) {
  const row = document.createElement("tr");
  row.fact = fact;
  const area = text => `<textarea rows="${Math.ceil(text.length / 38) || 1}">${esc(text)}</textarea>`;
  row.innerHTML = `<td>${area(fact.value)}</td><td>${area(fact.terms.join(", "))}</td><td></td>
    <td><button type="button" class="link">Убрать</button></td>`;
  row.querySelector("button").onclick = () => row.remove();
  row.onchange = check;
  $(group).append(row);
  return row;
}
$("groups").onclick = event => {
  if (event.target.dataset.group) addRow(event.target.dataset.group).querySelector("textarea").focus();
};

// факт из строки формы. Короткий факт без слов для поиска ищется сам. Измененный факт больше не подтверждается прежним
// источником: его указал пользователь
function read(row) {
  const [value, words] = [...row.querySelectorAll("textarea")].map(field => field.value.trim());
  const terms = split(words).length || value.split(" ").length > 4 ? split(words) : [value];
  return {value, terms, source: value === row.fact.value ? row.fact.source : USER};
}
const rows = group => [...$(group).rows].filter(row => read(row).value);

// сколько новостей за три дня находит каждая строка: слишком общие слова приведут в ленту чужие новости
async function check() {
  const all = Object.keys(GROUPS).flatMap(rows);
  const {ok, body} = await api("/api/phrases", send({phrases: [...new Set(all.flatMap(row => read(row).terms))]}));
  if (ok) for (const row of all) {
    const {terms} = read(row), common = terms.filter(term => body.common.includes(term));
    const count = terms.reduce((sum, term) => sum + body.counts[term], 0);
    row.cells[2].className = common.length || !terms.length ? "warn" : "note";
    row.cells[2].textContent = !terms.length ? "укажите слова для поиска" : common.length
      ? `слишком общее: ${common.join(", ")}` : count ? `новостей: ${count}` : "пока не встречалось";
  }
}

function sources() {
  $("sources-field").hidden = !profile.sources.length;
  $("sources").innerHTML = profile.sources.map(s =>
    s.url ? `<a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.title)}</a>` : esc(s.title)).join(", ");
}

$("read").onclick = async () => {
  const say = text => { $("site-note").textContent = text; };
  const name = $("name").value.trim(), site = $("site").value.trim();
  if (!name || !site) return say("Укажите название и сайт.");
  $("read").disabled = true;
  say("Модель читает сайт, это занимает одну-две минуты…");
  const {ok, body} = await api("/api/site", send({name, site}));
  $("read").disabled = false;
  if (!ok) return say(body.detail);
  const known = new Set(Object.keys(GROUPS).flatMap(rows).map(row => read(row).value.toLowerCase()));
  const facts = Object.entries(body.facts).flatMap(([group, list]) => list.map(fact => [group, fact]))
    .filter(([, fact]) => !known.has(fact.value.toLowerCase()));
  facts.forEach(([group, fact]) => addRow(group, fact));
  profile.sources = [...profile.sources.filter(source => source.id !== body.source.id), body.source];
  sources();
  say(`Добавлено фактов: ${facts.length}, отброшено без подтверждения в тексте: ${body.dropped}. Просмотрите их и ` +
    "уберите лишнее.");
  check();
};

$("form").onsubmit = async event => {
  event.preventDefault();
  const {chosen, ...saved} = profile, reasons = Object.fromEntries(profile.topics.map(topic => [topic.key, topic]));
  const {ok, body} = await api("/api/company/" + profile.id, send({...saved, ...chosen,
    name: $("name").value.trim(), aliases: split($("aliases").value), okved: $("okved").value,
    description: $("description").value.trim(), region: $("region").value,
    topics: chosen.topics.map(key => reasons[key] ?? {key, reason: "указано пользователем", source: USER}),
    ...Object.fromEntries(Object.keys(GROUPS).map(group => [group, rows(group).map(read)]))}, "PUT"));
  if (ok) location.href = "feed.html?company=" + body.id;
  else $("problem").textContent = body.detail;
};

$("remove").onclick = async () => {
  if (!confirm($("remove").textContent + "?")) return;
  const {ok, body} = await api("/api/company/" + profile.id, {method: "DELETE"});
  if (ok) location.href = $("remove").textContent.startsWith("Удалить") ? "/" : $("back").href;
  else $("problem").textContent = body.detail;
};

[{body: options}, profile] = await Promise.all([api("/api/options"), open()]);
if (profile) fill();
