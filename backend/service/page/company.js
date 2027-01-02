// Форма профиля: компания из реестра (?inn=), из Википедии (?article=), имеющаяся компания (?id=) или пустая форма.
import {$, api, esc, send} from "./common.js";

const GROUPS = {products: ["Продукция", "Что компания производит, продает или делает."],
                inputs: ["Сырье и затраты", "Что она закупает и от чего зависят ее расходы."],
                markets: ["Рынки", "Где и на каких рынках работает."],
                customers: ["Покупатели", "Кто у нее покупает."],
                suppliers: ["Поставщики", "У кого закупает."],
                competitors: ["Конкуренты", "Новости о каких компаниях тоже важны."]};
const params = new URLSearchParams(location.search), isNew = params.has("inn") || params.has("article");
const USER = "user", INDUSTRY = "industry", USUAL = "типично для отрасли";
const split = text => text.split(",").map(part => part.trim()).filter(Boolean);
let known = {article: "", site: ""};                  // статья Википедии и сайт новой компании
let report = {text: "", title: ""};                   // выбранные страницы годового отчета
let options, profile, usual;                          // usual – темы, типичные для выбранной сферы деятельности
let offers = [];                                      // темы, которые стоит добавить, судя по деньгам компании
let changed = false;                                  // есть несохраненные правки: браузер переспросит перед уходом
window.onbeforeunload = () => changed || undefined;
$("form").oninput = () => { changed = true; };
$("form").addEventListener("click", event => {        // кнопки, которые добавляют и убирают строки и значения
  if (event.target.closest(".chosen button, .facts button")) changed = true;
}, true);

async function open() {
  if (params.has("id")) {
    const {ok, body} = await api("/api/company/" + encodeURIComponent(params.get("id")));
    if (!ok) return fail(body.detail);
    $("title").textContent = "Профиль: " + body.name;
    $("back").href = "feed.html?company=" + body.profile.id;
    $("remove").hidden = !body.origin;
    $("remove").textContent = body.origin === "added" ? "Удалить компанию" : "Вернуть исходный профиль";
    // название статьи берется из ссылки на нее: в списке источников оно записано по-разному
    const page = body.profile.sources.find(source => source.id === "wiki")?.url?.split("/wiki/")[1];
    if (page) known.article = decodeURIComponent(page).replaceAll("_", " ");
    return body.profile;
  }
  if (!isNew) return {id: "new", okved: "", topics: [], sources: []};
  $("note").textContent = params.has("inn") ? "Загружаю сведения из реестра ФНС…" : "Читаю статью в Википедии…";
  const {ok, body} = await api(params.has("inn") ? "/api/draft/" + encodeURIComponent(params.get("inn"))
    : "/api/draft?article=" + encodeURIComponent(params.get("article")));
  if (!ok) return fail(body.detail);
  $("note").textContent = (params.has("inn") ? "Название и регион взяты из реестра ФНС. " : "") + body.hint +
    " Темы, сырье, покупатели и поставщики " +
    (body.okved ? "подставлены по отрасли, проверьте их." : "подставятся по ней.");
  const {hint, article, site, ...draft} = body;
  offers = draft.offers ?? [];
  delete draft.offers;
  known = {article, site};
  return draft;
}

function fail(text) {
  $("note").textContent = text;
  $("note").className = "warn";
  document.querySelectorAll(".field, .bar").forEach(part => { part.hidden = true; });
}

function fill() {
  for (const field of ["name", "description", "finance"]) $(field).value = profile[field] || "";
  $("aliases").value = (profile.aliases || []).join(", ");
  $("exclude").value = (profile.exclude || []).join(", ");
  // отрасль и подотрасль с самым длинным подходящим началом кода, как на сервере
  const fits = o => Math.max(0, ...o.codes.filter(code => profile.okved.startsWith(code)).map(code => code.length));
  const field = profile.okved && options.okved.reduce((best, o) => fits(o) > fits(best) ? o : best);
  $("okved").innerHTML = `<option value="">выберите</option>` + options.okved.map(o => {
    const own = o === field && fits(o);
    return `<option value="${own ? profile.okved : o.codes[0]}" ${own ? "selected" : ""}>${esc(o.name)}</option>`;
  }).join("");
  usual = typical();
  $("region").innerHTML = `<option value="">не указан</option>` +
    options.regions.map(name => `<option>${esc(name)}</option>`).join("");
  $("region").value = profile.region || "";
  $("groups").innerHTML = Object.entries(GROUPS).map(([group, [title, about]]) => `<div class="field">
    <span>${title}</span><table class="facts">
    <thead><tr><th>${about}</th><th>Какие слова искать, через запятую</th><th></th></tr></thead>
    <tbody id="${group}"></tbody>
    <tfoot><tr><td><button type="button" class="link" data-group="${group}">Добавить строку</button></td>
    <td><select data-ready="${group}" aria-label="Готовые значения: ${title}"></select></td></tr></tfoot>
    </table></div>`).join("");
  for (const group in GROUPS) (profile[group] || []).forEach(fact => addRow(group, fact));
  profile.chosen = {topics: profile.topics.map(topic => topic.key), countries: profile.countries || [],
                    operating_regions: profile.operating_regions || []};
  profile.picked = new Set();                         // выбрано пользователем из списков
  pickers();
  sources();
  check();
}

const byName = (a, b) => a.localeCompare(b, "ru");

// готовые значения группы по алфавиту, кроме тех, что уже есть в профиле. Если значение есть у нескольких сфер, слова для
// поиска берутся из сферы компании
function ready(group) {
  const list = document.querySelector(`[data-ready="${group}"]`), own = options.okved[$("okved").selectedIndex - 1]?.facts;
  const used = new Set(rows(group).map(row => read(row).value.toLowerCase())), found = new Map();
  const fields = ["markets", "competitors"].includes(group) ? [options[group]]
    : [options.facts[own], ...Object.values(options.facts)].map(field => field?.[group] ?? []);
  for (const fact of [...fields, options.added[group] ?? []].flat()) {
    const key = fact.value.toLowerCase();
    if (!used.has(key) && !found.has(key)) found.set(key, fact);
  }
  const facts = [...found.values()].sort((a, b) => byName(a.value, b.value));
  list.innerHTML = `<option value="">выбрать из готовых…</option>` +
    facts.map((fact, i) => `<option value="${i}">${esc(fact.value)}</option>`).join("");
  list.onchange = () => {
    // значение выбрал пользователь, поэтому при смене сферы и чтении сайта оно остается
    addRow(group, {...facts[list.value], picked: true});
    check();
  };
}

// подставленное по отрасли, чего пользователь не выбирал и не менял
const guessed = row => row.fact.source === INDUSTRY && !row.fact.picked && read(row).source === INDUSTRY;

const typical = () => options.okved[$("okved").selectedIndex - 1]?.topics ?? [];
// вместе со сферой меняются описание из реестра и темы, подставленные по отрасли, остальное остается
$("okved").onchange = async () => {
  const {chosen, picked, topics} = profile, now = typical();
  const confirmed = key => picked.has(key) || topics.some(topic => topic.key === key && topic.reason !== USUAL);
  const stays = key => confirmed(key) || !usual.includes(key) || now.includes(key);
  chosen.topics = [...new Set([...chosen.topics.filter(stays), ...now.filter(topic => !usual.includes(topic))])];
  usual = now;
  if (params.has("inn") && !known.article && $("description").value === profile.description) $("description").value = "";
  picker("topics", options.topics);
  const okved = $("okved").value;
  if (!params.has("id") && okved) {
    const {ok, body} = await api("/api/typical?okved=" + okved);
    if (okved !== $("okved").value) return;           // сферу успели сменить еще раз
    if (ok) for (const group in body) {
      rows(group).filter(guessed).forEach(row => row.remove());
      const own = new Set(rows(group).map(row => read(row).value.toLowerCase()));
      body[group].filter(fact => !own.has(fact.value.toLowerCase())).forEach(fact => addRow(group, fact));
    }
  }
  check();
};

// темы, на которые указывают деньги компании: их добавляет пользователь
function offer() {
  const fresh = offers.filter(one => !profile.chosen.topics.includes(one.key));
  $("offers").innerHTML = fresh.map(one => `<p class="note">${esc(options.topics[one.key])}: ${esc(one.reason)}.
    <button type="button" class="link" data-key="${esc(one.key)}">Добавить тему</button></p>`).join("");
}
$("offers").onclick = ({target}) => {
  const found = offers.find(one => one.key === target.dataset.key);
  if (!found) return;
  profile.topics = [...profile.topics.filter(topic => topic.key !== found.key), found];
  profile.chosen.topics.push(found.key);
  changed = true;
  picker("topics", options.topics);
};

function pickers() {
  picker("topics", options.topics);
  picker("operating_regions", Object.fromEntries(options.regions.map(name => [name, name])));
  picker("countries", options.countries);
}

// выбранное из словаря, у каждого значения кнопка «убрать», и список, из которого можно добавить еще
function picker(id, all) {
  const chosen = profile.chosen[id];
  $(id).innerHTML = `<div class="chosen">${chosen.map((value, i) => `<span>${esc(all[value])}<button type="button"
    data-i="${i}" title="Убрать">×</button></span>`).join("")}</div><select><option value="">добавить…</option>
    ${Object.entries(all).filter(([value]) => !chosen.includes(value)).sort((a, b) => byName(a[1], b[1])).map(([value, name]) =>
      `<option value="${esc(value)}">${esc(name)}</option>`).join("")}</select>`;
  $(id).onclick = event => {
    if (!event.target.dataset.i) return;
    profile.picked.delete(...chosen.splice(event.target.dataset.i, 1));
    picker(id, all);
  };
  $(id).onchange = ({target}) => { chosen.push(target.value); profile.picked.add(target.value); picker(id, all); };
  if (id === "topics") offer();
}

function addRow(group, fact = {value: "", terms: []}) {
  const row = document.createElement("tr");
  row.fact = fact;
  const area = text => `<textarea rows="${Math.ceil(text.length / 38) || 1}">${esc(text)}</textarea>`;
  row.innerHTML = `<td>${area(fact.value)}</td><td>${area(fact.terms.join(", "))}</td><td></td>
    <td><button type="button" class="link">Убрать</button></td>`;
  row.querySelector("button").onclick = () => { row.remove(); ready(group); };
  row.onchange = check;
  $(group).append(row);
  return row;
}
$("exclude").onchange = check;
$("groups").onclick = event => {
  if (event.target.dataset.group) addRow(event.target.dataset.group).querySelector("textarea").focus();
};

// факт из строки формы. Короткий факт без слов для поиска ищется сам. Измененный факт больше не подтверждается прежним
// источником: его указал пользователь
function read(row) {
  const [value, words] = [...row.querySelectorAll("textarea")].map(field => field.value.trim());
  const terms = split(words).length || value.split(" ").length > 4 ? split(words) : [value];
  return {value, terms, source: value === row.fact.value && !row.fact.picked ? row.fact.source : USER};
}
const rows = group => [...$(group).rows].filter(row => read(row).value);

// сколько новостей за три дня находит каждая строка. Слишком общие слова сервис при сохранении уберет из поиска
let checks = 0;                                       // ответ на прежний запрос может прийти позже нового
async function check() {
  const turn = ++checks;
  Object.keys(GROUPS).forEach(ready);
  const all = Object.keys(GROUPS).flatMap(rows), exclude = split($("exclude").value);
  const rivals = rows("competitors"), terms = list => list.flatMap(row => read(row).terms);
  const {ok, body} = await api("/api/phrases", send({names: terms(rivals),
    phrases: [...new Set([...terms(all.filter(row => !rivals.includes(row))), ...exclude])]}));
  if (!ok || turn !== checks) return;
  $("excluded").textContent = exclude.length ? "Новостей с ними за три дня: " +
    exclude.reduce((sum, phrase) => sum + body.counts[phrase], 0) + "." : "";
  for (const row of all) {
    const {terms} = read(row), common = terms.filter(term => body.common.includes(term));
    const count = terms.reduce((sum, term) => sum + body.counts[term], 0);
    row.cells[2].className = common.length || !terms.length ? "warn" : "note";
    row.cells[2].textContent = !terms.length ? "укажите слова для поиска"
      : common.length ? `слишком общее, в поиске не участвует: ${common.join(", ")}`
      : (guessed(row) ? "типично для отрасли, " : {checko: "по данным Чекко, ", site: "с сайта, ", wiki: "из Википедии, ",
          report: "из отчета, ", news: "из новостей, ", payments: "из выписки банка, "}[
          read(row).source.replace(/\d$/, "")] ?? "") +
        (count ? `новостей: ${count}` : "пока не встречалось");
  }
}

// значения из сохраненных профилей: лишнее пользователь убирает из списков
function addedValues() {
  const groups = Object.entries(GROUPS).filter(([group]) => options.added[group]?.length);
  $("added-field").hidden = !groups.length;
  $("added").innerHTML = groups.map(([group, [title]]) => `<h3>${title}</h3><div class="chosen">` +
    options.added[group].map(fact => fact.value).sort(byName).map(value => `<span>${esc(value)}<button type="button"
      data-part="${group}" data-value="${esc(value)}" title="Убрать из списков">×</button></span>`).join("") +
    "</div>").join("");
}
$("added").onclick = async event => {
  const {part, value} = event.target.dataset;
  if (!part || !(await api("/api/ready/forget", send({group: part, value}))).ok) return;
  await loadOptions();
  ready(part);
};

function sources() {
  $("sources-field").hidden = !profile.sources.length;
  $("sources").innerHTML = profile.sources.map(s => (s.url
    ? `<a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.title)}</a>` : esc(s.title)) +
    ` <span class="note">на ${new Date(s.accessed).toLocaleDateString("ru")}</span>`).join(", ");
}

// многие сайты не отдают страницы программам, тогда текст о компании можно вставить в поле под адресом
$("site").oninput = () => { $("text").value = ""; $("text").hidden = true; };
const say = text => { $("site-note").textContent = text; };
$("report").onchange = async () => {
  const file = $("report").files[0], tell = text => { $("report-note").textContent = text; };
  report = {text: "", title: ""};
  if (!file) return tell("Файл не выбран.");
  tell("Ищу в отчете страницы о продукции, сырье и рынках…");
  const {ok, body} = await api("/api/document", {method: "POST", body: file, headers: {"Content-Type": "application/pdf"}});
  if (!ok) return tell(body.detail);
  report = {text: body.text, title: "Годовой отчет: " + file.name.slice(0, 150)};
  tell(`Выбраны страницы ${body.pages.join(", ")} из ${body.total}. Нажмите «Дополнить из источников».`);
};
$("bank").onchange = async () => {
  const file = $("bank").files[0], tell = text => { $("bank-note").textContent = text; };
  if (!file) return tell("Файл не выбран.");
  const {ok, body} = await api("/api/payments?okved=" + $("okved").value,
    {method: "POST", body: file, headers: {"Content-Type": "text/plain"}});
  if (!ok) return tell(body.detail);
  let added = 0;
  for (const group in body.facts) {
    const told = new Set(body.facts[group].map(fact => fact.value.toLowerCase()));
    rows(group).filter(row => guessed(row) && told.has(read(row).value.toLowerCase())).forEach(row => row.remove());
    const present = new Set(rows(group).map(row => read(row).value.toLowerCase()));
    for (const fact of body.facts[group].filter(fact => !present.has(fact.value.toLowerCase()))) added += !!addRow(group, fact);
  }
  if (body.finance)                                    // доли из выписки точнее отчетности, сведения о долге остаются
    $("finance").value = `${body.finance} ${$("finance").value.replace(/Платежи[^.]*\.\s*/g, "")}`.trim();
  offers = [...offers.filter(one => !body.offers.some(fresh => fresh.key === one.key)), ...body.offers];
  profile.sources = [...profile.sources.filter(source => source.id !== body.source.id), body.source];
  changed = true;
  offer();
  sources();
  check();
  tell(`Добавлено фактов: ${added}. ${body.finance} Уберите контрагентов, новости о которых не нужны.`);
};
$("read").onclick = async () => {
  const offer = reason => {
    $("text").hidden = false;
    say(reason + " Откройте сайт в браузере, скопируйте текст о компании, вставьте его ниже и нажмите кнопку еще раз.");
  };
  const name = $("name").value.trim(), site = $("site").value.trim(), text = $("text").value.trim();
  if (!name) return say("Укажите название компании.");
  $("read").disabled = true;
  say(`Модель читает ${[report.text && "отчет", site && "сайт", known.article && "статью в Википедии", "новости о компании"]
    .filter(Boolean).join(", ")}, это занимает ` +
      "несколько минут…");
  const {ok, status, body} = await api("/api/site", send({name, site, text, article: known.article,
    aliases: split($("aliases").value).slice(0, 50),
    report: report.text, report_title: report.title, known: Object.keys(GROUPS).flatMap(rows)
      .filter(row => !guessed(row)).map(read).flatMap(fact => [fact.value, ...fact.terms]).slice(0, 500)}));
  $("read").disabled = false;
  if (status === 502) return offer(body.detail);
  if (!ok) return say(body.detail);
  const present = new Set(Object.keys(GROUPS).flatMap(rows).filter(row => !guessed(row))
    .map(row => read(row).value.toLowerCase()));
  const facts = Object.entries(body.facts).flatMap(([group, list]) => list.map(fact => [group, fact]))
    .filter(([, fact]) => !present.has(fact.value.toLowerCase()));
  // предположение по отрасли, которое подтвердилось текстом, заменяется, остальные остаются с половинным весом
  const told = new Set(facts.map(([, fact]) => fact.value.toLowerCase()));
  Object.keys(GROUPS).flatMap(rows).filter(row => guessed(row) && told.has(read(row).value.toLowerCase()))
    .forEach(row => row.remove());
  facts.forEach(([group, fact]) => addRow(group, fact));
  changed = true;
  let added = facts.length;
  for (const id of ["countries", "operating_regions"]) {
    const fresh = body[id].filter(place => !profile.chosen[id].includes(place));
    profile.chosen[id].push(...fresh);
    added += fresh.length;
  }
  $("read-sources").innerHTML = body.read.map(({name, url, facts, problem}) => `<li>${esc(name)}${
    url ? " " + esc(new URL(url).hostname) : ""}: ${problem ? esc(problem) : facts ? "фактов " + facts
    : "новых фактов нет"}</li>`).join("");
  if (!added) return offer("В тексте не нашлось новых фактов.");
  const fresh = new Set(body.sources.map(source => source.id));
  profile.sources = [...profile.sources.filter(source => !fresh.has(source.id)), ...body.sources];
  pickers();
  sources();
  say(`Добавлено фактов: ${added}, отброшено: ${body.dropped} (нет в тексте, слишком общие или уже есть). ` +
    "Просмотрите их и уберите лишнее: непроверенные факты приводят в ленту чужие новости.");
  if (body.problem) $("text").hidden = false;           // сайт закрыт для программ: текст с него можно вставить
  check();
};

$("form").onsubmit = async event => {
  event.preventDefault();
  const {chosen, picked, ...saved} = profile, button = $("form").querySelector("button.main");
  button.disabled = true;                             // второе нажатие создало бы вторую такую же компанию
  const reasons = Object.fromEntries(profile.topics.filter(t => !picked.has(t.key)).map(topic => [topic.key, topic]));
  const {ok, body} = await api("/api/company/" + profile.id, send({...saved, ...chosen,
    name: $("name").value.trim(), aliases: split($("aliases").value), okved: $("okved").value,
    description: $("description").value.trim(), finance: $("finance").value.trim(), region: $("region").value, exclude: split($("exclude").value),
    topics: chosen.topics.map(key => reasons[key] ?? {key, source: USER,
      reason: usual.includes(key) && !picked.has(key) ? USUAL : "указано пользователем"}),
    ...Object.fromEntries(Object.keys(GROUPS).map(group => [group, rows(group).map(read)]))}, "PUT"));
  changed = !ok;
  button.disabled = ok;
  if (ok) location.href = "feed.html?company=" + body.id;
  else $("problem").textContent = body.detail;
};

$("remove").onclick = async () => {
  if (!confirm($("remove").textContent + "?")) return;
  const {ok, body} = await api("/api/company/" + profile.id, {method: "DELETE"});
  changed &&= !ok;
  if (ok) location.href = $("remove").textContent.startsWith("Удалить") ? "/" : $("back").href;
  else $("problem").textContent = body.detail;
};

// сайт новой компании сервис ищет сам. Если на нем есть ИНН компании, сразу читает, иначе адрес проверяет пользователь
async function readSite() {
  if (!profile.inn) {                                 // сайт ищется по ИНН, без него остаются Викиданные и статья
    $("site").value = known.site ?? "";
    return $("read").click();
  }
  say("Ищу сайт компании…");
  const {ok, body} = await api("/api/find-site?" + new URLSearchParams({name: profile.name, inn: profile.inn,
    known: known.site ?? ""}));
  if ($("site").value) return;                        // пользователь уже указал адрес
  if (!ok || !body.site) {
    if (known.article) return $("read").click();
    return say("Сайт компании найти не удалось. Укажите адрес, и модель допишет факты с него.");
  }
  $("site").value = body.site;
  if (body.sure) return $("read").click();
  $("site-note").innerHTML = `Похоже, это сайт компании: <a href="${esc(body.site)}" target="_blank" rel="noopener">` +
    "откройте</a> и проверьте. Если он верный, нажмите «Дополнить из источников».";
}

async function loadOptions() {
  options = (await api("/api/options")).body;
  addedValues();
}

profile = await open();
if (profile) await loadOptions();
if (profile) fill();
if (profile && isNew) readSite();
