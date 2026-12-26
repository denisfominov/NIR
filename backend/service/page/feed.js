// Лента компании: профиль слева, новости с причинами показа, отметки пользователя.
import {$, api, esc, pause, plural, send, short, time} from "./common.js";
import {KINDS, digestActions} from "./digest.js";

const ABOUT = {
  profile: `Сервис ищет в новостях название компании, ее продукцию, сырье, рынки, темы и отрасль из профиля и складывает
    баллы за найденное, свежие новости получают больше. Языковая модель не участвует.`,
  links: `До 40 новостей, отобранных по профилю и по словам, читает языковая модель на этом компьютере. Она указывает, с
    каким фактом профиля связана новость, и приводит цитату. Сервис проверяет, что цитата есть в тексте, и сам считает
    баллы. Первый расчет занимает несколько минут, до его конца показана лента «По профилю».`,
  learned: `Порядок считает алгоритм, который обучен на оцененных новостях: на размеченной выборке и на ваших отметках
    «полезно», «средне», «неважно».`,
  search: `Показаны новости, где есть все слова запроса в любой форме. Выше те, что лучше подходят к запросу и связаны с
    профилем компании.`,
};
// роль пока не влияет на ленту: выбор показывает, как сервис будет развиваться
const ROLES = {"вся компания": "", "генеральный директор": "упоминаниях компании, санкциях и рынках сбыта",
  "коммерческий директор": "покупателях, спросе и ценах", "юрист": "регулировании, санкциях и пошлинах",
  "бухгалтер": "налогах, ключевой ставке и курсе рубля", "инженер": "продукции, сырье и поставщиках"};
const LEVELS = {company: "Названа компания", business: "Продукция и рынки", industry: "Отрасль и темы",
                other: "Связи с профилем нет"};
const GRADES = {useful: "полезно", medium: "средне", useless: "неважно"};
const PAGE = 20;

const state = {method: "profile", hours: "72", order: "score", level: "", mark: "", fact: ""};
const impacts = {}, notes = {};           // оценки влияния и сообщения о них, ключ – «компания/новость»
const key = n => `${$("company").value}/${n.id}`;
const MARKS = {fresh: ["новые", n => n.fresh], useful: ["полезные", n => n.grade === "useful"],
               risk: ["риски", n => impacts[key(n)]?.kind === "risk"],
               opportunity: ["возможности", n => impacts[key(n)]?.kind === "opportunity"],
               events: ["без высказываний и встреч", n => !n.said]};
let items = [], shown = [];               // новости ленты и те из них, что сейчас на странице
let names = {}, weights = {}, health = {};  // названия фактов профиля, их веса после отметок, состояние сервиса
let feedAt = "", searched = "", limit = PAGE, unfolded = new Set(), stale = false;
let last = 0;                             // номер запроса: ответ на устаревший (сменили компанию) не показывается

// состояние ленты в адресе: ссылку можно сохранить или переслать. На странице время местное, в адресе – UTC
const params = new URLSearchParams(location.search);
const moment = () => $("at").value ? new Date($("at").value).toISOString().slice(0, 16) : "";
const setMoment = at => { $("at").value = new Date(at - at.getTimezoneOffset() * 60000).toISOString().slice(0, 16); };
const at = new Date((params.get("at") || "").slice(0, 16) + "Z");
if (!isNaN(at)) setMoment(at);
$("q").value = params.get("q") || "";

function press(id, value) {
  const button = $(id).querySelector(`button[data-v="${value}"]`);
  if (button) state[id] = value;
  $(id).querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.v === state[id]));
}
for (const id of ["method", "hours", "order"]) {
  press(id, params.get(id));
  $(id).onclick = event => {
    if (!event.target.dataset.v) return;
    press(id, event.target.dataset.v);
    id === "order" ? refresh() : load();
  };
}
let typing;
$("at").onchange = () => { clearTimeout(typing); typing = setTimeout(load, 800); };  // дату набирают по частям
$("company").onchange = () => { state.fact = ""; showProfile(); load(); };
for (const type of ["change", "search"])  // search – крестик в поле, его событие есть не во всех браузерах
  $("q").addEventListener(type, () => { if ($("q").value.trim() !== searched) load(); });

$("role").innerHTML = Object.keys(ROLES).map(role => `<option>${role}</option>`).join("");
$("role").onchange = about;

function about() {
  const role = $("role").value;
  $("about").innerHTML = ABOUT[searched ? "search" : state.method] +
    (state.method === "learned" && !searched ? ` <button class="link" id="train">Обучить на моих отметках</button>
      <span id="train-note" class="note">Поставлено отметок: ${health.marks ?? 0}, из них алгоритм пока не учел:
      ${health.untaught ?? 0}.</span>` : "") +
    (ROLES[role] ? `<br><span class="note">Роль «${role}»: выше должны стоять новости о ${ROLES[role]}. Пока это план,
      лента для всех ролей одинаковая.</span>` : "");
}
$("about").onclick = event => { if (event.target.id === "train") train(); };

async function showProfile() {
  const company = $("company").value;
  document.title = $("company").selectedOptions[0].text + " – новости";
  const {ok, body: p} = await api(`/api/company/${company}`);
  if (company !== $("company").value) return;
  if (!ok) { $("profile").textContent = p.detail; return; }
  const groups = {"Продукция": p.products, "Сырье и затраты": p.inputs, "Рынки": p.markets, "Покупатели": p.customers,
                  "Поставщики": p.suppliers, "Темы": p.topics, "География": p.geo};
  names = {name: "название компании", industry: "отрасль"};
  Object.values(groups).flat().forEach(f => { names[f.key] = f.text; });
  const fact = f => `<button class="fact" data-fact="${esc(f.key)}"><span>${esc(f.text)}</span><i></i><b></b></button>`;
  const bare = ![p.products, p.inputs, p.markets, p.customers, p.suppliers].some(list => list.length);
  $("profile").innerHTML = `<h1>${esc(p.name)}</h1><p class="note">${esc(p.industry)}</p><p>${esc(p.description)}</p>
    ${bare ? "<p>Пока известны только отрасль и темы, поэтому в ленте много общих новостей. Добавьте в профиль " +
      "продукцию, сырье и рынки.</p>" : ""}
    <p><a href="company.html?id=${esc(company)}">Изменить профиль</a>
    <span class="note">проверен ${new Date(p.checked).toLocaleDateString("ru")}</span></p>
    ${p.old ? `<p class="warn">Профиль не проверяли больше полугода. Откройте его, исправьте устаревшее и сохраните.</p>`
      : ""}
    <p class="note">Ниже факты, по которым ищутся новости, справа – сколько новостей ленты связано с каждым. Нажмите на
    факт, чтобы оставить только их.</p>
    ${Object.entries(groups).filter(([, list]) => list.length).map(([title, list]) =>
      `<h3>${title}</h3>${list.map(fact).join("")}`).join("")}
    ${p.profile.exclude.length ? `<h3>Не показывать</h3><p>${esc(p.profile.exclude.join(", "))}</p>` : ""}
    <p class="note" id="taught"></p>`;
  markProfile();
}

// сколько новостей ленты дал каждый факт и как отметки изменили его вес
function markProfile() {
  const counts = {};
  items.forEach(n => new Set(n.why.map(w => w.fact)).forEach(fact => { counts[fact] = (counts[fact] || 0) + 1; }));
  $("profile").querySelectorAll(".fact").forEach(button => {
    const {fact} = button.dataset, weight = weights[fact] ?? 1;
    button.querySelector("b").textContent = counts[fact] || "";
    button.querySelector("i").textContent = weight === 1 ? "" : "×" + weight.toFixed(2).replace(".", ",");
    button.classList.toggle("zero", !counts[fact]);
    button.classList.toggle("on", state.fact === fact);
  });
  if ($("taught")) $("taught").innerHTML = Object.keys(weights).length
    ? `Множитель ×… показывает, как ваши отметки изменили вес факта.
      <button class="link">Снять все отметки</button>` : "";
}
$("profile").onclick = event => {
  const fact = event.target.closest(".fact")?.dataset.fact;
  if (event.target.closest("#taught button")) clearMarks();
  if (!fact) return;
  state.fact = state.fact === fact ? "" : fact;
  refresh();
};
// новости, связанные с фактом под курсором, подсвечиваются
$("profile").onmouseover = event =>
  near(n => n.why.some(w => w.fact === event.target.closest(".fact")?.dataset.fact));
$("profile").onmouseleave = () => near(() => false);
const near = test => document.querySelectorAll(".news").forEach(row =>
  row.classList.toggle("near", test(items.find(n => n.id === row.dataset.id))));

// «новые» – попавшие в базу после прошлого просмотра этой компании. Загрузки с перерывами до получаса – один просмотр
function lastVisit(company, now) {
  const visit = JSON.parse(localStorage.getItem("visit:" + company)) || {before: 0, last: 0};
  if (now - visit.last > 30 * 60000) visit.before = visit.last;
  visit.last = Math.max(visit.last, now);
  localStorage.setItem("visit:" + company, JSON.stringify(visit));
  return visit.before;
}

async function load() {
  const request = ++last, company = $("company").value;
  const query = new URLSearchParams({method: state.method, hours: state.hours});
  searched = $("q").value.trim();
  if (moment()) query.set("at", moment());
  if (searched) query.set("q", searched);
  history.replaceState(null, "", `?company=${company}&${query}`);
  query.set("k", 50);
  items = [];  // счетчики фактов в профиле не должны показывать прежнюю ленту
  [limit, unfolded, stale] = [PAGE, new Set(), false];
  markProfile();
  about();
  $("method").classList.toggle("idle", Boolean(searched));  // порядок в поиске от режима не зависит
  $("panel").hidden = true;
  $("feed").innerHTML = "";
  $("summary").textContent = "";
  const say = html => { $("progress").innerHTML = html; };
  say("Загружаю новости…");
  const get = () => api(`/api/feed/${company}?${query}`);
  let answer = await get(), lost = 0, tried = false;
  // долгий расчет идет на сервере в фоне. Если сервер перезапускают, страница минуту ждет его и продолжает
  while ((answer.status === 202 || lost && !answer.status && lost < 30) && request === last) {
    lost = answer.status ? 1 : lost + 1;
    const {done, total, ahead} = answer.body;
    const until = items.length ? " Пока ниже лента «По профилю»." : "";
    if (!answer.status) say("Сервер не отвечает, жду его…");
    else if (ahead) say(`Расчет в очереди, перед ним: ${ahead}.` + until);
    else say((state.method === "links" ? "Модель читает новости" : "Готовлю новости к сравнению")
      + (total ? `: ${done} из ${total} <progress max="${total}" value="${done}"></progress>` : "…") + until);
    if (answer.status && !items.length && !tried) {    // пока идет долгий расчет, можно читать готовую ленту
      tried = true;
      const quick = await api(`/api/feed/${company}?${new URLSearchParams({...Object.fromEntries(query), method: "profile"})}`);
      if (request !== last) return;
      if (quick.ok && quick.body.news.length) show(quick.body, company);
      continue;
    }
    await pause(2000);
    answer = await get();
  }
  if (request !== last) return;
  if (!answer.ok) return say(esc(answer.body.detail));
  say("");
  if (tried && scrollY > 300) {                        // пользователь читает: порядок под ним сам не меняется
    say('Расчет готов. <button class="link">Показать новый порядок</button>');
    await new Promise(click => { $("progress").querySelector("button").onclick = click; });
    if (request !== last) return;
    say("");
    answer = await get();                              // за это время могли появиться отметки
    if (request !== last) return;
    if (answer.status !== 200) return load();
    scrollTo(0, 0);
  }
  show(answer.body, company);
  status();
}

function show(body, company) {
  ({at: feedAt, weights} = body);
  const before = searched || moment() ? 0 : lastVisit(company, Date.parse(feedAt));
  items = body.news.map((n, i) => ({...n, rank: i + 1, fresh: before > 0 && Date.parse(n.saved_at) > before}));
  items.found = body.found;
  render();
}

// новости, связанные с компанией только общей темой, после двух первых сворачиваются: иначе все первое место занимает,
// например, ключевая ставка. Тема новости – та из ее тем, которая в ленте встречается чаще.
// Биржевые сводки собраны в конце одной строкой, в любом порядке ленты
const MARKET = "market";
function fold(all, byTopic) {
  const list = all.filter(n => !n.market), market = all.filter(n => n.market);
  const topics = n => n.why.filter(w => w.fact.startsWith("topic:")).map(w => w.fact);
  const general = n => n.level === "industry" && n.why.every(w => /^(topic|geo):/.test(w.fact));
  const counts = {}, seen = {}, rows = [];
  list.filter(general).forEach(n => topics(n).forEach(t => { counts[t] = (counts[t] || 0) + 1; }));
  for (const n of list) {
    const topic = byTopic && general(n) && topics(n).sort((a, b) => counts[b] - counts[a])[0];
    const number = topic ? seen[topic] = (seen[topic] || 0) + 1 : 0;
    if (number <= 2 || unfolded.has(topic)) rows.push(n);
    else if (number === 3) rows.push({topic, hidden: 1});
    else rows.find(row => row.topic === topic).hidden++;
  }
  return rows.concat(unfolded.has(MARKET) || !market.length ? market : {topic: MARKET, hidden: market.length});
}

function render() {
  const count = test => items.filter(test).length;
  const filter = (group, value, title, number) => number || state[group] === value
    ? `<button class="filter ${state[group] === value ? "on" : ""}" data-group="${group}" data-value="${value}">
      ${title.toLowerCase()} ${number}</button>` : "";
  const filtered = state.level || state.mark || state.fact;
  const list = items.filter(n => (!state.level || n.level === state.level) &&
    (!state.mark || MARKS[state.mark][1](n)) && (!state.fact || n.why.some(w => w.fact === state.fact)));
  if (state.order === "time") list.sort((a, b) => b.published_at.localeCompare(a.published_at));
  const rows = filtered || searched ? list : fold(list, state.order !== "time");
  shown = rows.slice(0, limit).filter(row => row.id);
  $("summary").innerHTML = `<button class="filter ${filtered ? "" : "on"}" data-group="all">все
    ${items.length}${items.found > items.length ? " (найдено " + items.found + ")" : ""}</button>` +
    Object.entries(LEVELS).map(([v, title]) => filter("level", v, title, count(n => n.level === v))).join("") +
    // фильтр, под который подходит вся лента, ничего не меняет и не показывается
    Object.entries(MARKS).map(([v, [title, test]]) => filter("mark", v, title, count(test) % items.length)).join("") +
    (state.fact ? `<button class="filter on" data-group="fact">${esc(names[state.fact])} – убрать</button>` : "") +
    (stale ? '<button class="link" data-group="reload">Пересчитать порядок с новыми отметками</button>' : "") +
    '<button class="link right" data-group="digest">Дайджест</button>';
  markProfile();
  const empty = items.length ? "Под выбранный фильтр новостей нет."
    : searched ? "По этому запросу за выбранный период новостей нет." : "За выбранный период подходящих новостей нет.";
  // в спокойный день прямых новостей может не быть, и первые места занимают общие темы: об этом лучше сказать сразу
  const quiet = list.length && !filtered && !searched && !items.some(n => n.level === "company" || n.level === "business");
  const week = state.hours === "168" ? "" : '<button class="link" data-hours="168">Показать за неделю</button>';
  $("feed").innerHTML = (quiet ? `<p class="more">Сервис не нашел за этот период новостей, в которых названы компания, ее
    продукция или рынки. Ниже новости ее отрасли и общих тем, важных среди них может не быть. ${week}</p>` : "") +
    (rows.slice(0, limit).map(row => row.id ? news(row) : `<div class="more">
      <button class="link" data-topic="${esc(row.topic)}">Еще
      ${row.topic === MARKET ? plural(row.hidden, "биржевая сводка", "биржевые сводки", "биржевых сводок")
        : `${plural(row.hidden, "новость", "новости", "новостей")} по теме «${esc(names[row.topic])}»`}</button></div>`).join("") +
    (rows.length > limit ? '<div class="more"><button data-topic="">Показать еще</button></div>' : "")
    || `<p class="more">${empty}</p>`);
}
const refresh = () => { if (items.length) render(); };  // пока лента загружается, рисовать нечего

$("summary").onclick = event => {
  const {group, value} = event.target.closest("button")?.dataset ?? {};
  if (group === "digest") $("panel").hidden = !$("panel").hidden;
  else if (group === "reload") load();
  else if (group === "all") Object.assign(state, {level: "", mark: "", fact: ""});
  else if (group) state[group] = state[group] === value ? "" : value ?? "";  // повторное нажатие снимает фильтр
  if (group && group !== "reload") refresh();
};

// слова, по которым новость связана с профилем, подчеркиваются в заголовке и анонсе
function underline(text, why) {
  const quotes = why.map(w => w.quote).filter(Boolean).sort((a, b) => b.length - a.length)
    .map(quote => quote.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (!quotes.length) return esc(text);
  return text.split(new RegExp(`(?<![\\p{L}\\d])(${quotes.join("|")})(?![\\p{L}\\d])`, "giu"))
    .map((part, i) => i % 2 ? `<mark>${esc(part)}</mark>` : esc(part)).join("");
}

function news(n) {
  const link = (url, html) => url ? `<a href="${esc(url)}" target="_blank" rel="noopener">${html}</a>` : html;
  const outlets = n.outlets.map(outlet => link(outlet.url, esc(outlet.name))).join(", ");
  // если фразы нет в заголовке и анонсе, показывается место статьи, где она встретилась
  const quote = w => w.place ? `в статье «${underline(w.place, [w])}»` : `«${esc(w.quote)}»`;
  const reason = w => `<li>${w.fact === "name" ? "" : esc(short(w.reason)) + ": "}${quote(w)}${
    w.why ? ". " + esc(w.why[0].toUpperCase() + w.why.slice(1)) : ""}</li>`;
  const asked = impacts[key(n)] || notes[key(n)];
  return `<div class="news ${n.grade === "useless" ? "off" : ""}" data-id="${esc(n.id)}">
    <div class="place">${n.rank}</div>
    <div><h3>${link(n.url, underline(n.title, n.why))}</h3>
      <p class="meta">${n.fresh ? "<b>Новая.</b> " : ""}${esc(n.source)}, ${time(n.published_at)}${
        outlets ? ". Также: " + outlets : ""}</p>
      ${n.summary ? `<p class="lead">${underline(n.summary, n.why)}</p>` : ""}${impactHtml(n)}
      <div class="actions">${asked ? "" : '<button class="link ask">Чем важна для компании</button>'}
        <span class="grade">Отметить: ${Object.entries(GRADES).map(([grade, title]) => `<button
          class="${n.grade === grade ? "on" : ""}" data-grade="${grade}">${title}</button>`).join("")}</span></div>
    </div>
    <div class="why"><b>${LEVELS[n.level]}</b><ul>${n.why.map(reason).join("")}</ul>${n.doubts.map(doubt =>
      `<p class="note">Балл вдвое меньше: ${esc(doubt)}.</p>`).join("")}</div></div>`;
}

function impactHtml(n) {
  const r = impacts[key(n)], note = notes[key(n)];
  if (!r) return note ? `<p class="impact note">${esc(note)}</p>` : "";
  return `<div class="impact"><b class="${r.kind}">${KINDS[r.kind]}.</b> ${esc(r.effect)}
    ${r.action ? `<b>Что сделать:</b> ${esc(r.action)}` : ""}
    <div class="note">Основание: «${esc(r.quote)}». Текст написала языковая модель, цитата сверена с новостью.
    Риск или возможность модель часто находит и в неважных новостях.</div></div>`;
}

$("feed").onclick = event => {
  const button = event.target.closest("button"), {topic, grade, hours} = button?.dataset ?? {};
  if (hours) return press("hours", hours), load();
  if (topic) unfolded.add(topic);
  else if (topic === "") limit += PAGE;
  if (topic !== undefined) return refresh();
  const n = items.find(item => item.id === button?.closest(".news").dataset.id);
  if (n) grade ? mark(n, grade) : ask(n);
};

// ответ сохраняется под той компанией, для которой его просили: пока модель читает, компанию могут сменить
async function ask(n) {
  const slot = key(n);
  notes[slot] = "Модель читает новость, около 10 секунд…";
  refresh();
  const {ok, body} = await api(`/api/impact/${slot}`);
  if (ok && !body.error) impacts[slot] = body;
  notes[slot] = body.error || body.detail;
  refresh();
  return ok && !body.error;
}

async function mark(n, grade) {
  const next = n.grade === grade ? "" : grade;  // повторное нажатие снимает отметку
  const {ok, body} = await api("/api/feedback", send({company_id: $("company").value, news_id: n.id, grade: next,
    facts: n.why.map(w => w.fact).filter(fact => fact !== "query"), hours: Number(state.hours), at: feedAt}));
  if (!ok) { alert("Отметка не сохранилась. " + body.detail); return; }
  [n.grade, weights, stale] = [next, body.weights, !searched && state.method !== "learned"];
  refresh();
  if (state.method === "learned") { await status(); about(); }
}

async function clearMarks() {
  if (!confirm("Снять все отметки этой компании? Веса фактов станут исходными.")) return;
  await api(`/api/feedback/${$("company").value}`, {method: "DELETE"});
  load();
}

digestActions({
  news: () => shown.filter(n => n.grade !== "useless"), impact: n => impacts[key(n)], ask, request: () => last,
  title: () => ({company: $("company").selectedOptions[0].text, period: (searched ? `Поиск «${searched}»` : "Лента") +
    ` за ${{24: "сутки", 72: "3 дня", 168: "неделю"}[state.hours]} на ${time(feedAt)}`}),
});

// обучение идет на сервере в фоне до полуминуты, страница ждет и сообщает результат
async function train() {
  const note = text => { if ($("train-note")) $("train-note").textContent = text; };
  let {ok, body: job} = await api("/api/train", {method: "POST"});
  while (ok && job.state === "running") {
    note("Идет обучение, до полуминуты…");
    await pause(2000);
    ({ok, body: job} = await api("/api/train"));
  }
  if (!ok || job.state !== "done") return note(job.error || job.detail);
  await load();
  note(`Готово, учтено отметок: ${job.used}` +
    (job.used < job.marks ? ` из ${job.marks}, новостей остальных уже нет в базе.` : "."));
}

// когда последний раз собирались новости: если сборщик стоит, лента «на сейчас» пустеет, и это видно сразу
async function status() {
  const {ok, body} = await api("/api/health"), collected = Date.parse(body.last_collected);
  health = ok ? body : {};
  const old = ok && !moment() && !(Date.now() - collected < 3.6e6);
  $("status").classList.toggle("warn", !ok || old);
  $("status").innerHTML = !ok ? esc(body.detail) : (!collected ? "Новости еще не собирались. "
    : moment() ? "" : `Новости собраны ${time(body.last_collected)}, за сутки ${body.news_last_day}. `)
    + (old && collected ? `С тех пор сборщик не запускался, лента на текущий момент неполная.
      <button class="link" id="then">Показать на момент сбора</button> ` : "")
    + (!moment() && collected > Date.parse(feedAt) ? '<button class="link" id="again">Обновить ленту</button> ' : "")
    + (body.model ? "" : "Языковая модель недоступна: не работают режим «С чтением новостей» и оценка влияния.");
}
$("status").onclick = event => {
  if (!event.target.matches("button")) return;
  if (event.target.id === "then") setMoment(new Date(health.last_collected));
  load();
};

const {ok, body: companies} = await api("/api/companies");
if (ok) {
  $("company").innerHTML = companies.map(c => `<option value="${esc(c.id)}">${esc(c.name)}</option>`).join("");
  if (companies.some(c => c.id === params.get("company"))) $("company").value = params.get("company");
  showProfile();
  await status();
  setInterval(status, 60000);
  load();
} else $("summary").textContent = companies.detail;
