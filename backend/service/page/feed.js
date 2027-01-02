// Лента компании: профиль слева, новости с причинами показа, отметки пользователя.
import {$, api, esc, pause, plural, send, short, time} from "./common.js";
import {KINDS, digestActions, ended} from "./digest.js";
import {watch, watched} from "./notify.js";
import {newSheet, record, watchBlock} from "./seen.js";

const ABOUT = {
  profile: `<b>Какие новости касаются компании.</b> Сервис ищет в новостях слова и фразы из профиля, конкурентов и то,
    что близко к профилю по смыслу. Затем языковая модель читает начало каждой новости и решает, о делах ли компании
    событие или слова из профиля стоят в нем случайно. Случайные новости убраны в конец.`,
  impact: `<b>Что новость даст компании.</b> Языковая модель читает до конца первые новости ленты «По профилю» и
    продумывает последствия: какие возможности и риски они несут, при каком условии и когда, что проверить. Факты и
    цитаты в разборе сверены с профилем и текстом новости, сами выводы – предположения модели, верны они не всегда.`,
  learned: `Порядок считает алгоритм, который обучен на оцененных новостях: на размеченной выборке и на отметках
    «полезно», «средне», «неважно».`,
  search: `Сервис ищет новости, где есть все слова запроса в любой форме. Выше те, что лучше подходят к запросу и связаны
    с профилем компании. Чтобы получить ответ, а не список, задайте вопрос и закончите его знаком «?».`,
  question: `Сервис нашел новости, самые близкие к вопросу, по словам, по смыслу и по профилю компании. Модель отвечает
    только по ним и ссылается на новость, без цитаты из нее утверждение не показывается.`,
};
// роль пока не влияет на ленту: выбор показывает, как сервис будет развиваться
const ROLES = {"вся компания": "", "генеральный директор": "упоминаниях компании, санкциях и рынках сбыта",
  "коммерческий директор": "покупателях, спросе и ценах", "юрист": "регулировании, санкциях и пошлинах",
  "бухгалтер": "налогах, ключевой ставке и курсе рубля", "инженер": "продукции, сырье и поставщиках"};
const LEVELS = {company: "Названа компания", business: "Продукция и рынки", industry: "Отрасль и темы",
                other: "Связи с профилем нет"};
// ответ модели, как событие связано с компанией: ступени 0–3 из backend/llm/prompts/context_v2.md
const STEPS = ["связь слабая", "фон: прогнозы, обзоры и чужие рынки", "дойдет до компании через ее рынок или правила",
               "касается самой компании, ее продукции или партнеров"];
const GRADES = {useful: "полезно", medium: "средне", useless: "неважно"};
// почему новость неважна: от причины зависит, веса каких фактов меняет отметка (backend/service/reasons.py)
const REASONS = {sense: "слово в другом смысле", general: "слишком общая", market: "не наш рынок или регион",
                 known: "уже известно"};
const TERMS = {"сразу": "Скажется сразу", "месяцы": "Скажется за месяцы", "годы": "Скажется за годы"};
const PAGE = 20;
const PERIODS = {24: "сутки", 168: "неделю", 720: "месяц", 2160: "три месяца"};   // часы и название периода

const state = {method: "profile", hours: "168", order: "score", level: "", mark: "", fact: "", type: ""};
// разборы влияния, сообщения о них и новости, разбор которых попросил пользователь. Ключ – «компания/новость»
const impacts = {}, notes = {}, asked = new Set();
const key = n => `${$("company").value}/${n.id}`;
// в ленте «По профилю» разбор показывается, только если его попросили: этим режимы и отличаются
const impact = n => state.method === "impact" || asked.has(key(n)) ? impacts[key(n)] : undefined;
const MARKS = {fresh: ["новые", n => n.fresh], useful: ["полезные", n => n.grade === "useful"],
               opportunity: ["возможности", n => impact(n)?.gain], risk: ["риски", n => impact(n)?.loss],
               events: ["без высказываний и встреч", n => !n.said]};
let items = [], shown = [];               // новости ленты и те из них, что сейчас на странице
let names = {}, weights = {}, health = {};  // названия фактов профиля, их веса после отметок, состояние сервиса
let feedAt = "", searched = "", limit = PAGE, unfolded = new Set(), stale = false;
let waiting = new Set(), drawn = [];      // новости, которые модель разберет следующими, и HTML показанных блоков
let deep = "";                            // лента, все первые новости которой пользователь попросил разобрать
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
// период из ссылки, для которого нет кнопки, например hours=72: кнопка добавляется
const linked = Number(params.get("hours"));
if (linked > 0 && !PERIODS[linked]) {
  PERIODS[linked] = linked % 24 ? linked + " ч" : linked / 24 + " дн.";
  $("hours").insertAdjacentHTML("beforeend", `<button data-v="${linked}">${PERIODS[linked]}</button>`);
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
$("company").onchange = () => { state.fact = state.type = ""; showProfile(); load(); };
for (const type of ["change", "search"])  // search – крестик в поле, его событие есть не во всех браузерах
  $("q").addEventListener(type, () => { if ($("q").value.trim() !== searched) load(); });

$("role").innerHTML = Object.keys(ROLES).map(role => `<option>${role}</option>`).join("");
$("role").onchange = about;

function about() {
  const role = $("role").value;
  $("about").innerHTML = ABOUT[searched.endsWith("?") ? "question" : searched ? "search" : state.method] +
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
                  "Поставщики": p.suppliers, "Конкуренты": p.competitors, "Темы": p.topics, "География": p.geo};
  names = {name: "название компании", industry: "отрасль"};
  Object.values(groups).flat().forEach(f => { names[f.key] = f.text; });
  const fact = f => `<button class="fact" data-fact="${esc(f.key)}"><span>${esc(f.text)}</span><i></i><b></b></button>`;
  const bare = ![p.products, p.inputs, p.markets, p.customers, p.suppliers].some(list => list.length);
  $("profile").innerHTML = `<h1>${esc(p.name)}</h1><p class="note">${esc(p.industry)}</p><p>${esc(p.description)}</p>
    ${bare ? "<p>Пока известны только отрасль и темы, поэтому в ленте много общих новостей. Добавьте в профиль " +
      "продукцию, сырье и рынки.</p>" : ""}
    <p><a href="company.html?id=${esc(company)}">Изменить профиль</a>
    <span class="note">проверен ${new Date(p.checked).toLocaleDateString("ru")}</span></p>
    ${p.old ? `<p class="warn">Профиль не проверяли больше полугода. Откройте его, исправьте устаревшее и
      сохраните.</p>` : ""}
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
  items.filter(n => !n.unrelated && !n.market).forEach(n => new Set(n.why.map(w => w.fact)).forEach(fact => {
    counts[fact] = (counts[fact] || 0) + 1;
  }));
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
  if (!company) return $("progress").innerHTML = 'Такой компании в сервисе нет. <a href="/">Выберите другую</a>.';
  newSheet(null);
  const query = new URLSearchParams({method: state.method, hours: state.hours});
  searched = $("q").value.trim();
  if (moment()) query.set("at", moment());
  if (searched) query.set("q", searched);
  history.replaceState(null, "", `?company=${company}&${query}`);
  query.set("k", 200);
  if (deep === `${company}/${state.hours}/${moment()}`) query.set("deep", true);
  items = [];  // счетчики фактов в профиле не должны показывать прежнюю ленту
  [limit, unfolded, stale] = [PAGE, new Set(), false];
  $("overview").innerHTML = "";
  markProfile();
  about();
  $("method").classList.toggle("idle", Boolean(searched));  // поиск от режима не зависит
  $("panel").hidden = true;
  $("feed").innerHTML = "";
  $("summary").textContent = $("said").textContent = "";
  const say = html => { $("progress").innerHTML = html; };
  say("Загружаю новости…");
  if (state.method === "learned" && !searched) showMarks();
  const get = () => api(`/api/feed/${company}?${query}`);
  let answer = await get(), lost = 0, tried = false;
  // долгий расчет идет на сервере в фоне. Если сервер перезапускают, страница минуту ждет его и продолжает
  while ((answer.status === 202 || lost && !answer.status && lost < 30) && request === last) {
    lost = answer.status ? 1 : lost + 1;
    const {done, total, ahead, label} = answer.body;
    const until = items.length ? " Пока ниже лента «По профилю»." : "";
    if (!answer.status) say("Сервер не отвечает, жду его…");
    else if (ahead) say(`Расчет в очереди, перед ним: ${ahead}.` + until);
    else say((label || "Готовлю ленту") +
      (total ? `: ${done} из ${total} <progress max="${total}" value="${done}"></progress>` : "…") + until);
    if (answer.status && !fullPage()) {                // пока идет долгий расчет, можно читать готовую ленту
      const plain = new URLSearchParams({...Object.fromEntries(query), method: "profile"});
      const quick = await api(`/api/feed/${company}?${plain}`);
      if (request !== last) return;
      if (quick.ok) show(quick.body, company);
      tried ||= items.length > 0;
    }
    await pause(3000);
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
  // показы записываются только для текущей ленты: у прошлой и у поиска место новости ничего не говорит
  newSheet(searched || moment() ? null
    : {company_id: company, method: state.method, hours: Number(state.hours), at: answer.body.at});
  items = [];                                          // порядок новой ленты, а не той, что была на время расчета
  follow(answer.body, get, say, request, company);
  status();
}

const fullPage = () => items.filter(n => !n.unrelated && !n.market).length >= PAGE;

// что сделала модель: сколько новостей нашлось по словам профиля, сколько проверено и убрано
function outcome({checked, found, news}) {
  if (!checked) return "";
  const {done, total} = checked, extra = news.filter(n => n.unrelated && !n.market).length;
  const count = plural(found, "новость", "новости", "новостей"), one = count.endsWith("ь");
  const start = (state.method === "learned" ? `Алгоритм отобрал ${count}`
    : `По словам профиля ${one ? "нашлась" : "нашлось"} ${count}`) + ". Модель проверила ";
  return done < total ? start + `${done} из ${total} и не отвечает, среди остальных могут быть посторонние.`
    : start + (found > total ? plural(total, "новость", "новости", "новостей") : "все") +
      (extra ? ` и убрала ${plural(extra, "постороннюю", "посторонние", "посторонних")}.` : ", посторонних нет.");
}

// что модель делает сейчас: проверяет новости, разбирает первые из них или отвечает на вопрос
function progress({checked, studied, answer}, stuck, loading) {
  const bar = ({done, total}) => `${done} из ${total} <progress max="${total}" value="${done}"></progress>`;
  if (answer?.running) return "Модель читает найденные новости и отвечает, до минуты…";
  if (stuck) return (health.model === false ? "Модель недоступна" : "Модель долго не отвечает") +
    ", часть новостей стоит в ленте без ее проверки: " + bar(checked ?? studied);
  if (loading) return "Модель загружается в память, это занимает до минуты. " + (items.length
    ? "Первые новости готовы, остальные появятся ниже: " : "Новости появятся, когда она их проверит: ") + bar(checked ?? studied);
  if (studied?.running) return `Модель разбирает новости по порядку: ${bar(studied)} На одну уходит 20–40 секунд,
    готовые можно читать.${checked.running ? " Остальные новости она проверит следом." : ""}`;
  if (checked.earlier) return "Профиль изменился, модель проверяет новости заново. Пока лента стоит по прежним ответам: "
    + bar(checked);
  return (items.length ? "Первые новости готовы. Модель проверяет остальные, подходящие добавятся снизу: "
    : "Модель проверяет, какие новости относятся к компании: ") + bar(checked);
}

// модель работает в фоне, страница показывает готовое. Посторонних среди найденных новостей много, поэтому новость
// появляется, только когда модель ее прочитала и место новости уже не изменится. Дальше она остается на этом месте:
// первые можно читать, пока снизу добавляются следующие
async function follow(body, get, say, request, company) {
  const ready = ({checked, studied}) => `${checked?.done} ${studied?.done}`;
  const started = Date.now();
  for (let moved = started, lost = 0;;) {
    const running = [body.checked, body.studied, body.answer].some(part => part?.running);
    // до первого ответа модель может загружаться в память, непроверенные новости раньше времени не показываются
    const still = Date.now() - moved, first = moved === started;
    const stuck = running && (health.model === false || still > (body.studied?.running ? 9e4 : first ? 6e4 : 2e4));
    show(body, company, stuck || !body.checked?.running);
    say(running ? progress(body, stuck, first && still > 6e3) : outcome(body));
    if (!running) return;
    let answer;
    do {
      await pause(fullPage() ? 3000 : 1500);
      answer = await get();
      if (request !== last) return;
      if (!answer.status) say("Сервер не отвечает, жду его…");
    } while (!answer.status && ++lost < 30);
    if (answer.status !== 200) return say(esc(answer.body.detail));
    if (ready(answer.body) !== ready(body)) moved = Date.now();
    [body, lost] = [answer.body, 0];
  }
}

// показанные новости остаются на местах, новые добавляются снизу: пока идет проверка – те, чьи места уже не изменятся
// (`settled`), после нее – все, а если модель не отвечает (`all`), то и непроверенные
function show(body, company, all = !body.checked?.running) {
  ({at: feedAt, weights} = body);
  const now = new Map(body.news.map(n => [n.id, n])), old = new Set(items.map(n => n.id));
  const added = body.news.filter(n => !old.has(n.id) && (all || n.settled && !n.unrelated && !n.market));
  if (!all && !old.size && !added.length) return;      // «новостей нет» говорить рано
  // новость, похожая на показанную, убирается под нее, даже если пришла позже и по баллу выше
  const leads = {};
  for (const n of items) if (!n.under && now.get(n.id)?.under) leads[now.get(n.id).under] ??= n.id;
  const before = searched || moment() ? 0 : lastVisit(company, Date.parse(feedAt));
  items = [...items.map(n => ({...n, ...now.get(n.id), under: n.under, topic: n.topic})),
           ...added.map(n => ({...n, under: leads[n.id] ?? leads[n.under] ?? n.under}))]
    .map(n => ({...n, unread: Boolean(body.checked) && n.context === null && !n.market,
                fresh: before > 0 && Date.parse(n.saved_at) > before}));
  for (const n of body.news) if (n.impact) impacts[`${company}/${n.id}`] = n.impact;
  waiting = new Set(body.studied?.running ? body.studied.waiting : []);
  // для ленты с проверкой число найденных новостей пишет outcome
  Object.assign(items, {found: body.checked ? 0 : body.found, partial: !all, answer: body.answer, loose: body.loose,
                        left: body.checked?.running || body.studied?.running ? 0 : body.studied?.left ?? 0});
  steady(render);
}

// новость, которую читает пользователь, остается на том же месте экрана, даже если выше что-то добавилось или убрано.
// Если свернута она сама, на месте остается следующая
function steady(change) {
  const places = () => new Map([...document.querySelectorAll(".news")].map(row => [row, row.getBoundingClientRect()])
    .filter(([, box]) => box.bottom > 0).map(([row, box]) => [row.dataset.id, box.top]));
  const before = scrollY > 0 ? places() : new Map();
  change();
  if (!before.size) return;
  for (const row of document.querySelectorAll(".news")) {
    if (!before.has(row.dataset.id)) continue;
    return scrollBy(0, row.getBoundingClientRect().top - before.get(row.dataset.id));
  }
}

// новости, связанные с компанией только общей темой (`topic`), после двух первых сворачиваются. Новости, похожие на
// новость выше, убраны под нее, их число стоит на кнопке. Новости, в которых разбор не нашел влияния, новости без связи
// с компанией и биржевые сводки собраны в конце, в любом порядке ленты
const harmless = n => !n.market && !n.unrelated && !n.grade && !asked.has(key(n)) && impact(n)?.kind === "none";
const MARKET = "market", UNRELATED = "unrelated", HARMLESS = "harmless";
function fold(all, byTopic) {
  const similar = n => byTopic && all.some(lead => lead.id === n.under);
  const others = n => byTopic ? all.filter(other => other.under === n.id) : [];
  const group = n => {
    n.also = unfolded.has(n.id) ? 0 : others(n).length;
    n.unseen = others(n).some(other => other.fresh);
    return n.also ? [n] : [n, ...others(n)];
  };
  const main = all.filter(n => !n.market && !n.unrelated && !similar(n));
  const tail = (topic, found) => unfolded.has(topic) || !found.length ? found.flatMap(group)
    : {topic, hidden: found.length};
  const seen = {}, folded = {}, rows = [];
  for (const n of main) {                               // счет по теме такой же, как у сервера в feed.visible
    const topic = byTopic && n.topic;
    if (topic) seen[topic] = (seen[topic] || 0) + 1;
    if (harmless(n)) continue;
    if (!topic || seen[topic] <= 2 || unfolded.has(topic)) rows.push(...group(n));
    else {
      if (!folded[topic]) rows.push(folded[topic] = {topic, hidden: 0});
      folded[topic].hidden += 1 + others(n).length;
    }
  }
  return rows.concat(tail(HARMLESS, main.filter(harmless)), tail(UNRELATED, all.filter(n => n.unrelated && !n.market)),
                     tail(MARKET, all.filter(n => n.market)));
}

// номера идут подряд: свернутые и похожие новости места не занимают. В поиске ничего не свернуто, номер есть у всех
function number() {
  const ids = new Set(items.map(n => n.id));
  let place = 0;
  for (const n of items)
    n.rank = !searched && (n.market || n.unrelated || ids.has(n.under) || harmless(n)) ? "" : ++place;
}

function render() {
  number();
  // посторонние новости и биржевые сводки в счет и под фильтры не попадают, если пользователь их не искал и не отметил
  const main = items.filter(n => searched || n.grade || !n.unrelated && !n.market), count = test => main.filter(test).length;
  const filter = (group, value, title, number) => number || state[group] === value
    ? `<button class="filter ${state[group] === value ? "on" : ""}" data-group="${group}" data-value="${value}">
      ${title.toLowerCase()} ${number}</button>` : "";
  const filtered = state.level || state.mark || state.fact || state.type;
  const list = (filtered ? main : items).filter(n => (!state.level || n.level === state.level) &&
    (!state.mark || MARKS[state.mark][1](n)) && (!state.fact || n.why.some(w => w.fact === state.fact)) &&
    (!state.type || effect(n)?.type === state.type));
  items.forEach(n => { n.also = 0; });
  if (state.order === "time") list.sort((a, b) => b.published_at.localeCompare(a.published_at));
  const rows = filtered || searched ? list : fold(list, state.order !== "time");
  shown = rows.slice(0, limit).filter(row => row.id);
  $("summary").innerHTML = `<button class="filter ${filtered ? "" : "on"}" data-group="all">все
    ${main.length}${items.found > items.length ? " (найдено " + items.found + ")" : ""}</button>` +
    Object.entries(LEVELS).map(([v, title]) => filter("level", v, title, count(n => n.level === v))).join("") +
    // фильтр, под который подходит вся лента, ничего не меняет и не показывается
    Object.entries(MARKS).map(([v, [title, test]]) => filter("mark", v, title, count(test) % main.length)).join("") +
    [...new Set(main.map(n => effect(n)?.type).filter(Boolean))].sort((a, b) => a.localeCompare(b, "ru"))
      .map(type => filter("type", type, "событие: " + type, count(n => effect(n)?.type === type))).join("") +
    (state.fact ? `<button class="filter on" data-group="fact">${esc(names[state.fact])} – убрать</button>` : "") +
    (stale ? '<button class="link" data-group="reload">Пересчитать порядок с новыми отметками</button>' : "") +
    `<span class="right"><button class="link" data-group="watch">${watched($("company").value) ? "Не уведомлять"
      : "Уведомлять о новых"}</button> <button class="link" data-group="digest">Дайджест</button></span>`;
  markProfile();
  const empty = items.length ? "Под выбранный фильтр новостей нет."
    : searched ? "По этому запросу за выбранный период новостей нет." : "За выбранный период подходящих новостей нет.";
  // в спокойный день прямых новостей может не быть, и первые места занимают общие темы: об этом лучше сказать сразу
  const quiet = list.length && !filtered && !searched && !items.partial && !items.some(n =>
    !n.unrelated && (n.level === "company" || n.level === "business"));
  const longer = Object.keys(PERIODS).find(hours => Number(hours) > Number(state.hours));
  const more = longer ? `<button class="link" data-hours="${longer}">Показать за ${PERIODS[longer]}</button>` : "";
  const which = n => plural(n, "которой", "которых", "которых").split(" ")[1];
  const several = n => plural(n, "новость", "новости", "новостей");
  const hidden = {[MARKET]: n => plural(n, "биржевая сводка", "биржевые сводки", "биржевых сводок"),
    [UNRELATED]: n => several(n) + `, в ${which(n)} модель не нашла связи с компанией`,
    [HARMLESS]: n => several(n) + `, в ${which(n)} модель не нашла последствий для компании`};
  draw([quiet ? `<p class="more">Сервис не нашел за этот период новостей, в которых названы компания, ее
    продукция или рынки. Ниже новости ее отрасли и общих тем, важных среди них может не быть. ${more}</p>` : "",
    items.loose ? `<p class="more">Новостей, где есть все слова запроса, за этот период нет. Ниже те, где есть часть
    слов. ${more}</p>` : "",
    ...rows.slice(0, limit).map(row => row.id ? news(row) : `<div class="more">
      <button class="link" data-topic="${esc(row.topic)}">Еще ${hidden[row.topic]?.(row.hidden)
        ?? `${several(row.hidden)} по теме «${esc(names[row.topic])}»`}</button></div>`),
    rows.length > limit ? '<div class="more"><button data-topic="">Показать еще</button></div>' : "",
    rows.length ? "" : `<p class="more">${empty} ${more}</p>`].filter(Boolean));
  overview();
}

// заменяются только изменившиеся блоки: в остальных пользователь может читать и выделять текст
function draw(blocks) {
  const place = $("feed");
  if (place.children.length !== drawn.length) place.innerHTML = "";
  blocks.forEach((html, i) => {
    const old = place.children[i];
    if (old && html === drawn[i]) return;
    const box = document.createElement("template");
    box.innerHTML = html.trim();
    const block = box.content.firstElementChild;
    old ? old.replaceWith(block) : place.append(block);
    if (block.dataset.id) watchBlock(block, id => look(id, "seen"));
  });
  while (place.children.length > blocks.length) place.lastElementChild.remove();
  drawn = blocks;
}

// разбор, который показан и нашел влияние: по нему считаются виды событий
const effect = n => impact(n)?.kind !== "none" ? impact(n) : undefined;

// ответ на вопрос: утверждения со ссылками на новости ниже
function reply({running, error, points, missing}) {
  if (running && !points?.length) return "";
  if (error) return `<p class="warn">Ответ не получился: ${esc(error)}</p>`;
  const link = id => `<button class="link" data-go="${esc(id)}">новость ${items.find(n => n.id === id)?.rank}</button>`;
  return (points.length ? `<ol>${points.map(p => `<li>${esc(ended(p.text))} ${link(p.news)}
    <span class="note">«${esc(p.quote)}»</span></li>`).join("")}</ol>`
    : "<p>В новостях за этот период ответа нет.</p>") +
    (missing ? `<p class="note">Чего не хватило: ${esc(missing)}</p>` : "") +
    (running ? '<p class="note">Модель дописывает ответ…</p>' : "");
}

// итог режима «Разбор влияния»: сколько новостей что обещают и последствия главных новостей, по одному на факт профиля.
// События стоят раньше прогнозов и заявлений, дальше порядок по тому, насколько прямо новость касается компании
function overview() {
  if (items.answer) return $("overview").innerHTML = reply(items.answer);
  if (searched.endsWith("?") && health.model === false) return $("overview").innerHTML = `<p>Языковая модель недоступна,
    поэтому ответа нет. Ниже новости, самые близкие к вопросу.</p>`;
  if (state.method === "learned" && !searched) return;      // здесь разбор отметок, его рисует showMarks
  const read = state.method === "impact" && !searched ? items.filter(n => impact(n) && !n.market && !n.unrelated) : [];
  const kinds = Object.entries({opportunity: "возможность – в ", risk: "риск – в ", both: "и то и другое – в ",
    none: "без последствий – "}).map(([name, text]) => [text, read.filter(n => impact(n).kind === name).length])
    .filter(([, count]) => count).map(([text, count]) => text + count).join(", ");
  const list = (side, title) => {
    const fact = n => impact(n)[side].fact;
    const found = read.filter(n => impact(n)[side]).sort((a, b) => a.said - b.said || b.context - a.context)
      .filter((n, place, all) => all.findIndex(other => fact(other) === fact(n)) === place).slice(0, 4);
    return found.length ? `<div><h3>${title}</h3><ol>${found.map(n => `<li>${esc(ended(impact(n)[side].how))}
      <button class="link" data-go="${esc(n.id)}">новость ${n.rank}</button></li>`).join("")}</ol></div>` : "";
  };
  const more = state.method === "impact" && !searched && items.left ? `<p><button class="link" data-deep="1">Разобрать
    еще ${plural(items.left, "новость", "новости", "новостей")}</button> <span class="note">до ${
    plural(Math.ceil(items.left * 35 / 60), "минуты", "минут", "минут")}</span></p>` : "";
  $("overview").innerHTML = (read.length ? `<p>Разобрано новостей: ${read.length}. ${
    kinds.charAt(0).toUpperCase()}${kinds.slice(1)}.</p><div class="sides">${list("gain", "Возможности")}${
    list("loss", "Риски")}</div>` : "") + more;
}
const refresh = () => { if (items.length) render(); };  // пока лента загружается, рисовать нечего
const ALL = {level: "", mark: "", fact: "", type: ""};
$("overview").onclick = event => {
  if (event.target.dataset.deep) {                     // остальные новости разбираются только по просьбе
    deep = `${$("company").value}/${state.hours}/${moment()}`;
    return load();
  }
  const {go} = event.target.dataset, find = () => document.querySelector(`.news[data-id="${CSS.escape(go)}"]`);
  if (!go) return;
  if (!find()) {                                       // новость скрыта фильтром или стоит ниже показанных
    Object.assign(state, ALL);
    limit = items.length;
    refresh();
  }
  find()?.scrollIntoView({block: "center", behavior: "smooth"});
};

$("summary").onclick = event => {
  const {group, value} = event.target.closest("button")?.dataset ?? {};
  if (group === "watch") return watch($("company").value).then(said => {
    refresh();
    $("said").textContent = said;
  });
  if (group === "digest") $("panel").hidden = !$("panel").hidden;
  else if (group === "reload") load();
  else if (group === "all") Object.assign(state, ALL);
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
  const quote = w => w.place ? `в статье «${underline(w.place, [w])}»` : w.quote ? `«${esc(w.quote)}»`
    : "близко по смыслу, самих слов в новости нет";
  const reason = w => `<li>${w.fact === "name" ? "" : esc(short(w.reason)) + ": "}${quote(w)}</li>`;
  const found = impact(n);
  // отмеченная новость остается в ленте при любом ответе модели, поэтому ступень у нее не показывается
  const step = n.context === null || n.unrelated || n.grade ? "" : STEPS[Math.round(n.context)];
  return `<div class="news ${n.grade === "useless" ? "off" : ""}" data-id="${esc(n.id)}">
    <div class="place">${n.rank}</div>
    <div><h3>${link(n.url, underline(n.title, n.why))}</h3>
      <p class="meta">${n.fresh ? "<b>Новая.</b> " : ""}${esc(n.source)}, ${time(n.published_at)}${
        outlets ? ". Также: " + outlets : ""}${n.original ? `. Перевод с английского: «${esc(n.original)}»` : ""}${n.unrelated ? ". Модель не нашла связи с компанией"
        : n.unread ? ". Модель ее еще не проверила" : ""}${n.also ? `. <button class="link"
        data-topic="${esc(n.id)}">Еще ${plural(n.also, "похожая новость", "похожие новости", "похожих новостей")}
        </button>${n.unseen ? ", есть новые" : ""}` : ""}</p>
      ${n.summary && !(found && state.method === "impact") ? `<p class="lead">${underline(n.summary, n.why)}</p>` : ""}
      ${impactHtml(n)}
      <div class="actions">${found || notes[key(n)] || waiting.has(n.id) ? ""
        : '<button class="link ask">Разобрать влияние</button>'}
        <span class="grade">Отметить: ${Object.entries(GRADES).map(([grade, title]) => `<button
          class="${n.grade === grade ? "on" : ""}" data-grade="${grade}">${title}</button>`).join("")}</span>${n.grade !== "useless" ? "" : `<span class="grade">Почему:
        ${Object.entries(REASONS).map(([reason, title]) => `<button class="${n.reason === reason ? "on" : ""}"
          data-reason="${reason}">${title}</button>`).join("")}</span>`}</div>
    </div>
    <div class="why">${found ? verdict(found) : ""}<b>${LEVELS[n.level]}</b><ul>${n.why.map(reason).join("")}</ul>
      ${step ? `<p class="note">Ответ модели: ${step}.</p>` : ""}${n.doubts.map(doubt =>
      `<p class="note">Балл вдвое меньше: ${esc(doubt)}.</p>`).join("")}${
      n.where ? `<p class="note">${esc(n.where)}.</p>` : ""}</div></div>`;
}

// последствия новости: в каком смысле она о компании, какие в ней возможность и риск
function impactHtml(n) {
  const r = impact(n), note = notes[key(n)] || (waiting.has(n.id) ? "Модель продумает последствия этой новости…" : "");
  if (!r) return note ? `<p class="impact note">${esc(note)}</p>` : "";
  const side = (name, title, s) => s ? `<p><b class="${name}">${title}.</b> ${esc(ended(s.how, s.if))}
    <span class="note">Основание: ${esc(short(s.fact))}, «${esc(short(s.quote, 110))}».</span></p>` : "";
  return `<div class="impact"><p>${esc(ended(r.sense))}</p>${side("opportunity", "Возможность", r.gain)}${
    side("risk", "Риск", r.loss)}</div>`;
}
const verdict = r => `<b class="${r.kind}">${KINDS[r.kind]}</b><p>${r.kind === "none" ? "" :
  `${r.term ? TERMS[r.term] + ".<br>" : ""}Вид события: ${esc(r.type)}.${
    r.check ? `<br>Проверить: ${esc(r.check)}` : ""}`}</p>`;

// под фильтром и по времени место новости говорит не о ее балле
const look = (id, action) => state.level || state.mark || state.fact || state.type || state.order === "time"
  || record(items.find(n => n.id === id), action);
$("feed").onauxclick = event => {
  if (event.button < 2 && event.target.closest("a")) look(event.target.closest(".news").dataset.id, "opened");
};

$("feed").onclick = event => {
  $("feed").onauxclick(event);
  const button = event.target.closest("button"), {topic, grade, reason, hours} = button?.dataset ?? {};
  if (hours) return press("hours", hours), load();
  if (topic) unfolded.add(topic);
  else if (topic === "") limit += PAGE;
  if (topic !== undefined) return refresh();
  const n = items.find(item => item.id === button?.closest(".news").dataset.id);
  if (n) grade ? mark(n, n.grade === grade ? "" : grade)      // повторное нажатие снимает отметку и причину
    : reason ? mark(n, n.grade, n.reason === reason ? "" : reason) : ask(n);
};

// ответ сохраняется под той компанией, для которой его просили: пока модель читает, компанию могут сменить
async function ask(n) {
  const slot = key(n);
  asked.add(slot);
  notes[slot] = impacts[slot] ? "" : "Модель разбирает новость, это 20–40 секунд…";
  refresh();
  if (impacts[slot]) return true;
  const {ok, body} = await api(`/api/impact/${slot}`);
  if (ok) impacts[slot] = body;
  notes[slot] = body.detail;
  steady(refresh);
  return ok;
}

async function mark(n, grade, reason = "") {
  const {ok, body} = await api("/api/feedback", send({company_id: $("company").value, news_id: n.id, grade, reason,
    facts: n.why.map(w => w.fact).filter(fact => fact !== "query"), hours: Number(state.hours), at: feedAt}));
  if (!ok) { alert("Отметка не сохранилась. " + body.detail); return; }
  [n.grade, n.reason, weights, stale] = [grade, reason, body.weights, !searched && state.method !== "learned"];
  refresh();
  if (state.method === "learned") { await status(); about(); showMarks(); }
}

// разбор отметок компании в режиме «По отметкам»: что привел каждый факт и почему новость получила оценку
async function showMarks() {
  const company = $("company").value, {ok, body} = await api(`/api/feedback/${company}`);
  if (company !== $("company").value || state.method !== "learned" || searched) return;
  if (!ok || !body.marks.length) return $("overview").innerHTML = "";
  const told = ({useful, medium, useless}) => [[useful, "полезно"], [medium, "средне"], [useless, "неважно"]]
    .filter(([count]) => count).map(([count, title]) => `${title} ${count}`).join(", ");
  const facts = body.facts.filter(f => f.advice || f.grades.useless);
  $("overview").innerHTML = `<details class="marks" open><summary>Разбор отметок: ${body.marks.length}</summary>
    ${facts.length ? `<h3>Какие новости приводят факты профиля</h3><ul>${facts.map(f => `<li>${esc(short(f.name))}: ${
      told(f.grades)}${f.advice ? `. <b>Факт ${esc(f.advice)}.</b>` : ""}</li>`).join("")}</ul>
      <p><a href="company.html?id=${esc(company)}">Изменить профиль</a></p>` : ""}
    <h3>Почему новость получила оценку</h3><p class="note">Там, где причина не указана, это предположение
      сервиса. Назвать ее можно под новостью, отмеченной «неважно».</p><ul>${body.marks.map(m => `<li>${esc(m.title)} – <b>${GRADES[m.grade]}</b>.
      ${m.reason ? `Вы указали причину: ${esc(body.reasons[m.reason])}. ` : ""}<span class="note">${esc(m.why)}</span></li>`).join("")}</ul></details>`;
}

async function clearMarks() {
  if (!confirm("Снять все отметки этой компании? Веса фактов станут исходными, журнал показов удалится.")) return;
  await api(`/api/feedback/${$("company").value}`, {method: "DELETE"});
  load();
}

digestActions({
  news: () => shown.filter(n => n.grade !== "useless"), impact, ask, request: () => last,
  title: () => ({company: $("company").selectedOptions[0].text, period: (searched ? `Поиск «${searched}»` : "Лента") +
    ` за ${PERIODS[state.hours]} на ${time(feedAt)}`}),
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
    + (body.dense_from && Date.parse(body.dense_from) > (moment() ? new Date($("at").value) : Date.now())
      - state.hours * 3.6e6 + 864e5 ? `Новости собираются подряд с ${new Date(body.dense_from).toLocaleDateString("ru",
        {day: "numeric", month: "long"})}, за более ранние дни в базе есть только отдельные записи. ` : "")
    + (moment() && new Date($("at").value) > Date.now() ? "Выбранный момент еще не наступил. " : "")
    + (!moment() && body.silent?.length ? `Молчат дольше обычного: ${esc(body.silent.join(", "))}.
      <a href="help.html#sources">Источники</a> ` : "")
    + (body.model ? "" : "Языковая модель недоступна: проверка новостей и разбор влияния не работают.");
}
$("status").onclick = event => {
  if (!event.target.matches("button")) return;
  if (event.target.id === "then") setMoment(new Date(health.last_collected));
  load();
};

const {ok, body: companies} = await api("/api/companies");
if (ok) {
  $("company").innerHTML = companies.map(c => `<option value="${esc(c.id)}">${esc(c.name)}</option>`).join("");
  if (params.has("company")) $("company").value = params.get("company");   // компании из ссылки может уже не быть
  if ($("company").value) showProfile();
  await status();
  setInterval(status, 60000);
  load();
} else $("summary").textContent = companies.detail;
