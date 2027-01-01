// Таблица источников в справке: что собрано за сутки и ответила ли лента при последнем сборе.
import {$, api, esc, plural, time} from "./common.js";

// Причины из журнала сбора. Пустая лента бывает и без сбоя: ComNews очищает ее после полуночи. Если источник молчит
// дольше своего обычного перерыва, сервер сообщает об этом отдельно (`silent`).
const REASONS = [["пропуск", "пропущена после отказа"], ["empty feed", "ответила, лента пустая"],
  ["network", "не ответила: нет связи с сайтом"], ["not a valid", "вместо новостей пришла другая страница"],
  ["HTTP", "отказала"]];
const state = ({error, day}) => !error ? (day ? "ответила" : "ответила, за сутки нового нет")
  : (REASONS.find(([start]) => error.startsWith(start)) || ["", `не ответила (${esc(error)})`])[1];
const failed = ({error, gaps, silent, strange}) => silent || strange.length || gaps.length || error && error !== "empty feed";
const quiet = silent => silent ? `<br>молчит дольше обычного: ${plural(Math.max(1, Math.round(silent.hours / 24)),
  "рабочий день", "рабочих дня", "рабочих дней")}` : "";
const missed = gaps => gaps.length ? "<br>могли пропасть новости: " + gaps.map(([from, to]) =>
  `${time(from)} – ${time(to)}`).join("; ") : "";
const {ok, body: sources} = await api("/api/sources");
$("sources").innerHTML = !ok ? `<tr><td>${esc(sources.detail)}</td></tr>`
  : "<tr><th>Издание</th><th>Записей за сутки</th><th>Последняя</th><th>Последний сбор</th></tr>" +
    sources.map(source => `<tr><td>${esc(source.name)}</td><td>${source.day}</td>
      <td>${source.last ? time(source.last) : "нет"}</td>
      <td class="${failed(source) ? "warn" : ""}">${state(source)}${quiet(source.silent)}${missed(source.gaps)}${
        source.strange.map(note => "<br>" + esc(note)).join("")}</td>
      </tr>`).join("");
