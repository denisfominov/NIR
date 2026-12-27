// Таблица источников в справке: что собрано за сутки и ответила ли лента при последнем сборе.
import {$, api, esc, time} from "./common.js";

// Причины из журнала сбора. ComNews после полуночи отдает пустую ленту до выхода нового номера, это не сбой.
const REASONS = [["пропуск", "пропущена после отказа"], ["empty feed", "ответила, новостей в ленте пока нет"],
  ["network", "не ответила: нет связи с сайтом"], ["not a valid", "вместо новостей пришла другая страница"],
  ["HTTP", "отказала"]];
const state = ({error, day}) => !error ? (day ? "ответила" : "ответила, за сутки нового нет")
  : (REASONS.find(([start]) => error.startsWith(start)) || ["", `не ответила (${esc(error)})`])[1];
const failed = ({error, gaps}) => gaps.length || error && error !== "empty feed";
const missed = gaps => gaps.length ? "<br>могли пропасть новости: " + gaps.map(([from, to]) =>
  `${time(from)} – ${time(to)}`).join("; ") : "";
const {ok, body: sources} = await api("/api/sources");
$("sources").innerHTML = !ok ? `<tr><td>${esc(sources.detail)}</td></tr>`
  : "<tr><th>Издание</th><th>Записей за сутки</th><th>Последняя</th><th>Последний сбор</th></tr>" +
    sources.map(source => `<tr><td>${esc(source.name)}</td><td>${source.day}</td>
      <td>${source.last ? time(source.last) : "нет"}</td>
      <td class="${failed(source) ? "warn" : ""}">${state(source)}${missed(source.gaps)}</td>
      </tr>`).join("");
