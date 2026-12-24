// Таблица источников в справке: что собрано за сутки и ответила ли лента при последнем сборе.
import {$, api, esc, time} from "./common.js";

const state = ({error, day}) => !error ? (day ? "ответила" : "ответила, за сутки нового нет")
  : error.startsWith("пропуск") ? "пропущена на полчаса после отказа" : `не ответила (${esc(error)})`;
const {ok, body: sources} = await api("/api/sources");
$("sources").innerHTML = !ok ? `<tr><td>${esc(sources.detail)}</td></tr>`
  : "<tr><th>Издание</th><th>Записей за сутки</th><th>Последняя</th><th>Последний сбор</th></tr>" +
    sources.map(source => `<tr><td>${esc(source.name)}</td><td>${source.day}</td>
      <td>${source.last ? time(source.last) : "нет"}</td>
      <td class="${source.error ? "warn" : ""}">${state(source)}</td>
      </tr>`).join("");
