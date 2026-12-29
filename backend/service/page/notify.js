// Уведомления браузера о новых событиях, которые касаются компании. Работают, пока открыта любая страница сервиса.
import {api} from "./common.js";

const EVERY = 5 * 60000;                            // новости собираются раз в десять минут
const MOST = 3;                                     // уведомлений о компании за раз, об остальных скажет лента
const slot = company => "notify:" + company;        // до какого времени о новостях компании уже сообщено

export const watched = company => localStorage.getItem(slot(company)) !== null;

// включает или выключает уведомления о компании, возвращает сообщение для пользователя
export async function watch(company) {
  if (watched(company)) {
    localStorage.removeItem(slot(company));
    return "Уведомления выключены.";
  }
  if (!("Notification" in window)) return "Этот браузер не показывает уведомления.";
  if (await Notification.requestPermission() !== "granted")
    return "Браузер запретил уведомления. Разрешите их для этого адреса в настройках сайта.";
  localStorage.setItem(slot(company), new Date().toISOString());
  return "О новых событиях, которые касаются компании, браузер сообщит, пока открыта хотя бы одна страница сервиса.";
}

async function tell() {
  for (const company of Object.keys(localStorage).filter(key => key.startsWith(slot(""))).map(key => key.slice(7))) {
    const since = new URLSearchParams({since: localStorage.getItem(slot(company))});
    const {ok, status, body} = await api(`/api/feed/${company}/new?${since}`);
    if (status === 404) localStorage.removeItem(slot(company));   // компанию удалили
    if (!ok || !body.events.length || !watched(company)) continue;
    localStorage.setItem(slot(company), body.last);  // вторая открытая вкладка об этих новостях не повторит
    for (const n of body.events.slice(0, MOST)) {
      const note = new Notification(body.name, {body: `${n.title} (${n.reason})`, tag: n.id});
      note.onclick = () => { window.open(`feed.html?company=${company}`); note.close(); };
    }
  }
}
if ("Notification" in window) setInterval(() => { if (Notification.permission === "granted") tell(); }, EVERY);
