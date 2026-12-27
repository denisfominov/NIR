// Общее для страниц: запросы к серверу и вывод текста.

export const $ = id => document.getElementById(id);
const ESCAPE = {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"};
export const esc = text => String(text ?? "").replace(/[&<>"]/g, sign => ESCAPE[sign]);
export const short = (text, size = 70) =>
  text.length > size ? text.slice(0, size - 4).replace(/[\s,]+\S*$/, "") + "…" : text;
export const pause = ms => new Promise(done => setTimeout(done, ms));
export const send = (body, method = "POST") =>
  ({method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});

// ответ сервера с JSON. Если сервер не отвечает или вернул ошибку, ее текст – в body.detail
export async function api(url, options) {
  const response = await fetch(url, options).catch(() => null);
  const body = await response?.json().catch(() => null) ?? {};
  if (!response) body.detail = "Сервер не отвечает. Проверьте, что он запущен.";
  else if (!response.ok && typeof body.detail !== "string") body.detail = `Ошибка сервера ${response.status}.`;
  return {ok: response?.ok ?? false, status: response?.status, body};
}

export function plural(n, one, few, many) {  // 1 новость, 2 новости, 5 новостей
  const tens = n % 100, ones = n % 10;
  return `${n} ${tens > 10 && tens < 20 ? many : ones === 1 ? one : ones >= 2 && ones <= 4 ? few : many}`;
}

export const time = iso =>
  new Date(iso).toLocaleString("ru", {day: "numeric", month: "long", hour: "2-digit", minute: "2-digit"});
