"""Иконка страниц ленты и разметки. Без своей иконки браузер показывает закэшированную иконку другого сервиса,
который раньше работал на том же порту. Safari не понимает SVG, ему нужен PNG, поэтому иконка есть в обоих форматах.
"""
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import Response

HERE = Path(__file__).parent
FILES = {"/favicon.svg": "favicon.svg", "/favicon.ico": "favicon.png", "/favicon.png": "favicon.png",
         "/apple-touch-icon.png": "apple-touch-icon.png"}


def icon(request: Request) -> Response:
    name = FILES[request.url.path]
    media = "image/svg+xml" if name.endswith(".svg") else "image/png"
    return Response((HERE / name).read_bytes(), media_type=media, headers={"Cache-Control": "no-cache"})


def add_routes(app: FastAPI) -> None:
    for path in FILES:
        app.add_api_route(path, icon, include_in_schema=False)
