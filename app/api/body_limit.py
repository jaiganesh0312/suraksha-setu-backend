"""Bound bytes from the transport even when a sender omits or understates length."""

from fastapi import HTTPException, Request
from starlette.responses import JSONResponse


async def bounded(request: Request, limit: int):
    lengths = request.headers.getlist("content-length")
    if lengths:
        value = lengths[0]
        if len(lengths) != 1 or not value.isascii() or not value.isdecimal():
            raise HTTPException(400, "Invalid Content-Length.")
        if len(value) > 16 or int(value) > limit:
            raise HTTPException(413, "Request too large.")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise HTTPException(413, "Request too large.")
        data.extend(chunk)
    return bytes(data)


class ClaimBodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or not scope["path"].startswith("/me/cases")
        ):
            return await self.app(scope, receive, send)
        try:
            body = await bounded(Request(scope, receive), 13_000_000)
        except HTTPException as exc:
            return await JSONResponse(
                {"detail": exc.detail},
                status_code=exc.status_code,
                headers={"Cache-Control": "no-store"},
            )(scope, receive, send)
        consumed = False

        async def replay():
            nonlocal consumed
            if consumed:
                return await receive()
            consumed = True
            return {"type": "http.request", "body": body, "more_body": False}

        return await self.app(scope, replay, send)
