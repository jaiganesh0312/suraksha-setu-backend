"""Bound bytes from the transport even when a sender omits or understates length."""

from fastapi import HTTPException, Request
from starlette.requests import ClientDisconnect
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
    try:
        async for chunk in request.stream():
            if len(data) + len(chunk) > limit:
                raise HTTPException(413, "Request too large.")
            data.extend(chunk)
    except ClientDisconnect as exc:
        raise HTTPException(400, "Incomplete request body.") from exc
    return bytes(data)


class BodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        path = scope["path"].rstrip("/")
        if path == "/webhooks/razorpay":
            # The receiver bounds the original signed bytes itself.
            return await self.app(scope, receive, send)
        upload = path == "/me/cases" or (
            path.startswith("/me/cases/") and path.endswith("/action")
        )
        try:
            body = await bounded(
                Request(scope, receive), 13_000_000 if upload else 1_048_576
            )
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
