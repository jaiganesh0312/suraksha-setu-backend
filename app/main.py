from pathlib import Path

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from app.api.checkout import router as checkout_router
from app.api.email_auth import router as email_router
from app.api.auth import router as customer_router
from app.api.chat import router
from app.mcp_server.server import lifespan, mcp_router

app = FastAPI(
    lifespan=lifespan,
    title="SurakshaSetu API",
    description="Health Insurance AI Copilot",
    version="0.1.0",
)


@app.get("/assets/suraksha-setu.png", include_in_schema=False)
def checkout_logo():
    return FileResponse(
        Path(__file__).with_name("assets") / "suraksha-setu.png",
        media_type="image/png",
        headers={
            "Cache-Control": "public, max-age=3600",
            "Access-Control-Allow-Origin": "*",
        },
    )


@app.get("/health")
def health_check():
    return {"status": "ok"}


app.include_router(router)


@app.exception_handler(RequestValidationError)
async def invalid_input(request, exc):
    # FastAPI's default validation body can echo personal input.
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request. Check the required fields and length."},
        headers={"Cache-Control": "no-store"},
    )


@app.middleware("http")
async def private_responses(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith(("/auth/", "/me/", "/mcp", "/chat")):
        response.headers["Cache-Control"] = "no-store"
    return response


app.include_router(customer_router)
app.include_router(email_router)
app.include_router(checkout_router)

app.include_router(mcp_router)
