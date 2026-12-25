from fastapi import FastAPI

app = FastAPI(
    title="SurakshaSetu API",
    description="Health Insurance AI Copilot",
    version="0.1.0",
)


@app.get("/health")
def health_check():
    return {"status": "ok"}