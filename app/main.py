
from fastapi import FastAPI

app = FastAPI(
    title="SupportIQ API",
    description="AI Customer Support Copilot with claim-level verification",
    version="0.1.0",
)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "SupportIQ API",
        "version": "0.1.0",
    }


@app.get("/")
def root():
    return {
        "message": "Welcome to SupportIQ",
        "docs": "/docs",
    }
