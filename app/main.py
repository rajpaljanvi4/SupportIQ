from app.api.tickets import router as tickets_router
from app.api.knowledge import router as knowledge_router
from fastapi import FastAPI

app = FastAPI(
    title="SupportIQ API",
    description="AI Customer Support Copilot with claim-level verification",
    version="0.1.0",
)
app.include_router(tickets_router)
app.include_router(knowledge_router)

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
