from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from auth import allowed_origins, init_auth_db
from config import OLLAMA_MODEL, GRAPHDB_REPOSITORY
from routers.auth_router import router as auth_router
from routers.chat_router import router as chat_router
from routers.admin_router import router as admin_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_auth_db()
    yield


app = FastAPI(
    title="Santé Info Sénégal API",
    description="Assistant intelligent d'orientation vers les structures et services de santé publique au Sénégal (Français / Wolof).",
    version="3.8.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(allowed_origins()),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-CSRF-Token"],
)

app.include_router(chat_router)
app.include_router(auth_router)
app.include_router(admin_router)


@app.get("/")
def accueil():
    return {
        "success": True,
        "message": "Santé Info Sénégal API (Graph-RAG Bilingue)",
        "version": "3.8.0",
        "llm": OLLAMA_MODEL,
        "graphdb_repository": GRAPHDB_REPOSITORY,
    }