
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_router
from app.core.config import settings

app = FastAPI(
    title="GradeX API",
    description="AI-Assisted Grading You Can Trust",
    version="1.0.0"
)

# Browser authentication uses Bearer tokens in the Authorization header (not cookies),
# so credentials=False avoids exposing cookies across origins while supporting preflight requests.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Accept"],
)

app.include_router(api_router, prefix="/api/v1")


@app.get("/")
def root():
    return {
        "message": "Welcome to GradeX API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}
