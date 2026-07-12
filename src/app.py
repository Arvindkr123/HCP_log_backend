from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.controllers.interaction_controller import router as interaction_router

app = FastAPI(title="HCP Interactions Logger")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(interaction_router)


