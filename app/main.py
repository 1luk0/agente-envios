"""API del agente de soporte de Trocha.

Arranca en modo MOCK sin credenciales. Para usar un proveedor real, implementa
`RealLLM` (ver README) y devuélvelo desde `get_llm()`.
"""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .agent import AgentResult, run_agent
from .extractor import (
    MensajeInvalido,
    ModeloNoDisponible,
    RespuestaInvalida,
    Triage,
    extract,
)
from .llm import LLMClient, MockLLM
from .rag import Answer, answer, load_default_chunks

app = FastAPI(title="Agente de soporte Trocha")


@app.exception_handler(RequestValidationError)
def peticion_invalida(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Traduce al español los errores de formato de la petición (422)."""
    mensajes = []
    for error in exc.errors():
        campo = ".".join(str(parte) for parte in error["loc"][1:])
        if error["type"] == "json_invalid":
            mensajes.append("El cuerpo de la petición no es un JSON válido.")
        elif error["type"] == "missing":
            mensajes.append(
                f"Falta el campo obligatorio '{campo}'." if campo else "Falta el cuerpo de la petición."
            )
        elif error["type"] == "string_type":
            mensajes.append(f"El campo '{campo}' debe ser un texto.")
        elif campo:
            mensajes.append(f"El campo '{campo}' no es válido.")
        else:
            mensajes.append("El cuerpo de la petición no es válido.")
    return JSONResponse(status_code=422, content={"detail": " ".join(mensajes)})


def get_llm() -> LLMClient:
    """Devuelve el cliente LLM. Mock por defecto; conecta aquí tu proveedor real."""
    if os.environ.get("LLM_PROVIDER"):
        # TODO (candidato): from .real_llm import RealLLM; return RealLLM(...)
        ...
    return MockLLM()


class TextIn(BaseModel):
    text: str


class QuestionIn(BaseModel):
    question: str


class MessageIn(BaseModel):
    message: str
    confirmar: bool = False


@app.post("/triage", response_model=Triage)
def triage_endpoint(payload: TextIn) -> Triage:
    try:
        return extract(payload.text, get_llm())
    except MensajeInvalido as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RespuestaInvalida as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ModeloNoDisponible as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/ask", response_model=Answer)
def ask_endpoint(payload: QuestionIn) -> Answer:
    try:
        return answer(payload.question, get_llm(), load_default_chunks())
    except MensajeInvalido as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ModeloNoDisponible as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/agent", response_model=AgentResult)
def agent_endpoint(payload: MessageIn) -> AgentResult:
    try:
        return run_agent(payload.message, get_llm(), confirmar=payload.confirmar)
    except MensajeInvalido as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ModeloNoDisponible as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
