"""Pruebas del Punto 1: validaciones, casos borde y errores de `/triage`."""

import json

import pytest
from fastapi.testclient import TestClient

from app import main
from app.extractor import MAX_CARACTERES, MAX_INTENTOS
from app.llm import LLMResult

client = TestClient(main.app)


class FakeLLM:
    """Devuelve las respuestas dadas, en orden, y repite la última. Cuenta las llamadas."""

    def __init__(self, *respuestas):
        self.respuestas = respuestas
        self.llamadas = 0

    def generate(self, **kwargs) -> LLMResult:
        respuesta = self.respuestas[min(self.llamadas, len(self.respuestas) - 1)]
        self.llamadas += 1
        if isinstance(respuesta, Exception):
            raise respuesta
        return LLMResult(text=respuesta)


@pytest.fixture
def usar_llm(monkeypatch):
    def _usar(*respuestas) -> FakeLLM:
        llm = FakeLLM(*respuestas)
        monkeypatch.setattr(main, "get_llm", lambda: llm)
        return llm

    return _usar


def respuesta_modelo(**cambios) -> str:
    datos = {"tipo": "otro", "prioridad": "baja", "guia": None, "requiere_humano": False}
    return json.dumps({**datos, **cambios})


def triage(texto: str):
    return client.post("/triage", json={"text": texto})


# --- Con el mock del repo --------------------------------------------------- #


@pytest.mark.parametrize(
    ("texto", "tipo", "guia"),
    [
        pytest.param("El paquete TR-100200 llegó roto", "dano", "TR-100200", id="tipo-corregido"),
        pytest.param("Es urgente, TR-100200 no ha llegado", "retraso", "TR-100200", id="markdown"),
        pytest.param("Mi paquete no ha llegado", "retraso", None, id="guia-inventada"),
        pytest.param("tr 100200 no ha llegado", "retraso", "TR-100200", id="guia-con-espacio"),
        pytest.param("TR100200 no ha llegado", "retraso", "TR-100200", id="guia-sin-guion"),
        pytest.param("TR-1002003 no ha llegado", "retraso", None, id="guia-con-digitos-de-mas"),
        pytest.param("TR-10020 no ha llegado", "retraso", None, id="guia-con-digitos-de-menos"),
    ],
)
def test_extrae_tipo_y_guia(texto, tipo, guia):
    r = triage(texto)
    assert r.status_code == 200
    assert r.json()["tipo"] == tipo
    assert r.json()["guia"] == guia


# --- Mensaje del usuario ---------------------------------------------------- #


@pytest.mark.parametrize(
    ("body", "detalle"),
    [
        pytest.param({}, "Falta el campo obligatorio 'text'.", id="sin-text"),
        pytest.param({"text": None}, "El campo 'text' debe ser un texto.", id="null"),
        pytest.param({"text": 5}, "El campo 'text' debe ser un texto.", id="numero"),
        pytest.param({"text": ""}, "El mensaje no puede estar vacío.", id="vacio"),
        pytest.param({"text": "  \n"}, "El mensaje no puede estar vacío.", id="espacios"),
        pytest.param(
            {"text": "???"}, "El mensaje debe contener texto, no solo símbolos.", id="simbolos"
        ),
        pytest.param(
            {"text": "a" * (MAX_CARACTERES + 1)},
            f"El mensaje no puede superar los {MAX_CARACTERES} caracteres.",
            id="muy-largo",
        ),
        pytest.param([], "El cuerpo de la petición no es válido.", id="no-es-objeto"),
    ],
)
def test_mensaje_invalido_devuelve_422(usar_llm, body, detalle):
    llm = usar_llm(respuesta_modelo())
    r = client.post("/triage", json=body)
    assert r.status_code == 422
    assert r.json() == {"detail": detalle}
    assert llm.llamadas == 0  # no se gasta una llamada al modelo


def test_acepta_el_largo_maximo(usar_llm):
    usar_llm(respuesta_modelo())
    assert triage("a" * MAX_CARACTERES).status_code == 200


def test_json_mal_formado_devuelve_422():
    r = client.post("/triage", content="{x", headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert r.json() == {"detail": "El cuerpo de la petición no es un JSON válido."}


# --- Guía opcional ---------------------------------------------------------- #


@pytest.mark.parametrize("guia", [None, "TR-999999", "basura", 100200])
def test_guia_no_fiable_queda_en_null_sin_reintentar(usar_llm, guia):
    llm = usar_llm(respuesta_modelo(guia=guia))
    r = triage("Mi paquete no aparece")
    assert r.status_code == 200
    assert r.json()["guia"] is None
    assert llm.llamadas == 1


def test_el_modelo_puede_omitir_la_guia(usar_llm):
    datos = json.loads(respuesta_modelo())
    del datos["guia"]
    usar_llm(json.dumps(datos))
    r = triage("Mi paquete no aparece")
    assert r.status_code == 200
    assert r.json()["guia"] is None


@pytest.mark.parametrize(
    ("propuesta", "esperada"), [("TR-100300", "TR-100300"), ("TR-999999", None)]
)
def test_con_varias_guias_solo_vale_una_escrita(usar_llm, propuesta, esperada):
    usar_llm(respuesta_modelo(guia=propuesta))
    assert triage("Tengo TR-100200 y TR-100300").json()["guia"] == esperada


# --- Respuesta del modelo --------------------------------------------------- #


@pytest.mark.parametrize(
    "respuesta",
    [
        pytest.param(None, id="sin-texto"),
        pytest.param("no es json", id="sin-json"),
        pytest.param('{"tipo":', id="json-cortado"),
        pytest.param("{}", id="sin-campos"),
        pytest.param(respuesta_modelo(tipo="averia"), id="tipo-fuera-de-catalogo"),
        pytest.param(respuesta_modelo(prioridad="critica"), id="prioridad-fuera-de-catalogo"),
        pytest.param(respuesta_modelo(requiere_humano="si"), id="booleano-como-texto"),
    ],
)
def test_agota_los_intentos_y_devuelve_502(usar_llm, respuesta):
    llm = usar_llm(respuesta)
    r = triage("hola")
    assert r.status_code == 502
    assert "No pudimos interpretar tu mensaje" in r.json()["detail"]
    assert llm.llamadas == MAX_INTENTOS


def test_se_recupera_en_el_ultimo_intento(usar_llm):
    llm = usar_llm(*["no es json"] * (MAX_INTENTOS - 1), respuesta_modelo())
    assert triage("hola").status_code == 200
    assert llm.llamadas == MAX_INTENTOS


def test_modelo_caido_devuelve_503_sin_detalles_tecnicos(usar_llm):
    usar_llm(TimeoutError("upstream timeout"))
    r = triage("hola")
    assert r.status_code == 503
    assert "no está disponible" in r.json()["detail"]
    assert "timeout" not in r.text
