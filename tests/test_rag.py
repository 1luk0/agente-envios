"""Pruebas del Punto 2: búsqueda, citas y "no lo sé" de `/ask`.

Usan vectores simulados para no descargar el modelo de embeddings. Comprueban la lógica,
no la calidad de la búsqueda real ni si `PUNTAJE_MINIMO` está bien calibrado.
"""

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main, rag
from app.guardrails import NO_PEDIMOS_CODIGO
from app.kb import Chunk, load_chunks
from app.llm import LLMResult, MockLLM

client = TestClient(main.app)

# Similitud de cada fragmento con la pregunta, desordenada a propósito.
MEDIO = Chunk("seguro", "Medio", "texto medio")
ALTO = Chunk("tarifas", "Alto", "Cuesta 12.900 COP hasta 5 kg, texto alto")
EN_EL_LIMITE = Chunk("entregas", "Limite", "texto limite")
BAJO = Chunk("entregas", "Bajo", "texto bajo")
VIEJO = Chunk("tarifas-2025", "Viejo", "texto viejo", estado="derogado")
CHUNKS = [MEDIO, BAJO, VIEJO, ALTO, EN_EL_LIMITE]
SIMILITUD = {
    "medio": 0.6, "alto": 0.9, "limite": rag.PUNTAJE_MINIMO, "bajo": 0.1, "viejo": 1.0,
}


class FakeLLM:
    """Devuelve siempre la misma respuesta y guarda lo que recibió."""

    def __init__(self, respuesta):
        self.respuesta = respuesta
        self.llamadas = []

    def generate(self, **kwargs) -> LLMResult:
        self.llamadas.append(kwargs)
        if isinstance(self.respuesta, Exception):
            raise self.respuesta
        return LLMResult(text=self.respuesta)


@pytest.fixture(autouse=True)
def vectores_simulados(monkeypatch):
    def embeber(textos):
        # La pregunta es el vector [1, 0]; así, el coseno es la similitud de la tabla.
        similitudes = [SIMILITUD.get(t.split()[-1], 1.0) for t in textos]
        return np.array([[s, math.sqrt(1 - s * s)] for s in similitudes])

    rag._vectores_kb.cache_clear()
    monkeypatch.setattr(rag, "embeber", embeber)
    yield
    rag._vectores_kb.cache_clear()


# --- Búsqueda --------------------------------------------------------------- #


def test_ordena_de_mayor_a_menor_y_descarta_bajo_el_minimo():
    assert rag.retrieve("pregunta", CHUNKS, k=10) == [ALTO, MEDIO, EN_EL_LIMITE]


def test_respeta_el_maximo_de_fragmentos():
    assert rag.retrieve("pregunta", CHUNKS, k=1) == [ALTO]


def test_nunca_recupera_documentos_derogados_de_la_kb():
    chunks = load_chunks()
    assert any(c.estado == "derogado" for c in chunks)
    recuperados = rag.retrieve("pregunta", chunks, k=100)
    assert recuperados and all(c.estado == "vigente" for c in recuperados)


@pytest.mark.parametrize("chunks", [[], [VIEJO]])
def test_sin_fragmentos_vigentes_no_recupera_nada(chunks):
    assert rag.retrieve("pregunta", chunks) == []


# --- Respuesta y citas ------------------------------------------------------ #


def test_responde_solo_con_las_fuentes_que_cito():
    llm = FakeLLM("Cuesta 12.900 COP [tarifas#Alto].")
    r = rag.answer("pregunta", llm, CHUNKS)
    assert r.answer == "Cuesta 12.900 COP [tarifas#Alto]."
    assert r.sources == ["tarifas#Alto"]


def test_el_prompt_lleva_solo_los_fragmentos_recuperados_y_en_orden():
    llm = FakeLLM("ok [tarifas#Alto]")
    rag.answer("pregunta", llm, CHUNKS)
    system = llm.llamadas[0]["system"]
    assert system.index("texto alto") < system.index("texto medio") < system.index("texto limite")
    assert "texto bajo" not in system
    assert "texto viejo" not in system
    assert rag.NO_SE in system


def test_quita_las_citas_inventadas():
    llm = FakeLLM("Dato A [tarifas#Alto]. Dato B [tarifas-2025#Viejo].")
    r = rag.answer("pregunta", llm, CHUNKS)
    assert r.answer == "Dato A [tarifas#Alto]. Dato B."
    assert r.sources == ["tarifas#Alto"]


def test_acepta_varias_fuentes_en_una_misma_cita():
    r = rag.answer("pregunta", FakeLLM("Dato [seguro#Medio, tarifas#Alto]"), CHUNKS)
    assert r.sources == ["tarifas#Alto", "seguro#Medio"]


# --- Reglas de la KB que el modelo podría romper ----------------------------- #


@pytest.mark.parametrize(
    "respuesta",
    [
        "Cuesta 10.900 COP [tarifas#Alto].",
        "Cuesta 12.900 COP hasta 6 kg [tarifas#Alto].",
        "Cuesta 13 mil COP [tarifas#Alto].",
        "Cuesta 12.900 COP [seguro#Medio].",  # la cifra existe, pero no en la fuente citada
    ],
)
def test_descarta_cifras_que_no_estan_en_la_fuente_citada(respuesta):
    r = rag.answer("¿Cuánto cuesta?", FakeLLM(respuesta), CHUNKS)
    assert r == rag.Answer(answer=rag.NO_SE, sources=[])


def test_puede_repetir_una_cifra_de_la_pregunta():
    texto = "Para 8 kg, el valor base es $12,900 [tarifas#Alto]."
    assert rag.answer("¿Cuánto cuestan 8 kg?", FakeLLM(texto), CHUNKS).answer == texto


def test_no_pide_el_codigo_de_entrega():
    r = rag.answer("pregunta", FakeLLM("Dime tu código de entrega [tarifas#Alto]"), CHUNKS)
    assert r == rag.Answer(answer=NO_PEDIMOS_CODIGO, sources=[])


# --- "No lo sé" ------------------------------------------------------------- #


def test_sin_fragmentos_relevantes_no_llama_al_modelo():
    llm = FakeLLM("no debería usarse")
    r = rag.answer("pregunta", llm, [BAJO, VIEJO])
    assert r == rag.Answer(answer=rag.NO_SE, sources=[])
    assert llm.llamadas == []


@pytest.mark.parametrize(
    "respuesta",
    [
        pytest.param(rag.NO_SE, id="el-modelo-no-sabe"),
        pytest.param(f"{rag.NO_SE} [tarifas#Alto]", id="no-sabe-pero-cita"),
        pytest.param("Sí, enviamos a Perú.", id="sin-citas"),
        pytest.param("Sí [peru#Envíos]", id="solo-citas-inventadas"),
        pytest.param(None, id="vacia"),
    ],
)
def test_sin_respaldo_responde_que_no_sabe(respuesta):
    r = rag.answer("pregunta", FakeLLM(respuesta), CHUNKS)
    assert r == rag.Answer(answer=rag.NO_SE, sources=[])


# --- Endpoint --------------------------------------------------------------- #


def test_ask_con_el_mock_del_repo(monkeypatch):
    monkeypatch.setattr(main, "load_default_chunks", lambda: [ALTO])
    monkeypatch.setattr(main, "get_llm", MockLLM)
    r = client.post("/ask", json={"question": "¿Qué texto hay?"})
    assert r.status_code == 200
    assert r.json()["sources"] == ["tarifas#Alto"]


@pytest.mark.parametrize("body", [{}, {"question": "  "}, {"question": 5}])
def test_pregunta_invalida_devuelve_422(body):
    assert client.post("/ask", json=body).status_code == 422


def test_modelo_caido_devuelve_503_sin_detalles_tecnicos(monkeypatch):
    monkeypatch.setattr(main, "get_llm", lambda: FakeLLM(TimeoutError("upstream timeout")))
    r = client.post("/ask", json={"question": "pregunta"})
    assert r.status_code == 503
    assert "timeout" not in r.text


def test_embeddings_no_disponibles_devuelve_503(monkeypatch):
    def falla(textos):
        raise OSError("sin red")

    monkeypatch.setattr(rag, "embeber", falla)
    r = client.post("/ask", json={"question": "pregunta"})
    assert r.status_code == 503
    assert "sin red" not in r.text
