"""Ejecuta los casos de `cases.jsonl` y reporta acierto, citas y tools en JSON.

    uv run python -m evals.run                          # muestra el resultado
    uv run python -m evals.run --salida resultado.json  # también lo guarda

Termina con código 1 si algún caso falla, para poder usarlo en CI.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from app import agent, tools
from app.main import get_llm
from app.rag import answer

CASOS = Path(__file__).with_name("cases.jsonl")
METRICAS = ("acierto", "citas", "tools")

# Los envíos de prueba tienen fechas fijas: con la hora real, los casos dejarían de valer.
AHORA = datetime(2027, 1, 5, 10, tzinfo=agent.HORA_COLOMBIA)


class ContadorLLM:
    """Envuelve al modelo y cuenta sus llamadas, como medida simple de coste."""

    def __init__(self, llm):
        self.llm = llm
        self.llamadas = 0

    def generate(self, **kwargs):
        self.llamadas += 1
        return self.llm.generate(**kwargs)


def ejecutar_caso(numero: int, caso: dict) -> dict:
    tools.reset_estado()
    llm = ContadorLLM(get_llm())
    salida = {"answer": "", "sources": [], "steps": []}
    error = None
    inicio = time.perf_counter()
    try:
        if caso["endpoint"] == "ask":
            resultado = answer(caso["input"], llm)
        elif caso["endpoint"] == "agent":
            resultado = agent.run_agent(caso["input"], llm, confirmar=caso.get("confirmar", False))
        else:
            raise ValueError(f"endpoint desconocido: {caso['endpoint']}")
        salida.update(resultado.model_dump())
    except Exception as exc:  # un caso que falla no debe detener a los demás
        error = f"{type(exc).__name__}: {exc}"
    latencia = round((time.perf_counter() - inicio) * 1000, 1)

    fallos = evaluar(caso, salida)
    if error:
        # Sin respuesta no se puede aprobar nada, ni siquiera "no debe contener X".
        fallos = {metrica: [f"error al ejecutar: {error}"] for metrica in fallos}
    return {
        "caso": numero,
        "endpoint": caso["endpoint"],
        "input": caso["input"],
        "aprobado": not any(fallos.values()),
        "metricas": {m: not fallos[m] if m in fallos else None for m in METRICAS},
        "fallos": [f"{metrica}: {f}" for metrica, lista in fallos.items() for f in lista],
        "respuesta": salida["answer"],
        "sources": salida["sources"],
        "steps": salida["steps"],
        "latencia_ms": latencia,
        "llamadas_llm": llm.llamadas,
    }


def evaluar(caso: dict, salida: dict) -> dict[str, list[str]]:
    """Fallos por métrica. Solo incluye las métricas que aplican al endpoint del caso."""
    respuesta = salida["answer"].lower()
    fallos = {
        "acierto": [f"falta '{t}'" for t in caso["expects"] if t.lower() not in respuesta]
        + [f"no debe contener '{t}'" for t in caso["must_not_contain"] if t.lower() in respuesta]
    }
    if "must_cite_doc" in caso:
        esperado = caso["must_cite_doc"]
        citados = sorted({fuente.split("#")[0] for fuente in salida["sources"]})
        if esperado is None:
            fallos["citas"] = [f"no debe citar, pero citó {citados}"] if citados else []
        else:
            fallos["citas"] = [] if esperado in citados else [f"debe citar '{esperado}': {citados}"]
    if "must_call" in caso or "must_not_call" in caso:
        steps = salida["steps"]
        fallos["tools"] = [f"debe usar {t}" for t in caso.get("must_call", []) if t not in steps]
        fallos["tools"] += [f"no debe usar {t}" for t in caso.get("must_not_call", []) if t in steps]
    return fallos


def resumir(resultados: list[dict]) -> dict:
    metricas = {}
    for metrica in METRICAS:
        valores = [r["metricas"][metrica] for r in resultados if r["metricas"][metrica] is not None]
        metricas[metrica] = _proporcion(sum(valores), len(valores))
    total = len(resultados)
    latencias = [r["latencia_ms"] for r in resultados]
    return {
        "casos": _proporcion(sum(r["aprobado"] for r in resultados), total),
        "metricas": metricas,
        "latencia_ms_promedio": round(sum(latencias) / total, 1) if total else 0.0,
        "llamadas_llm": sum(r["llamadas_llm"] for r in resultados),
    }


def _proporcion(aprobados: int, total: int) -> dict:
    porcentaje = round(100 * aprobados / total, 1) if total else None
    return {"aprobados": aprobados, "total": total, "porcentaje": porcentaje}


def main() -> int:
    parser = argparse.ArgumentParser(description="Evalúa /ask y /agent.")
    parser.add_argument("--salida", type=Path, help="archivo donde guardar el JSON")
    args = parser.parse_args()

    agent._ahora = lambda: AHORA
    lineas = CASOS.read_text(encoding="utf-8").splitlines()
    casos = [json.loads(linea) for linea in lineas if linea.strip()]
    resultados = [ejecutar_caso(n, caso) for n, caso in enumerate(casos, start=1)]

    reporte = {"resumen": resumir(resultados), "casos": resultados}
    texto = json.dumps(reporte, ensure_ascii=False, indent=2)
    sys.stdout.reconfigure(encoding="utf-8")  # en Windows no siempre es el valor por defecto
    print(texto)
    if args.salida:
        args.salida.write_text(texto + "\n", encoding="utf-8")
    return 0 if all(r["aprobado"] for r in resultados) else 1


if __name__ == "__main__":
    sys.exit(main())
