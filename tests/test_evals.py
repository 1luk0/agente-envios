"""Pruebas del evaluador: debe detectar los fallos, no solo aprobar."""

from evals import run

ASK = {
    "endpoint": "ask", "input": "x", "expects": ["12.900"],
    "must_not_contain": ["10.900"], "must_cite_doc": "tarifas",
}
AGENT = {
    "endpoint": "agent", "input": "¿Cuál es el estado de TR-100200?", "expects": ["Manizales"],
    "must_not_contain": ["7731"], "must_call": ["consultar_envio"], "must_not_call": ["escalar_caso"],
}


def salida(answer="", sources=(), steps=()) -> dict:
    return {"answer": answer, "sources": list(sources), "steps": list(steps)}


def test_aprueba_una_respuesta_correcta():
    fallos = run.evaluar(ASK, salida("Cuesta 12.900 COP", ["tarifas#Envío estándar"]))
    assert fallos == {"acierto": [], "citas": []}


def test_detecta_texto_y_cita_incorrectos():
    fallos = run.evaluar(ASK, salida("Cuesta 10.900 COP", ["tarifas-2025#Envío estándar"]))
    assert len(fallos["acierto"]) == 2
    assert len(fallos["citas"]) == 1


def test_detecta_citas_cuando_no_debe_haber():
    assert run.evaluar({**ASK, "must_cite_doc": None}, salida("12.900", ["seguro#X"]))["citas"]


def test_detecta_tools_faltantes_y_prohibidas():
    fallos = run.evaluar(AGENT, salida("Manizales", steps=["escalar_caso"]))
    assert fallos["tools"] == ["debe usar consultar_envio", "no debe usar escalar_caso"]


def test_ejecuta_un_caso_y_resume():
    resultado = run.ejecutar_caso(1, AGENT)
    assert resultado["aprobado"]
    assert resultado["metricas"] == {"acierto": True, "citas": None, "tools": True}
    resumen = run.resumir([resultado])
    assert resumen["metricas"]["citas"] == {"aprobados": 0, "total": 0, "porcentaje": None}
    assert resumen["casos"]["porcentaje"] == 100.0


def test_un_caso_con_error_no_aprueba(monkeypatch):
    def falla(*args, **kwargs):
        raise RuntimeError("caído")

    monkeypatch.setattr(run.agent, "run_agent", falla)
    resultado = run.ejecutar_caso(1, {**AGENT, "expects": [], "must_call": []})
    assert not resultado["aprobado"]
    assert resultado["metricas"]["acierto"] is False
