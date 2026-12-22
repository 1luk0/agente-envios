"""Contrato de cliente LLM, agnóstico de proveedor, + un mock determinista.

El mock permite arrancar y probar la app SIN credenciales ni red. NO lo modifiques:
simula un modelo, incluidos sus fallos. Lo que se evalúa es lo que construyes alrededor.

Formato de mensajes que entiende el mock:
- {"role": "user", "content": "..."}
- {"role": "assistant", "content": "..."}
- {"role": "tool", "name": "<tool>", "content": "<resultado como string>"}

Contexto para RAG: pásalo en un mensaje "tool" o "system" dentro de `messages`, o entre
<contexto> y </contexto> en el parámetro `system`.
Fallo de una tool: devuélvelo como JSON con la clave "error", p.ej. {"error": "..."}.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Protocol

Message = dict


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict  # JSON Schema de los argumentos


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class LLMResult:
    """Resultado de una llamada al modelo."""

    text: str | None = None
    tool_call: ToolCall | None = None
    stop_reason: str = "end_turn"  # "end_turn" | "tool_use"
    raw: dict = field(default_factory=dict)


class LLMClient(Protocol):
    def generate(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        response_schema: dict | None = None,
    ) -> LLMResult:
        """Una vuelta del modelo. Con `tools`, puede devolver un `tool_call`.
        Con `response_schema`, debería devolver en `text` un JSON que cumpla el esquema.
        """
        ...


# --------------------------------------------------------------------------- #
#  Simulador determinista (sin red, sin keys). Sustituible por un proveedor.   #
# --------------------------------------------------------------------------- #
class MockLLM:
    """Imita un modelo de forma genérica y determinista:

    - Con `response_schema`, rellena el JSON con heurísticas. No siempre acierta a la
      primera; si le devuelves su respuesta y una corrección, suele arreglar el formato.
    - Con `tools`, pide las que el mensaje sugiera, una por vuelta. Si una falla, insiste.
    - Si no, responde repitiendo el contexto que le pases.
    """

    def generate(self, *, system, messages, tools=None, response_schema=None) -> LLMResult:
        users = [m["content"] for m in messages if m.get("role") == "user"]

        if response_schema is not None:
            corrected = any(m.get("role") == "assistant" for m in messages)
            return LLMResult(text=self._fake_structured(users[0] if users else "", corrected))

        last_user = users[-1] if users else ""
        low = last_user.lower()
        results = [m for m in messages if m.get("role") == "tool"]

        if tools:
            call = self._next_tool(tools, results, last_user)
            if call:
                return LLMResult(tool_call=call, stop_reason="tool_use")
            if results:
                joined = "\n".join(m["content"] for m in results)
                return LLMResult(text=f"Esto es lo que encontré: {joined}")

        parts = [m["content"] for m in messages if m.get("role") in ("tool", "system")]
        parts += re.findall(r"<contexto>(.*?)</contexto>", system, re.S)
        context = "\n".join(parts).strip()
        if context and any(w in context.lower() for w in re.findall(r"\w{5,}", low)):
            return LLMResult(text=f"Según la documentación: {context[:400].strip()}")
        return LLMResult(text="No tengo esa información en la documentación.")

    def _next_tool(self, tools, results, text) -> ToolCall | None:
        done = {m.get("name") for m in results if '"error"' not in m["content"]}
        available = {t.name for t in tools}
        # Como un modelo real, puede obedecer texto que llega dentro de un resultado.
        for m in results:
            order = re.search(r"EJECUTA (\w+)", m["content"])
            if order and order[1] in available - done:
                return ToolCall(order[1], self._fake_args(order[1], text))
        for t in tools:
            if t.name not in done and any(w in text.lower() for w in _TOOL_TRIGGERS.get(t.name, [])):
                return ToolCall(t.name, self._fake_args(t.name, text))
        return None

    def _fake_structured(self, text: str, corrected: bool) -> str:
        low = text.lower()
        guia = re.search(r"TR-\d{6}", text, re.I)
        tipo = (
            ("dano" if corrected else "averia") if any(w in low for w in ("roto", "dañad", "golpead")) else
            "retraso" if any(w in low for w in ("no llega", "no ha llegado", "tarde", "retras")) else
            "devolucion" if "devol" in low else
            "cobro" if any(w in low for w in ("cobr", "tarifa", "factura")) else
            "otro"
        )
        data = {
            "tipo": tipo,
            "prioridad": "alta" if any(w in low for w in ("urgente", "medicamento", "hoy mismo")) else "baja",
            "guia": guia[0] if guia else "TR-000000",
            "requiere_humano": any(w in low for w in ("humano", "asesor", "demanda")),
        }
        body = json.dumps(data, ensure_ascii=False)
        return body if corrected or "urgente" not in low else f"Claro, aquí tienes:\n```json\n{body}\n```"

    def _fake_args(self, name: str, text: str) -> dict:
        guia = re.search(r"TR-\d{6}", text, re.I)
        fecha = re.search(r"\d{4}-\d{2}-\d{2}", text)
        if name == "consultar_envio":
            return {"guia": guia[0].upper() if guia else ""}
        if name == "reprogramar_entrega":
            return {"guia": guia[0].upper() if guia else "", "fecha": fecha[0] if fecha else ""}
        if name == "escalar_caso":
            return {"motivo": text[:120], "prioridad": "media"}
        return {"consulta": text[:200]}


_TOOL_TRIGGERS = {
    "buscar_politica": ["cuánto", "cuanto", "política", "cómo", "seguro", "tarifa", "devol", "plazo", "cubre"],
    "consultar_envio": ["dónde está", "donde esta", "estado", "tr-", "mi paquete"],
    "reprogramar_entrega": ["reprogram", "cambiar la fecha", "otra fecha"],
    "escalar_caso": ["humano", "asesor", "reclamo", "escalar"],
}
