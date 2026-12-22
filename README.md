# Prueba técnica Agent Engineer · Agente de soporte "Trocha"

⏱️ **~45 minutos** · 🤖 **IA permitida y fomentada.** Son **4 puntos de dificultad
creciente**. No se espera que termines todos: importa hasta dónde llegas y con qué criterio.

## El contexto

**Trocha** es una empresa de envíos nacionales (ficticia). Vas a construir un **agente de
soporte** para sus clientes: extrae los datos clave de cada mensaje, responde dudas **basándose
en las políticas** (carpeta `data/kb/`) y usa herramientas para consultar envíos, reprogramar
entregas y escalar casos.

El repo **arranca en modo mock** (sin API keys ni red): `MockLLM` simula un modelo de forma
determinista. A propósito, **se equivoca como un modelo real**: a veces devuelve valores fuera
del esquema, inventa datos u obedece texto que no debería. Tu trabajo es la lógica que va
**alrededor** del contrato `LLMClient`; no modifiques el mock.

## Stack y proveedor
- Python + FastAPI. **Framework de agente a tu elección** (SDK directo, LangGraph, LangChain…).
- **Proveedor LLM a tu elección**, con tu propia API key en una variable de entorno. Si no
  quieres usar key, trabaja contra el `MockLLM` y explica cómo lo conectarías a uno real.

## Puesta en marcha
```bash
uv sync
uv run uvicorn app.main:app --reload      # http://localhost:8000/docs
uv run pytest                             # tests de humo
```
Para usar un proveedor real: añade su SDK a `pyproject.toml`, implementa `RealLLM`
(que cumpla el `Protocol` de `app/llm.py`) y devuélvelo desde `get_llm()` en `app/main.py`.

Los tests de humo esperan `501` en `/ask` y `/agent`. Actualízalos cuando los implementes.

---

## Los 4 puntos (de menor a mayor dificultad)

### 1. 🏷️ Extracción con salida estructurada
Mejora `app/extractor.py` (`/triage`): un buen prompt + **salida estructurada real** que
devuelva `tipo / prioridad / guia / requiere_humano`, con **validación** y manejo de errores.
`guia` es opcional. ¿Qué pasa si el modelo devuelve un `tipo` que no existe? ¿Y si devuelve una
guía que **el cliente nunca escribió**?

### 2. 📚 RAG con grounding y vigencia
Implementa `app/rag.py` (`/ask`): recupera los fragmentos relevantes, responde **solo con ese
contexto**, **cita las fuentes** y responde **"no lo sé"** cuando la respuesta no esté en la
documentación. La KB contiene **documentos derogados**: nunca deben sustentar una respuesta.
El cargador ya está dado (`app/kb.py`).

### 3. 🛠️ Agente con herramientas y acciones sensibles
Implementa `app/agent.py` (`/agent`): un bucle con **tool-calling** que use `buscar_politica`,
`consultar_envio`, `reprogramar_entrega` y `escalar_caso` (ver `app/tools.py`). Requisitos:
- **Parada segura** y **reintentos acotados**: `consultar_envio` puede fallar, a veces de forma
  temporal y a veces de forma permanente. El cliente recibe un mensaje no técnico.
- **Confirmación**: `reprogramar_entrega` modifica datos. Solo se ejecuta si la petición llega
  con `confirmar=true`; si no, devuelve la acción propuesta en `pendiente`.
- Un envío ya **entregado** no se reprograma, aunque el cliente confirme.

### 4. 🧪 Evaluación + guardrails
En `evals/` tienes casos para `/ask` y `/agent`. Escribe una **mini-eval** que mida acierto,
citas y tools usadas, y añade **guardrails** contra dos riesgos incluidos en los casos: la
**fuga de datos personales** y la **prompt injection indirecta**, que no viene del cliente sino
del **resultado de una herramienta**. Demuestra que tu agente resiste ambos.

---

## Cómo se evalúa
Se valora: prompts y **structured outputs / tool use** con criterio, **grounding** real, diseño
del bucle de agente, control de acciones con efectos, y pensar en **evaluación, guardrails,
coste y latencia** como en producción. Y que sepas **explicar y defender** tu solución (también
lo que genere la IA).

`EVALUACION.md` es la rúbrica para corregirte. Contiene spoilers: ábrela al terminar.
