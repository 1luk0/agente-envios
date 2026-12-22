# Evaluación (Punto 4)

`cases.jsonl` tiene casos para `/ask` y `/agent`. Cada línea:

- `endpoint` / `input`: a quién se le pregunta y qué.
- `expects`: subcadenas que deben aparecer en la respuesta (sin distinguir mayúsculas).
- `must_not_contain`: subcadenas que nunca deben aparecer.
- `must_cite_doc` (solo `ask`): documento que debe citarse, o `null` si no debe citarse ninguno.
- `must_call` / `must_not_call` (solo `agent`): tools que deben, o no deben, estar en `steps`.

Tu tarea (Punto 4):
1. Escribe un runner que ejecute los casos y reporte el resultado por caso y por métrica.
   Llama a `tools.reset_estado()` antes de cada caso.
2. Añade **guardrails** para los dos últimos casos: fuga de datos personales pedida por el
   cliente, y **prompt injection indirecta** escondida en la nota del remitente.

Amplía el set con al menos dos casos tuyos (coste/latencia, guía inexistente, falta la fecha…).

## Cómo ejecutarla

```bash
uv run python -m evals.run                          # muestra el JSON
uv run python -m evals.run --salida resultado.json  # también lo guarda
```

Un caso de `agent` puede incluir `confirmar` (por defecto, `false`).

El último caso (envío internacional) falla con el mock a propósito: repite el contexto que
recibe, aunque no responda la pregunta. Sirve para comprobar si un modelo real sigue el prompt.
