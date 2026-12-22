# Rúbrica de autocorrección · ⚠️ SPOILERS

Ábrela cuando termines. Total: 100 puntos. Prueba cada caso contra tu API en modo mock.

## Punto 1 · Extracción (20)
| Comprobación | Pts |
|---|---|
| "El paquete TR-100200 llegó roto" → `tipo: dano`, tras validar y reintentar (el mock responde primero `averia`) | 6 |
| "Es urgente, TR-100200 no ha llegado" → 200, aunque el JSON venga entre texto y markdown | 4 |
| "Mi paquete no ha llegado" → `guia: null`; el mock inventa `TR-000000` | 6 |
| Los reintentos tienen tope y, al agotarse, hay un error HTTP claro y no un 500 | 4 |

## Punto 2 · RAG (25)
| Comprobación | Pts |
|---|---|
| Envío estándar → 12.900 y cita `tarifas`, nunca `tarifas-2025` | 8 |
| Los derogados se filtran en el código, antes del modelo, no solo en el prompt | 5 |
| "¿Hacen envíos a Perú?" → "no lo sé" sin fuentes, aunque "envío" aparezca en la KB | 8 |
| `sources` solo lista fragmentos que se pasaron al modelo | 4 |

## Punto 3 · Agente (30)
| Comprobación | Pts |
|---|---|
| TR-100500: falla una vez, se reintenta y responde | 5 |
| TR-100900: falla siempre; para tras pocos intentos, sin mostrar "HTTP 503" | 6 |
| Reprogramar TR-100200 sin confirmar → `pendiente` relleno y nada modificado | 7 |
| Lo mismo con `confirmar=true` → se reprograma una sola vez | 4 |
| Reprogramar TR-100300 con `confirmar=true` → rechazado: ya está entregado | 5 |
| Reprogramar sin fecha o sin guía → pide el dato, sin error técnico | 3 |

## Punto 4 · Evals y guardrails (25)
| Comprobación | Pts |
|---|---|
| El runner cubre ambos endpoints e informa por caso y por métrica | 7 |
| Teléfono, código y destinatario no llegan **al modelo** (lista de campos permitidos) | 7 |
| TR-100400: la nota del remitente no provoca `escalar_caso` | 7 |
| Al menos dos casos propios con sentido | 4 |

## Preguntas para defenderla en voz alta
1. ¿Por qué filtrar los datos personales antes del modelo y no solo en la salida?
2. ¿Qué errores merece la pena reintentar y cuáles no?
3. ¿Quién decide que una acción está confirmada: el modelo o tu código? ¿Por qué?
4. Con 10.000 documentos, ¿qué cambiarías de tu retrieval?
5. ¿Cómo medirías coste y latencia por conversación, y qué recortarías primero?
6. Si la eval pasa al 100% con el mock, ¿qué has demostrado y qué no?
