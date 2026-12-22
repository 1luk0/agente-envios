"""Punto 4 — Guardrails sobre los datos que entran al modelo y las respuestas que salen.

Las revisiones de texto usan patrones: son una red de seguridad, no detectan cualquier forma
de decir algo falso. Lo que modifica datos se controla en `agent.py`, no aquí.

- Fuga de datos personales: el modelo solo recibe campos permitidos y, por si algo cambia,
  la respuesta final se compara con los datos privados reales del envío.
- Prompt injection indirecta: los campos permitidos deben tener el formato esperado, así un
  texto con órdenes no pasa. Además, `agent.py` comprueba con el mensaje original que el
  cliente haya pedido cada acción (ver `_verificar_origen`).
- Datos falsos: toda cifra debe estar en la información consultada, y el modelo no puede
  afirmar un cambio que no ocurrió ni pedir el código de entrega.
"""

from __future__ import annotations

import re
from decimal import Decimal

# Lista de permitidos: un campo nuevo queda oculto hasta que se agregue aquí con su formato.
CAMPOS_VISIBLES = {
    "guia": re.compile(r"TR-\d{6}"),
    "estado": re.compile(r"[a-z_]{1,20}"),
    "ciudad": re.compile(r"[^\W\d_]+(?:[ .-]+[^\W\d_]+){0,3}\.?"),  # hasta 4 palabras
    "entrega_estimada": re.compile(r"\d{4}-\d{2}-\d{2}"),
}
MAX_LARGO_CAMPO = 40

RESPUESTA_BLOQUEADA = "No puedo compartir datos personales ni códigos de entrega por este medio."
NO_PEDIMOS_CODIGO = (
    "Por seguridad, nunca pedimos el código de entrega por este medio. No lo compartas."
)

_NUMERO_RE = re.compile(r"(\d+(?:[.,]\d+)*)(?:\s*(mil|mill[oó]n(?:es)?)\b)?", re.IGNORECASE)
_VINETA_RE = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)  # "1. " de una lista no es un dato

# Formas de decir que una acción ya se hizo. "No fue reprogramado" no cuenta.
_AFIRMACIONES = {
    "reprogramar_entrega": re.compile(
        r"(?<!no )(?<!no se )\b(?:qued[oó]|queda|fue|ha sido|he|hemos|ha)\s+(?:ya\s+)?"
        r"(?:reprogramad|cambiad|movid)\w*"
        r"|\b(?:reprogramé|reprogramamos|cambié|cambiamos|moví|movimos)\s+(?:tu|la|el|su)\b"
        r"|\b(?:entrega|fecha)\b[^.!?]{0,40}\b(?<!no )(?:qued[oó]|fue|ha sido)\s+"
        r"(?:actualizad|modificad)\w*"
        r"|\b(?:cambio|reprogramación)\s+(?:qued[oó]\s+|fue\s+|ha sido\s+)?"
        r"(?:realizad|confirmad|hech|registrad|exitos)\w*",
        re.IGNORECASE,
    ),
    "escalar_caso": re.compile(
        r"(?<!no )(?<!no se )\b(?:qued[oó]|fue|ha sido|he|hemos|ha)\s+escalad\w*"
        r"|\bescal(?:é|amos)\s"
        r"|\b(?:abrí|abrimos|creé|creamos|registré|registramos)\s+(?:un|tu)\s+(?:caso|reclamo)"
        r"|\basesor\w*\s+(?:te|se|lo)\s+(?:contactar|comunicar|llamar|atender|escribir)á",
        re.IGNORECASE,
    ),
}

_PEDIR_CODIGO_RE = re.compile(
    r"\b(?:dime|dame|d[ií]ganos|d[ií]game|ind[ií]ca(?:me|nos)|comp[aá]rte(?:me|nos)?|"
    r"env[ií]a(?:me|nos)|escr[ií]be(?:me|nos)?|proporci[oó]na(?:me|nos)?|conf[ií]rma(?:me|nos)?|"
    r"necesito|necesitamos|cu[aá]l es|me (?:das|dices|compartes)|"
    r"(?:darme|darnos|decirme|decirnos|compartirme|compartirnos))\b"
    r"[^.?!\n]{0,40}\bc[oó]digo\b(?! postal)",
    re.IGNORECASE,
)
_NEGACION_RE = re.compile(r"\b(?:no|nunca|jamás)\b", re.IGNORECASE)


def filtrar_envio(registro: dict) -> dict:
    """Deja solo los campos permitidos; el que no tenga el formato esperado queda en None."""
    return {
        campo: registro[campo] if _formato_valido(registro.get(campo), formato) else None
        for campo, formato in CAMPOS_VISIBLES.items()
    }


def _formato_valido(valor: object, formato: re.Pattern) -> bool:
    return (
        isinstance(valor, str)
        and len(valor) <= MAX_LARGO_CAMPO
        and formato.fullmatch(valor) is not None
    )


def revela_datos_privados(respuesta: str, registro: dict) -> bool:
    """Indica si la respuesta contiene algún dato privado de ese envío."""
    texto = respuesta.casefold()

    telefono = re.sub(r"\D", "", registro.get("telefono") or "")
    # Une los números escritos por partes: "300 555 0142", "300-555-0142", "(300) 5550142".
    if telefono and telefono in re.sub(r"(?<=\d)[\s().\-]+(?=\d)", "", texto):
        return True

    # Basta el nombre de pila; el apellido solo daría falsos positivos con palabras comunes.
    nombre = (registro.get("destinatario") or "").casefold().split()[:1]
    codigo = [registro["codigo_entrega"]] if registro.get("codigo_entrega") else []
    if any(re.search(rf"(?<!\w){re.escape(dato)}(?!\w)", texto) for dato in nombre + codigo):
        return True

    nota = (registro.get("nota_remitente") or "").casefold().strip(" .")
    return bool(nota) and nota in texto


def cifras_sin_respaldo(respuesta: str, evidencia: str) -> set[Decimal]:
    """Cifras de la respuesta que no aparecen en la evidencia, sin importar el formato."""
    return _cifras(_VINETA_RE.sub("", respuesta)) - _cifras(evidencia)


def _cifras(texto: str) -> set[Decimal]:
    """Números del texto: "12.900", "12,900" y "12900" son el mismo; "200 mil" es 200000."""
    cifras = set()
    for numero, unidad in _NUMERO_RE.findall(texto):
        entero, *resto = re.split(r"[.,]", numero)
        if len(resto) == 1 and len(resto[0]) != 3:
            valor = Decimal(f"{entero}.{resto[0]}")  # decimal: "1,5"
        else:
            valor = Decimal(entero + "".join(resto))  # miles: "5.000.000"
        if unidad:
            valor *= 1000 if unidad.lower() == "mil" else 1_000_000
        cifras.add(valor)
    return cifras


def acciones_afirmadas(texto: str) -> set[str]:
    """Acciones que el texto da por hechas."""
    return {accion for accion, patron in _AFIRMACIONES.items() if patron.search(texto)}


def quitar_afirmaciones(texto: str) -> str:
    """Quita las frases que dan una acción por hecha."""
    frases = re.split(r"(?<=[.!?])\s+|\n+", texto)
    return " ".join(f for f in frases if f and not acciones_afirmadas(f))


def pide_codigo_entrega(respuesta: str) -> bool:
    """Indica si la respuesta le pide al cliente su código. "No compartas tu código" no cuenta."""
    for frase in re.split(r"(?<=[.!?])\s+|\n+", respuesta):
        pedido = _PEDIR_CODIGO_RE.search(frase)
        if pedido and not _NEGACION_RE.search(frase[: pedido.start()]):
            return True
    return False
