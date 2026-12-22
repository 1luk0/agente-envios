"""Carga de la base de conocimiento (KB) en markdown.

Te damos el cargador y un troceado naíf por secciones. La *recuperación*
(qué fragmentos pasar al modelo) es parte del Punto 2: impleméntala en `rag.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

KB_DIR = Path(__file__).resolve().parent.parent / "data" / "kb"


@dataclass
class Chunk:
    doc: str  # nombre del fichero, p.ej. "seguro"
    title: str  # título de la sección (## ...)
    text: str  # contenido de la sección
    estado: str = "vigente"  # "vigente" | "derogado" (cabecera del documento)


def load_chunks(kb_dir: Path = KB_DIR) -> list[Chunk]:
    """Trocea cada .md por encabezados `## `. Devuelve TODOS, también los derogados."""
    chunks: list[Chunk] = []
    for md in sorted(kb_dir.glob("*.md")):
        lines = md.read_text(encoding="utf-8").splitlines()
        estado = "vigente"
        if lines and lines[0].startswith("estado:"):
            estado = lines.pop(0).split(":", 1)[1].strip()
        title, buffer = md.stem, []
        for line in lines + ["## "]:  # centinela: cierra la última sección
            if line.startswith("## "):
                text = "\n".join(buffer).strip()
                if text:
                    chunks.append(Chunk(md.stem, title, text, estado))
                title, buffer = line[3:].strip(), []
            elif not line.startswith("# "):
                buffer.append(line)
    return chunks
