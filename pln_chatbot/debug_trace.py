"""
Trazas en consola al estilo del script original («DEBUG …») para que el alumnado
vea el camino de ejecución (NLTK → fallback → spaCy → base de conocimiento).

Control:
  - Variable de entorno PLN_CHATBOT_TRACE: 1 (por defecto), 0 / false / off para desactivar.
  - En consola: /trace on | /trace off | /trace default (vuelve a seguir el entorno).
  - En Telegram: `interaction.handle_turn` silencia estas líneas aunque PLN_CHATBOT_TRACE=1,
    para que la conversación en el móvil sea limpia (la consola del proyecto sigue mostrándolas).
"""

from __future__ import annotations

import contextvars
import os
from contextlib import contextmanager
from typing import Iterator, Optional

_override: Optional[bool] = None

# Cuando es True, debug_trace no imprime (p. ej. turno procesado para Telegram).
_suppress_stdout: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "pln_chatbot_suppress_pipeline_trace", default=False
)


def trace_enabled() -> bool:
    if _override is not None:
        return _override
    v = os.environ.get("PLN_CHATBOT_TRACE", "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def set_trace_override(on: Optional[bool]) -> None:
    """None = respetar solo PLN_CHATBOT_TRACE; True/False fuerza trazas en la sesión."""
    global _override
    _override = on


def debug_trace(msg: str) -> None:
    if _suppress_stdout.get():
        return
    if trace_enabled():
        print(msg, flush=True)


@contextmanager
def pipeline_traces_to_stdout(enabled: bool) -> Iterator[None]:
    """
    enabled=True: mismas reglas que siempre (PLN_CHATBOT_TRACE + /trace).
    enabled=False: no se imprimen líneas «DEBUG …» del pipeline (respuesta Telegram).
    """
    token = _suppress_stdout.set(not enabled)
    try:
        yield
    finally:
        _suppress_stdout.reset(token)
