# src/utils/progress.py
from __future__ import annotations
from contextlib import contextmanager
import sys

# Streamlit UI status (if available)
try:
    import streamlit as st  # noqa: F401
    _HAS_ST = True
except Exception:
    _HAS_ST = False

# Rich terminal status (pretty spinner in your pod terminal)
try:
    from rich.console import Console
    _CONSOLE = Console(stderr=True)
    _HAS_RICH = sys.stderr.isatty()
except Exception:
    _CONSOLE, _HAS_RICH = None, False


@contextmanager
def step(label: str, ui: bool = True, terminal: bool = True, expanded: bool = True):
    """
    Dual status context manager. Shows a spinner in Streamlit (if available)
    and a spinner in the terminal (if rich+tty available).
    """
    ui_status = None
    term_status = None
    try:
        if ui and _HAS_ST:
            ui_status = st.status(label, expanded=expanded)
            ui_status.__enter__()
        if terminal and _HAS_RICH:
            term_status = _CONSOLE.status(f"[cyan]{label}[/cyan]", spinner="dots")
            term_status.__enter__()
        yield
        if ui_status:
            ui_status.update(label=f"{label} ✅", state="complete")
        if _HAS_RICH:
            _CONSOLE.log(f"{label} ✅")
    finally:
        if ui_status:
            ui_status.__exit__(None, None, None)
        if term_status:
            term_status.__exit__(None, None, None)
