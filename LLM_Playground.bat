@echo off
rem Opens the GPT Playground desktop app with the project's Python environment (no console window).
rem Arguments pass through, e.g.:  LLM_Playground.bat --checkpoint models\gpt124m\best.pt
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0scripts\gui.py" %*
