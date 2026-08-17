"""
Main Entry Point for CLI and Streamlit GUI.
"""

import sys
import subprocess

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from cli import main as run_cli


def run_streamlit_app() -> None:
    print("Streamlit Web Arayüzü Başlatılıyor...", flush=True)
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--gui":
        run_streamlit_app()
    else:
        run_cli()
