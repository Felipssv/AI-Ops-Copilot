import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
API_HEALTH_URL = "http://127.0.0.1:8000/api/v1/health"


def _wait_for_api(timeout_seconds: float = 45.0) -> bool:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(API_HEALTH_URL, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.4)
    return False


def main() -> None:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(SRC_DIR)

    deploy_mode = env.get("DEPLOY_MODE", "local").strip().lower()
    ui_port = env.get("PORT", "8501")
    ui_address = "0.0.0.0" if deploy_mode == "cloud" else "127.0.0.1"
    max_upload_mb = "15" if deploy_mode == "cloud" else "30"

    python_exe = sys.executable
    api_cmd = [
        python_exe,
        "-m",
        "uvicorn",
        "ai_ops_copilot.api.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
    ]
    ui_cmd = [
        python_exe,
        "-m",
        "streamlit",
        "run",
        str(ROOT_DIR / "app" / "dashboard.py"),
        "--server.port",
        ui_port,
        "--server.address",
        ui_address,
        "--server.headless",
        "true",
        "--server.maxUploadSize",
        max_upload_mb,
        "--browser.gatherUsageStats",
        "false",
    ]

    print("Iniciando API FastAPI na porta 8000...")
    api_proc = subprocess.Popen(api_cmd, cwd=ROOT_DIR, env=env)

    if _wait_for_api():
        print("API FastAPI online em http://127.0.0.1:8000")
    else:
        print("Aviso: API ainda inicializando; subindo Streamlit...")

    print(f"Iniciando Streamlit em http://{ui_address}:{ui_port}...")
    ui_proc = subprocess.Popen(ui_cmd, cwd=ROOT_DIR, env=env)

    stop_requested = False

    def _handle_stop(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _handle_stop)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, _handle_stop)

    print("\nAplicação rodando! Pressione Ctrl+C neste terminal para encerrar API e Dashboard juntos.\n")
    try:
        while not stop_requested:
            if api_proc.poll() is not None or ui_proc.poll() is not None:
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nEncerrando API FastAPI e Dashboard Streamlit...")
    finally:
        print("\nEncerrando API FastAPI e Dashboard Streamlit...")
        for proc in (ui_proc, api_proc):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        print("Processos encerrados com segurança.")


if __name__ == "__main__":
    main()
