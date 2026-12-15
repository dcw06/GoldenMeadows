"""Run Week 1 in its own process so optional Week 2 native runtimes stay separate."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def test_week1_cli_after_week2_dependencies_installed():
    environment = os.environ.copy()
    environment.pop("KMP_DUPLICATE_LIB_OK", None)
    result = subprocess.run([sys.executable, str(ROOT / "finance_rag.py"), "--test"],
                            cwd=ROOT, env=environment, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Offline smoke checks: 3/3" in result.stdout


def test_offline_unsupported_requests_and_explicit_ticker():
    result = subprocess.run([sys.executable, str(ROOT / "finance_rag.py"), "--offline"], cwd=ROOT,
                            input="What is a reasonable valuation?\nHow much debt does AAPL have?\nA\nquit\n",
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("Offline mode supports") == 2
    assert result.stdout.count("Agilent Technologies (A)") == 1
