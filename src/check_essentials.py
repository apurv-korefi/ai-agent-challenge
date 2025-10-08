import os
import sys
import subprocess

def install_package(pkg_name: str):
    print(f"[INFO] Installing missing package '{pkg_name}'...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg_name])

def check_pip_package(pkg_name: str):
    try:
        __import__(pkg_name)
        print(f"[OK] Package '{pkg_name}' is installed.")
    except ImportError:
        print(f"[FAIL] Package '{pkg_name}' is NOT installed.")
        install_package(pkg_name)
        try:
            __import__(pkg_name)
            print(f"[OK] Package '{pkg_name}' installed successfully.")
        except ImportError:
            print(f"[ERROR] Failed to install package '{pkg_name}'. Install manually.")
            sys.exit(1)

def check_environment():
    print("Checking essentials for AI Agent pipeline...")

    for pkg in ["pandas", "google.genai"]:
        check_pip_package(pkg)

    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        print("[OK] GEMINI_API_KEY is set.")
    else:
        print("[FAIL] GEMINI_API_KEY environment variable is NOT set.")

    for folder in ["data", "custom_parsers"]:
        if os.path.exists(folder):
            print(f"[OK] Folder '{folder}' found.")
        else:
            print(f"[FAIL] Folder '{folder}' is missing.")

    print("All essentials verified or attempted to fix.")
