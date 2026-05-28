"""
run_index.py
Runs the GraphRAG indexing pipeline on your prepared txt files.

Usage:
    python scripts/run_index.py
"""

import os
import subprocess
import sys
import argparse
import re

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

def check_env():
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    key = os.getenv("GEMINI_API_KEY", "") or os.getenv("GRAPHRAG_API_KEY", "")
    placeholder_keys = {
        "paste_your_kilo_code_api_key_here",
        "your_api_key_here",
        "your_actual_key_here",
    }
    if not key or key in placeholder_keys:
        print("ERROR: Please paste your model provider API key in the .env file first.")
        print("  settings.yaml currently uses GEMINI_API_KEY.")
        sys.exit(1)
    print("OK: API key found")

def configured_file_pattern(root: str) -> str | None:
    settings_path = os.path.join(root, "settings.yaml")
    try:
        import yaml

        with open(settings_path, encoding="utf-8") as settings_file:
            settings = yaml.safe_load(settings_file)
    except (OSError, ImportError):
        return None

    input_settings = settings.get("input", {}) if isinstance(settings, dict) else {}
    file_pattern = input_settings.get("file_pattern")
    return file_pattern if isinstance(file_pattern, str) else None


def check_input(root: str):
    input_dir = os.path.join(os.path.dirname(__file__), "..", "input")
    os.makedirs(input_dir, exist_ok=True)
    txt_files = [f for f in os.listdir(input_dir) if f.endswith(".txt")]
    if not txt_files:
        print("ERROR: No .txt files found in input/")
        print("  Run: python scripts/convert_docx.py  first")
        sys.exit(1)

    file_pattern = configured_file_pattern(root)
    if file_pattern:
        selected_files = [f for f in txt_files if re.match(file_pattern, f)]
        print(f"OK: Found {len(txt_files)} txt files in input/")
        print(f"OK: settings.yaml file_pattern selects {len(selected_files)} txt files")
        for filename in selected_files[:10]:
            print(f"  - {filename}")
        if len(selected_files) > 10:
            print(f"  ... and {len(selected_files) - 10} more")
        if not selected_files:
            print("ERROR: file_pattern does not match any input .txt files.")
            sys.exit(1)
        return selected_files

    print(f"OK: Found {len(txt_files)} txt files in input/")
    return txt_files

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        choices=["standard", "fast"],
        default="standard",
        help="GraphRAG indexing method. Use standard for LLM extraction; fast is cheaper but may fail on Vietnamese text.",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip provider preflight validation. Useful when validation hangs or burns quota.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration without executing indexing workflows.",
    )
    args = parser.parse_args()

    root = os.path.join(os.path.dirname(__file__), "..")
    root = os.path.abspath(root)

    print("=== Legal GraphRAG Indexing ===\n")

    try:
        check_env()
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "python-dotenv"])
        check_env()

    check_input(root)

    print("\nStarting GraphRAG indexing...")
    print("This will take 15-30 minutes depending on document size.")
    print("Watch the logs below for progress.\n")

    command = [
        sys.executable,
        "-m",
        "graphrag",
        "index",
        "--root",
        root,
        "--method",
        args.method,
    ]
    if args.skip_validation:
        command.append("--skip-validation")
    if args.dry_run:
        command.append("--dry-run")

    result = subprocess.run(command, cwd=root)

    if result.returncode == 0:
        if args.dry_run:
            print("\nDry run complete!")
        else:
            print("\nIndexing complete!")
            print("Run queries with: python scripts/query.py")
    else:
        print("\nIndexing failed. Check the logs above.")
        print("Common fixes:")
        print("  - Wrong API key in .env")
        print("  - Wrong model name in settings.yaml")
        print("  - Check Kilo Code base URL in settings.yaml")

if __name__ == "__main__":
    main()
