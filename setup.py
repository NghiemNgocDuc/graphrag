"""
Install dependencies needed for the demo.

Usage:
    python setup.py
"""

from __future__ import annotations

import os
import subprocess
import sys


ROOT = os.path.dirname(os.path.abspath(__file__))


def run(args: list[str]) -> bool:
    print(f"  Running: {' '.join(args)}")
    result = subprocess.run(args)
    if result.returncode != 0:
        print(f"  WARNING: Command failed: {' '.join(args)}")
    return result.returncode == 0


def main() -> None:
    print("=== Legal GraphRAG Setup ===\n")

    print("1. Installing dependencies...")
    if not run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "graphrag",
            "ftfy",
            "litellm",
            "neo4j",
            "python-docx",
            "python-dotenv",
            "pyyaml",
        ]
    ):
        sys.exit(1)

    print("\n2. Verifying GraphRAG install...")
    result = subprocess.run(
        [sys.executable, "-m", "graphrag", "--help"],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        print("  OK: graphrag is installed")
    else:
        print("  ERROR: graphrag install failed. Try: python -m pip install graphrag")
        sys.exit(1)

    print("\n3. Preparing folders...")
    os.makedirs(os.path.join(ROOT, "input"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "output"), exist_ok=True)
    print("  OK: input/ and output/ are present")

    print("\n4. Checking .env file...")
    env_path = os.path.join(ROOT, ".env")
    if not os.path.exists(env_path):
        with open(env_path, "w", encoding="utf-8") as f:
            f.write("GRAPHRAG_API_KEY=your_api_key_here\n")
        print("  ACTION NEEDED: Open .env and add your API key")
    else:
        with open(env_path, encoding="utf-8") as f:
            content = f.read()
        if "your_api_key_here" in content or "paste_your_kilo_code_api_key_here" in content:
            print("  ACTION NEEDED: Open .env and add your API key")
        else:
            print("  OK: API key looks set")

    print("\n=== Setup complete ===")
    print("\nNext steps:")
    print("  1. Place your .docx file in input/")
    print("  2. Run: python scripts/convert_docx.py")
    print("  3. Run: python scripts/run_index.py")
    print("  4. Run: python scripts/query.py")


if __name__ == "__main__":
    main()
