"""
Convert .docx files in input/ to UTF-8 .txt files split by Vietnamese articles.

Usage:
    python scripts/convert_docx.py
"""

from __future__ import annotations

import glob
import os
import re
import subprocess
import sys
import unicodedata


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
INPUT_DIR = os.path.join(ROOT, "input")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def strip_noise(text: str) -> str:
    lines = text.split("\n")
    clean = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            clean.append("")
            continue

        if re.fullmatch(r"\d{1,3}", stripped):
            continue

        if i > 30 and any(
            phrase in stripped
            for phrase in [
                "QUỐC HỘI",
                "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM",
                "Độc lập - Tự do - Hạnh phúc",
            ]
        ):
            continue

        clean.append(stripped)
    return "\n".join(clean)


def extract_docx(docx_path: str) -> str:
    try:
        from docx import Document
    except ImportError:
        print("Installing python-docx...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "python-docx"])
        from docx import Document

    doc = Document(docx_path)
    return "\n".join(para.text for para in doc.paragraphs)


def split_by_dieu(text: str) -> list[dict]:
    chuong_pattern = re.compile(r"Chương\s+([IVXLC]+)[^\n]*\n([^\n]+)", re.MULTILINE)
    muc_pattern = re.compile(r"Mục\s+(\d+)[^\n]*\n([^\n]+)", re.MULTILINE)
    dieu_pattern = re.compile(
        r"(Điều\s+(\d+)\.[^\n]*(?:\n(?!Điều\s+\d+\.|Chương\s+[IVXLC]+|Mục\s+\d+).*)*)",
        re.MULTILINE,
    )

    chuong_positions = [
        (m.start(), f"Chương {m.group(1)}: {m.group(2).strip()}")
        for m in chuong_pattern.finditer(text)
    ]
    muc_positions = [
        (m.start(), f"Mục {m.group(1)}: {m.group(2).strip()}")
        for m in muc_pattern.finditer(text)
    ]

    chunks = []
    for m in dieu_pattern.finditer(text):
        pos = m.start()
        noi_dung = m.group(1).strip()
        so_dieu = int(m.group(2))

        chuong_before = [(k, v) for k, v in chuong_positions if k <= pos]
        if chuong_before:
            current_chuong_start, current_chuong = chuong_before[-1]
        else:
            current_chuong_start, current_chuong = -1, "Chương ?"

        muc_before = [
            v for k, v in muc_positions if current_chuong_start <= k <= pos
        ]
        current_muc = muc_before[-1] if muc_before else ""

        breadcrumb = (
            f"{current_chuong} > {current_muc} > Điều {so_dieu}"
            if current_muc
            else f"{current_chuong} > Điều {so_dieu}"
        )

        if len(noi_dung) >= 10:
            chunks.append(
                {
                    "so_dieu": so_dieu,
                    "breadcrumb": breadcrumb,
                    "noi_dung": noi_dung,
                }
            )

    return chunks


def validate_chunks(chunks: list[dict]) -> bool:
    if not chunks:
        print("  ERROR: No Điều chunks found. Check the .docx structure.")
        return False

    dieu_numbers = [c["so_dieu"] for c in chunks]
    print(f"  Found {len(chunks)} Điều articles")
    print(f"  Range: Điều {min(dieu_numbers)} to Điều {max(dieu_numbers)}")

    gaps = []
    for i in range(len(dieu_numbers) - 1):
        gap = dieu_numbers[i + 1] - dieu_numbers[i]
        if gap > 2:
            gaps.append((dieu_numbers[i], dieu_numbers[i + 1]))

    if gaps:
        print("  WARNING: Gaps detected, articles may be missing:")
        for a, b in gaps:
            print(f"    Điều {a} -> Điều {b}")
    else:
        print("  OK: No large gaps in article numbering")

    short = [c for c in chunks if len(c["noi_dung"]) < 30]
    if short:
        print(f"  WARNING: {len(short)} articles have very short content")

    return True


def save_chunks(chunks: list[dict], law_id: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for chunk in chunks:
        filename = f"{law_id}_dieu_{chunk['so_dieu']:03d}.txt"
        filepath = os.path.join(out_dir, filename)
        content = f"[{chunk['breadcrumb']}]\n\n{chunk['noi_dung']}"
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
    print(f"  Saved {len(chunks)} txt files to {out_dir}/")


def main() -> None:
    os.makedirs(INPUT_DIR, exist_ok=True)
    docx_files = glob.glob(os.path.join(INPUT_DIR, "*.docx"))

    if not docx_files:
        print("ERROR: No .docx files found in input/.")
        print("Place your .docx file in input/ and run this script again.")
        return

    for docx_path in docx_files:
        filename = os.path.basename(docx_path)
        law_id = os.path.splitext(filename)[0].replace(" ", "_")
        print(f"\nProcessing: {filename}")

        raw = extract_docx(docx_path)
        text = strip_noise(normalize_unicode(raw))
        chunks = split_by_dieu(text)

        if validate_chunks(chunks):
            save_chunks(chunks, law_id, INPUT_DIR)
            print(f"  DONE: {law_id}")
        else:
            print(f"  FAILED: {law_id}. Fix the issues above and retry.")

    print("\nConversion complete. Run: python scripts/run_index.py")


if __name__ == "__main__":
    main()
