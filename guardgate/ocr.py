"""圖片 → 文字。預設用 Tesseract（繁中＋英文），裝了 EasyOCR 也可以切換。"""
from __future__ import annotations

import shutil
import subprocess


def ocr_image(path: str, engine: str = "tesseract", lang: str = "chi_tra+eng") -> str:
    if engine == "easyocr":
        import easyocr
        reader = easyocr.Reader(["ch_tra", "en"], gpu=False)
        return "\n".join(t for _, t, _ in reader.readtext(path))
    if not shutil.which("tesseract"):
        raise RuntimeError("找不到 tesseract，請先安裝（Colab：apt install tesseract-ocr tesseract-ocr-chi-tra）")
    r = subprocess.run(["tesseract", path, "stdout", "-l", lang], capture_output=True, text=True)
    if r.returncode != 0 and "chi_tra" in lang:
        r = subprocess.run(["tesseract", path, "stdout", "-l", "eng"], capture_output=True, text=True)
    return r.stdout.strip()
