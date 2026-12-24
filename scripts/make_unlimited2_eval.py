#!/usr/bin/env python3
"""Generate deterministic, redistribution-safe OCR evaluation PDFs and references.

--pdf copies selected pages of an existing PDF instead, for a short run on a slow device:
    make_unlimited2_eval.py --pdf sample/2504.19874v1.pdf --pages 1-3,7 --out /tmp/pages
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pymupdf as fitz
from score_unlimited2 import pdf_page_texts, unique_page_count


def stable(path):
    with fitz.open(path) as doc:
        doc.xref_set_key(-1, "ID", "null")
        data = doc.tobytes(garbage=4, deflate=True, no_new_id=True)
    path.write_bytes(data)


def page_numbers(spec, count):
    """'1-3,7' as zero-based indexes; every page once and in document order."""
    pages = set()
    for part in spec.split(","):
        first, _, last = part.partition("-")
        pages.update(range(int(first), int(last or first) + 1))
    if not pages or min(pages) < 1 or max(pages) > count:
        raise ValueError(f"Pages {spec!r} are not within 1-{count}")
    return [page - 1 for page in sorted(pages)]


def select_pages(pdf, spec, out):
    with fitz.open(pdf) as doc:
        doc.select(page_numbers(spec or f"1-{len(doc)}", len(doc)))
        target = out / (f"{pdf.stem}-p{spec.replace(',', '_')}.pdf" if spec else pdf.name)
        if target.resolve() == pdf.resolve():
            raise ValueError("--out must not contain the input PDF")
        doc.save(target, garbage=4, deflate=True)
    texts = pdf_page_texts(target)
    print(f"{target}: {len(texts)} pages, {unique_page_count(texts)} unique")


def make_korean_table_pdf(path):
    """Korean tables in an embedded font whose digits are narrower than a full em."""
    # Droid Sans Fallback ships with PyMuPDF under Apache-2.0, which allows embedding.
    # The built-in 'korea-s' of ko-report.pdf spaces every digit like a Hangul syllable.
    font = fitz.Font("korea").buffer
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_font(fontname="ko", fontbuffer=font)

    def text(x, y, value, size=11):
        page.insert_text((x, y), value, fontsize=size, fontname="ko")

    text(60, 80, "2026년 지역별 판매 보고서", 18)
    text(60, 112, "아래 표의 금액 단위는 백만 원이며, 증감률은 전년 대비 값입니다.")
    for y, title, rows in KOREAN_TABLES:
        text(60, y, title, 12)
        width = 475 / len(rows[0])
        for r, row in enumerate(rows):
            for c, cell in enumerate(row):
                rect = fitz.Rect(60 + c * width, y + 12 + r * 26, 60 + (c + 1) * width, y + 38 + r * 26)
                page.draw_rect(rect, width=0.7)
                text(rect.x0 + 8, rect.y1 - 9, cell)
    text(60, 610, "총 판매액은 12,908백만 원으로 지난해보다 7.5% 늘었습니다.")
    doc.subset_fonts()
    doc.save(path)
    doc.close()


KOREAN_TABLES = [
    (150, "표 1. 지역별 판매액", [
        ["지역", "상반기", "하반기", "합계", "증감률"],
        ["서울", "2,345", "2,871", "5,216", "8.4%"],
        ["부산", "1,234", "1,567", "2,801", "12.1%"],
        ["대구", "987", "1,042", "2,029", "-3.6%"],
        ["광주", "654", "708", "1,362", "5.0%"],
        ["제주", "731", "769", "1,500", "10.2%"],
    ]),
    (370, "표 2. 제품별 재고와 단가", [
        ["제품", "재고(개)", "단가(원)", "재고 금액(원)"],
        ["연필", "10,250", "450", "4,612,500"],
        ["공책", "3,408", "1,800", "6,134,400"],
        ["지우개", "7,716", "600", "4,629,600"],
        ["가위", "129", "3,250.50", "419,314.50"],
    ]),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, help="Output folder (default: benchmark_docs/unlimited2; required with --pdf)")
    parser.add_argument("--pdf", type=Path, help="Copy pages of this PDF instead of generating the set")
    parser.add_argument("--pages", help="Pages to copy with --pdf, such as 1-3,7 (default: all)")
    args = parser.parse_args()
    if args.pages and not args.pdf:
        parser.error("--pages needs --pdf")
    if args.pdf and not args.out:
        parser.error("--pdf needs --out: the default folder holds the fixed evaluation set")
    out = args.out or Path("benchmark_docs/unlimited2")
    out.mkdir(parents=True, exist_ok=True)
    if args.pdf:
        select_pages(args.pdf, args.pages, out)
        return
    maker = Path(__file__).with_name("make_sample_pdf.py")
    for name, flags in [
        ("en-mixed", []),
        ("ko-report", ["--korean"]),
        ("scan", ["--scan"]),
    ]:
        subprocess.run(
            [sys.executable, str(maker), str(out / f"{name}.pdf"), *flags], check=True
        )
    make_korean_table_pdf(out / "ko-table.pdf")
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((40, 50), "Two-column reading order", fontsize=20)
    for x, label in [(40, "LEFT"), (315, "RIGHT")]:
        for i in range(8):
            page.insert_textbox(
                fitz.Rect(x, 90 + i * 65, x + 230, 145 + i * 65),
                f"{label} section {i + 1}\nThe reference value is {100 + i}.\nThis paragraph belongs to one column.",
                fontsize=11,
            )
    doc.save(out / "columns.pdf")
    doc.close()
    doc = fitz.open()
    with fitz.open(out / "en-mixed.pdf") as source:
        for i in range(16):
            doc.insert_pdf(source)
            for p in doc.pages(i * 2, i * 2 + 2):
                p.insert_text(
                    (420, 800), f"Physical page {p.number + 1:02d}", fontsize=10
                )
    doc.save(out / "long-32.pdf")
    doc.close()
    manifest = {"dpi": 200, "pages_per_chunk": 8, "documents": []}
    contents = []
    for path in sorted(out.glob("*.pdf")):
        stable(path)
        with fitz.open(path) as pdf:
            texts = [p.get_text("text", sort=False) for p in pdf]
            figures = [len(p.get_image_info()) for p in pdf]
            if path.stem in ("ko-report", "scan"):
                figures = [1]
            if path.stem == "scan":
                with fitz.open(out / "ko-report.pdf") as reference:
                    texts = [reference[0].get_text("text", sort=False)]
            figure_boxes = [
                [
                    [
                        box["bbox"][0] / p.rect.width,
                        box["bbox"][1] / p.rect.height,
                        box["bbox"][2] / p.rect.width,
                        box["bbox"][3] / p.rect.height,
                    ]
                    for box in p.get_image_info()
                ]
                for p in pdf
            ]
            if path.stem == "ko-report":
                figure_boxes = [[[72 / 595, 450 / 842, 400 / 595, 640 / 842]]]
            if path.stem == "scan":
                figure_boxes = None  # Rotated raster ROI needs a separate annotation.
            # The stamp of long-32 is the only change to the repeated en-mixed pages.
            contents += [text.replace("Physical page", "") for text in texts]
            truth = {
                "reference_text": texts,
                "figure_boxes": figure_boxes,
                "expected_figures": figures,
                "reference_origin": "Text inserted by the synthetic generator; scan inherits the clean Korean source.",
                "reading_order_landmarks": (
                    [
                        f"{side} section {i + 1}"
                        for side in ("LEFT", "RIGHT")
                        for i in range(8)
                    ]
                    if path.stem == "columns"
                    else []
                ),
                "table_shapes": [[3, 4]] * (len(pdf) // 2)
                if path.stem in ("en-mixed", "long-32")
                else [[4, 3]]
                if path.stem in ("ko-report", "scan")
                else [[len(rows), len(rows[0])] for _, _, rows in KOREAN_TABLES]
                if path.stem == "ko-table"
                else [],
            }
            (out / f"{path.stem}.truth.json").write_text(
                json.dumps(truth, ensure_ascii=False, indent=2) + "\n"
            )
            manifest["documents"].append(
                {
                    "file": path.name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "pages": len(pdf),
                    "unique_pages": unique_page_count(texts),
                }
            )
    manifest["pages"] = len(contents)
    manifest["unique_pages"] = unique_page_count(contents)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
