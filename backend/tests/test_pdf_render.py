import logging

import pytest

from app.pipeline.pdf import (
    drain_mupdf_warnings,
    extract_embedded_page_markdown,
    probe_pdf,
    render_pdf_pages,
)
from app.pipeline.render import render_document_html, render_markdown_html

from conftest import make_pdf_bytes

# 알 수 없는 CIDFont 서브타입(/CIDFontType5)을 가진 최소 PDF — MuPDF가 텍스트를
# 그릴 때 복구성 "syntax error: unknown cid font type"을 내지만 렌더는 계속된다.
# 실사용자 문서(손상 CJK 폰트)가 페이지당 이 에러를 수십 줄씩 stderr에 쏟던 리프로.
BROKEN_CID_PDF = b"""%PDF-1.4
1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj
3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj
4 0 obj << /Length 40 >> stream
BT /F1 12 Tf 50 100 Td <0001> Tj ET
endstream
endobj
5 0 obj << /Type /Font /Subtype /Type0 /BaseFont /Broken /Encoding /Identity-H /DescendantFonts [6 0 R] >> endobj
6 0 obj << /Type /Font /Subtype /CIDFontType5 /BaseFont /Broken /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /FontDescriptor 7 0 R >> endobj
7 0 obj << /Type /FontDescriptor /FontName /Broken /Flags 4 /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >> endobj
trailer << /Root 1 0 R /Size 8 >>
%%EOF
"""


def _write_pdf(tmp_path, **kw):
    p = tmp_path / "doc.pdf"
    p.write_bytes(make_pdf_bytes(**kw))
    return p


def test_render_pages(tmp_path):
    pdf = _write_pdf(tmp_path, pages=2)
    seen = []
    out = render_pdf_pages(pdf, tmp_path / "pages", dpi=100, max_pages=10,
                           progress_cb=lambda a, b: seen.append((a, b)))
    assert [p.name for p in out] == ["page_0001.png", "page_0002.png"]
    assert all(p.stat().st_size > 0 for p in out)
    assert seen == [(1, 2), (2, 2)]


def test_extract_embedded_text_uses_global_one_based_page_number(tmp_path):
    pdf = _write_pdf(tmp_path, pages=3, with_image=False)

    page2 = extract_embedded_page_markdown(pdf, 2)
    page3 = extract_embedded_page_markdown(pdf, 3)

    assert page2 is not None and "\nSample page 2" in page2
    assert page3 is not None and "\nSample page 3" in page3
    assert "Sample page 1" not in page2
    assert extract_embedded_page_markdown(pdf, 0) is None
    assert extract_embedded_page_markdown(pdf, 4) is None


def test_embedded_text_is_plain_markdown_and_cannot_split_pages(tmp_path):
    """복구 본문은 글자 그대로 렌더되는 **문단**이다 — 원문의 `#`·`---`·`|`·`*`가 제목·
    페이지 구분자·표·강조가 되지 않고, `<PAGE>`는 마커로 세지 않는다.

    예전에는 페이지 전체를 4칸 들여쓴 코드 블록으로 냈다. 코드 블록은 번역 유닛이
    되지 않아(segment._OPENERS에 code_block 없음) 복구 페이지가 한국어 번역본과 번역
    PDF에 영어로 남았다 — 기대값을 문단 + 이스케이프로 바꾼다."""
    import fitz

    from app.translate.segment import split_markdown

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "# source heading\n\n---\n\n<PAGE>\n| a | b |\n* emphasis *\n"
        "![](https://tracker.example/x.png) see \\(x\\) and [2]",
    )
    pdf = tmp_path / "markdown-like.pdf"
    doc.save(str(pdf))
    doc.close()

    recovered = extract_embedded_page_markdown(pdf, 1)

    assert recovered is not None
    assert recovered.startswith("> ℹ️ PDF 내장 텍스트 레이어")
    assert "\n    " not in recovered                 # 들여쓴 코드 블록이 아니다
    assert "\n\n---\n\n" not in recovered          # 페이지 구분자로 해석되지 않는다
    assert "<PAGE>" not in recovered and "⟨PAGE⟩" in recovered

    html = render_markdown_html(recovered, "/f")
    for tag in ("<h1>", "<hr", "<table", "<em>", "<img", "<code>", "math-"):
        assert tag not in html, (tag, html)
    for literal in ("# source heading", "---", "| a | b |", "* emphasis *", "[2]"):
        assert literal in html, (literal, html)

    # 번역 유닛이 된다 (안내 blockquote 외에 본문 문단)
    units = split_markdown(recovered, "\n\n---\n\n")
    assert any(u.kind == "paragraph" and "source heading" in u.src for u in units)


def test_embedded_text_recovery_keeps_two_columns_apart(tmp_path):
    """같은 높이의 좌·우 단 줄이 한 줄로 섞이지 않는다(get_text('text', sort=True)는
    'leftword0 … rightword0 …'처럼 합쳤다) — 왼쪽 단 문단 전체가 오른쪽 단보다 먼저."""
    import fitz

    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((230, 60), "Column Recovery Title", fontsize=14)
    for i in range(3):
        y = 100 + i * 200
        for rect, text in (
            (fitz.Rect(54, y, 293, y + 180), f"LEFT{i} " + "leftword " * 30),
            (fitz.Rect(317, y, 556, y + 180), f"RIGHT{i} " + "rightword " * 30),
        ):
            assert page.insert_textbox(rect, text, fontsize=9) >= 0  # 상자에 다 들어갔다
    pdf = tmp_path / "two-col.pdf"
    doc.save(str(pdf))
    doc.close()

    recovered = extract_embedded_page_markdown(pdf, 1)

    assert recovered is not None
    for line in recovered.splitlines():
        assert not ("leftword" in line and "rightword" in line), line
    order = [recovered.index(m) for m in ("LEFT0", "LEFT1", "LEFT2", "RIGHT0", "RIGHT1", "RIGHT2")]
    assert order == sorted(order)


def test_image_only_page_has_no_embedded_text_fallback(tmp_path):
    import fitz

    doc = fitz.open()
    doc.new_page()
    pdf = tmp_path / "scan.pdf"
    doc.save(str(pdf))
    doc.close()

    assert extract_embedded_page_markdown(pdf, 1) is None


def test_render_progress_cb_예외가_즉시_중단(tmp_path):
    """progress_cb에서 던진 예외는 렌더 루프를 관통한다 — 러너가 콜백에서
    JobCanceled를 던져 렌더 단계 취소를 구현하는 계약의 기반."""
    pdf = _write_pdf(tmp_path, pages=3)
    calls = []

    def cb(done, total):
        calls.append(done)
        raise RuntimeError("취소 시뮬레이션")

    with pytest.raises(RuntimeError, match="취소 시뮬레이션"):
        render_pdf_pages(pdf, tmp_path / "pages", dpi=100, max_pages=10, progress_cb=cb)
    assert calls == [1]  # 첫 페이지 직후 중단 — 나머지는 렌더되지 않음


def test_render_page_failure_replaced_with_blank(tmp_path, monkeypatch, caplog):
    """한 페이지의 get_pixmap 실패는 흰색 페이지로 대체되고 렌더는 계속된다
    — 페이지 수·파일명 정합은 유지 (청크/글로벌 페이지 번호 계약)."""
    import fitz
    from PIL import Image

    pdf = _write_pdf(tmp_path, pages=3)
    orig = fitz.Page.get_pixmap

    def flaky(self, *a, **kw):
        if self.number == 1:  # 2번째 페이지만 실패
            raise RuntimeError("모의 pixmap 실패")
        return orig(self, *a, **kw)

    monkeypatch.setattr(fitz.Page, "get_pixmap", flaky)
    with caplog.at_level(logging.WARNING, logger="app.pipeline.pdf"):
        out = render_pdf_pages(pdf, tmp_path / "pages", dpi=100, max_pages=10)
    assert [p.name for p in out] == ["page_0001.png", "page_0002.png", "page_0003.png"]
    with Image.open(out[1]) as blank, Image.open(out[0]) as good:
        # 전면 흰색 + 정상 페이지와 같은 크기(반올림 오차 허용)
        assert blank.convert("RGB").getextrema() == ((255, 255), (255, 255), (255, 255))
        assert abs(blank.size[0] - good.size[0]) <= 2
        assert abs(blank.size[1] - good.size[1]) <= 2
    assert any("흰색 페이지로 대체" in r.message for r in caplog.records)

    # 로그만으로는 사용자가 알 수 없다 — 병합기가 승계할 수 있게 파일로도 남긴다
    # (merge.IncrementalMerger → job.warnings → quality.state="degraded").
    import json

    from app.pipeline.merge import IncrementalMerger
    from app.pipeline.pdf import RENDER_WARNINGS_NAME

    recorded = json.loads(
        (tmp_path / "pages" / RENDER_WARNINGS_NAME).read_text(encoding="utf-8")
    )
    assert len(recorded) == 1
    assert "1/3페이지 렌더에 실패" in recorded[0] and "(2)" in recorded[0]
    assert IncrementalMerger(tmp_path, "\n\n---\n\n").warnings == recorded


def test_render_success_leaves_no_stale_render_warning(tmp_path, monkeypatch):
    """이전 세대의 경고 파일이 남아 있으면 정상 재렌더가 조용히 'degraded'로 보인다."""
    from app.pipeline.pdf import RENDER_WARNINGS_NAME

    pdf = _write_pdf(tmp_path, pages=2)
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    (pages_dir / RENDER_WARNINGS_NAME).write_text('["옛 경고"]', encoding="utf-8")

    render_pdf_pages(pdf, pages_dir, dpi=100, max_pages=10)
    assert not (pages_dir / RENDER_WARNINGS_NAME).exists()


def test_render_all_pages_failed_raises(tmp_path, monkeypatch):
    """전 페이지 렌더 실패 시에만 잡 오류(ValueError)로 승격된다."""
    import fitz

    pdf = _write_pdf(tmp_path, pages=2)

    def boom(self, *a, **kw):
        raise RuntimeError("모의 pixmap 실패")

    monkeypatch.setattr(fitz.Page, "get_pixmap", boom)
    with pytest.raises(ValueError, match="모든 페이지"):
        render_pdf_pages(pdf, tmp_path / "pages", dpi=100, max_pages=10)


def test_probe_pdf_limits(tmp_path):
    pdf = _write_pdf(tmp_path, pages=3)
    assert probe_pdf(pdf, max_pages=10) == 3
    with pytest.raises(ValueError, match="상한"):
        probe_pdf(pdf, max_pages=2)
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-not really a pdf")
    with pytest.raises(ValueError):
        probe_pdf(bad, max_pages=10)


def test_unopenable_pdf_message_does_not_leak_server_paths(tmp_path, caplog):
    """MuPDF 예외 문자열('Failed to open file …/source.pdf')을 사용자 메시지에 붙이면
    무인증 업로드 한 번으로 DATA_DIR 절대 경로가 400 응답·잡 오류로 새어 나간다."""
    bad = tmp_path / "jobs" / "j_secret" / "source.pdf"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"%PDF-1.4\n garbage only")

    for call in (
        lambda: probe_pdf(bad, max_pages=10),
        lambda: render_pdf_pages(bad, tmp_path / "pages", dpi=72, max_pages=10),
    ):
        with caplog.at_level(logging.WARNING, logger="app.pipeline.pdf"):
            with pytest.raises(ValueError) as excinfo:
                call()
        message = str(excinfo.value)
        assert message.startswith("PDF를 열 수 없습니다")
        assert str(tmp_path) not in message and "source.pdf" not in message
    # 원인은 서버 로그에서 추적할 수 있다
    assert any("PDF 열기 실패" in r.message for r in caplog.records)


def test_corrupt_upload_400_detail_has_no_paths(client, settings):
    r = client.post(
        "/api/jobs",
        files={"file": ("x.pdf", b"%PDF-1.4\n garbage only", "application/pdf")},
    )
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert "PDF를 열 수 없습니다" in detail
    assert str(settings.data_dir) not in detail and "source.pdf" not in detail


def _write_pdf_sized(tmp_path, w_pt, h_pt, name="sized.pdf"):
    """지정한 MediaBox(pt) 크기의 빈 1페이지 PDF."""
    import fitz

    doc = fitz.open()
    doc.new_page(width=w_pt, height=h_pt)
    p = tmp_path / name
    doc.save(str(p))
    doc.close()
    return p


def test_probe_pdf_rejects_oversized_page(tmp_path):
    """PDF 스펙 최대 MediaBox(14400pt) 1페이지는 수 KB 파일로도 기본 200dpi에서
    40000×40000px ≈ RGB 4.8GB를 할당시킨다 — 업로드 검증에서 거부(→ API 400).
    A0(2384×3370pt) 같은 정상 대형 문서는 통과."""
    big = _write_pdf_sized(tmp_path, 14400, 14400, "big.pdf")
    with pytest.raises(ValueError, match="한 변 상한"):
        probe_pdf(big, max_pages=10)
    a0 = _write_pdf_sized(tmp_path, 2384, 3370, "a0.pdf")
    assert probe_pdf(a0, max_pages=10) == 1


def test_render_pixel_cap_downscales_keeping_aspect(tmp_path, monkeypatch, caplog):
    """페이지당 픽셀 상한 초과는 거부가 아니라 비율 유지 축소 + warning 1줄
    — probe를 통과한 정상 문서도 dpi=400에선 걸릴 수 있기 때문."""
    from PIL import Image

    pdf = _write_pdf(tmp_path, pages=1)  # A4 595×842pt
    monkeypatch.setattr("app.pipeline.pdf.MAX_RENDER_PIXELS", 100_000)
    with caplog.at_level(logging.WARNING, logger="app.pipeline.pdf"):
        out = render_pdf_pages(pdf, tmp_path / "pages", dpi=200, max_pages=10)
    with Image.open(out[0]) as im:
        w, h = im.size
    assert w * h <= 100_000 * 1.02          # 상한 이하 (픽스맵 올림 여유 2%)
    assert abs(w / h - 595 / 842) < 0.02    # 가로세로 비 유지
    assert len([r for r in caplog.records if "축소" in r.message]) == 1


def test_normal_a4_unaffected_by_size_caps(tmp_path, caplog):
    """정상 A4 문서는 probe 치수 검사·렌더 픽셀 상한 모두의 영향을 받지 않는다."""
    from PIL import Image

    pdf = _write_pdf(tmp_path, pages=1)
    assert probe_pdf(pdf, max_pages=10) == 1
    with caplog.at_level(logging.WARNING, logger="app.pipeline.pdf"):
        out = render_pdf_pages(pdf, tmp_path / "pages", dpi=200, max_pages=10)
    with Image.open(out[0]) as im:
        w, h = im.size
    # 595×842pt @200dpi 원래 배율 그대로 (595·200/72 ≈ 1653, 842·200/72 ≈ 2339)
    assert abs(w - 595 * 200 / 72) <= 2 and abs(h - 842 * 200 / 72) <= 2
    assert not any("축소" in r.message for r in caplog.records)


def _png_header_only(width: int, height: int) -> bytes:
    """IHDR만 있는 PNG — 디코드 전에 선언 크기만으로 할당을 유도하는 압축 폭탄 헤더."""
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")


def test_pillow_decompression_limit_follows_the_render_cap(tmp_path):
    """앱이 PIL로 여는 이미지는 렌더 상한 이하의 페이지 PNG와 그 크롭뿐이다 — Pillow
    기본값(약 8,950만 px, 2배에서 오류) 대신 렌더 상한에 맞춘 값으로 거대한 선언
    크기·crop 좌표를 할당 전에 끊는다."""
    from PIL import Image

    from app.pipeline.pdf import MAX_RENDER_PIXELS, PIL_MAX_IMAGE_PIXELS

    assert Image.MAX_IMAGE_PIXELS == PIL_MAX_IMAGE_PIXELS
    assert MAX_RENDER_PIXELS < PIL_MAX_IMAGE_PIXELS <= MAX_RENDER_PIXELS * 1.1

    bomb = tmp_path / "bomb.png"
    # 1.21억 px 선언 — Pillow 기본값(오류 1.79억 px)으로는 경고만 내고 통과하던 크기
    bomb.write_bytes(_png_header_only(11_000, 11_000))
    with pytest.raises(Image.DecompressionBombError):
        Image.open(bomb)

    # 벤더 draw_bounding_boxes처럼 검증 없는 좌표로 crop해도 할당 전에 막힌다
    # (1.44억 px — 기본값이면 경고 뒤 432MB를 할당했다)
    page = Image.new("RGB", (100, 140), "white")
    with pytest.raises(Image.DecompressionBombError):
        page.crop((0, 0, 12_000, 12_000))


def test_capped_render_still_opens_without_bomb_warning(tmp_path):
    """렌더 상한까지 축소된 대형 페이지(A0@300dpi)도 Pillow 경고 없이 열린다 —
    축소 반올림으로 상한을 수천 px 넘는 것까지 여유에 들어온다."""
    import warnings

    from PIL import Image

    from app.pipeline.pdf import MAX_RENDER_PIXELS

    a0 = _write_pdf_sized(tmp_path, 2384, 3370, "a0.pdf")
    out = render_pdf_pages(a0, tmp_path / "pages", dpi=300, max_pages=10)
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(out[0]) as im:
            w, h = im.size
            im.crop((0, 0, w, h)).close()
    assert w * h >= MAX_RENDER_PIXELS * 0.99


def _write_broken_cid_pdf(tmp_path):
    """손상 CID 폰트 PDF 픽스처 — pymupdf로 1회 재저장해 xref를 정규화한다
    (리페어 잡음 제거, 손상 폰트 객체는 보존 → 남는 경고는 cid 에러뿐)."""
    from app.pipeline.pdf import quiet_fitz

    raw = tmp_path / "raw.pdf"
    raw.write_bytes(BROKEN_CID_PDF)
    fixed = tmp_path / "broken.pdf"
    fitz = quiet_fitz()  # 정규화 중 리페어 메시지도 stderr 대신 버퍼로
    doc = fitz.open(str(raw))
    doc.save(str(fixed))
    doc.close()
    drain_mupdf_warnings("픽스처 정규화")  # 리페어 메시지를 버퍼에서 제거
    return fixed


def test_broken_font_pdf_renders_quietly(tmp_path, capfd, caplog):
    """손상 CID 폰트 PDF: 렌더는 성공하고, MuPDF 에러는 stderr(fd 레벨) 대신
    로거 요약 한 줄로 나간다 — 서버 콘솔 스팸 방지."""
    pdf = _write_broken_cid_pdf(tmp_path)
    capfd.readouterr()  # 픽스처 단계 출력 비우기 — 아래는 본 검증분만 캡처
    with caplog.at_level(logging.INFO, logger="app.pipeline.pdf"):
        assert probe_pdf(pdf, max_pages=10) == 1
        out = render_pdf_pages(pdf, tmp_path / "pages", dpi=100, max_pages=10)
    assert [p.name for p in out] == ["page_0001.png"]
    assert out[0].stat().st_size > 0                      # 렌더 자체는 정상
    captured = capfd.readouterr()
    assert "MuPDF" not in captured.err                    # C 레벨 stderr 무출력
    assert "unknown cid font type" not in captured.err
    summaries = [r.message for r in caplog.records if "MuPDF 복구성 경고" in r.message]
    assert summaries                                      # 요약은 로거로 보존
    assert any("unknown cid font type" in m for m in summaries)


def test_drain_mupdf_warnings_summary(monkeypatch, caplog):
    """버퍼 요약 형식 — 종류별 건수, 상위 3종 + '외 N종', 총 건수."""
    import fitz

    monkeypatch.setattr(
        fitz.TOOLS, "mupdf_warnings",
        lambda reset=True: "cid err\ncid err\ncid err\nbogus ascent\nrepairing\nother",
    )
    with caplog.at_level(logging.INFO, logger="app.pipeline.pdf"):
        drain_mupdf_warnings("테스트")
    assert len(caplog.records) == 1
    msg = caplog.records[0].message
    assert "6건" in msg and "테스트" in msg
    assert "cid err (x3)" in msg
    assert "외 1종" in msg                                # 4종 중 상위 3종만 나열


def test_drain_mupdf_warnings_empty_is_silent(caplog):
    """버퍼가 비었으면 로그도 없다 (정상 PDF에서 소음 없음)."""
    drain_mupdf_warnings("사전 비우기")  # 이전 테스트 잔여 버퍼 제거
    with caplog.at_level(logging.INFO, logger="app.pipeline.pdf"):
        drain_mupdf_warnings("빈 버퍼")
    assert not caplog.records


def test_markdown_html_rewrite_and_escape():
    md = '# 제목\n\n![](images/p0001_0.jpg)\n\n| a | b |\n| --- | --- |\n| 1 | 2 |\n\n<script>alert(1)</script>'
    html = render_markdown_html(md, "/api/jobs/j_x/files")
    assert 'src="/api/jobs/j_x/files/images/p0001_0.jpg"' in html
    assert "<table>" in html
    assert "<script>" not in html  # raw HTML은 이스케이프
    assert "&lt;script&gt;" in html


def test_dollar_math_renders_for_sidecar_engines():
    """OvisOCR2/PaddleOCR-VL는 수식을 $..$/$$..$$로 낸다 — 렌더러가 통화로 오인해
    이스케이프하며 수식이 깨진 텍스트로 나오던 것(2026-07-21) 방지."""
    import re

    # 인라인 $..$ (LaTeX스러운 내용) → math-inline 스팬
    h = render_markdown_html(r"값은 $\tau^{2}$ 이고 $\sigma = \sqrt{x}$ 이다", "/b")
    assert h.count('class="math-inline"') == 2
    assert "\\tau^{2}" in h and "\\sigma" in h
    assert "$" not in re.sub(r"<[^>]+>", "", h)  # 본문에 raw $ 잔존 없음
    # 디스플레이 $$..$$ → math-display
    h2 = render_markdown_html(r"$$E = mc^2$$", "/b")
    assert 'class="math-display"' in h2 and "E = mc^2" in h2
    # 위첨자 별표 $^{*}$가 <em>으로 깨지지 않는다
    h3 = render_markdown_html(r"각주 $^{*}$ 표시", "/b")
    assert 'class="math-inline"' in h3 and "<em>" not in h3


def test_dollar_single_variable_is_math():
    """단일 변수 $T$·$x$·$z$도 수식이다(LaTeX 명령이 없어도) — 실 논문 실측."""
    h = render_markdown_html("at most $T$ steps with seed $z$ and $x$", "/b")
    assert h.count('class="math-inline"') == 3


def test_dollar_currency_not_mathified():
    """통화($5/$10, 뒤에 한글·영문 단위 포함)는 수식이 아니다 — 숫자로 시작하면 통화."""
    for md in ["가격은 $5 그리고 $10 입니다.", "비용 $5 만원", "cost $5 million total",
               "I have $5 and it costs $10"]:
        h = render_markdown_html(md, "/b")
        assert "math-inline" not in h, md
        assert "$5" in h


def test_backslash_math_still_works_no_regression():
    """Unlimited의 \\(..\\)/\\[..\\] 경로는 그대로 렌더돼야 한다(무회귀)."""
    h = render_markdown_html(r"질량 \( E = mc^{2} \) 과 \[ x^2 + y^2 \] 이다", "/b")
    assert 'class="math-inline"' in h and 'class="math-display"' in h


def test_dollar_inside_code_preserved():
    """인라인 코드/코드펜스 안의 $는 수식으로 해석하지 않는다."""
    h = render_markdown_html("변수 `$5` 는 코드", "/b")
    assert "$5" in h and "math-inline" not in h


def test_html_table_with_attributes_restored():
    """OvisOCR2가 <table border="1">처럼 속성을 붙여도 표가 렌더돼야 한다.
    여는 태그가 통째로 이스케이프돼 표가 깨지던 회귀(2026-07-21) 방지."""
    md = '<table border="1"><tr><td>Mode</td><td>size</td></tr><tr><td>gundam</td><td>1024</td></tr></table>'
    html = render_markdown_html(md, "/b")
    assert "<table>" in html           # 여는 태그 복원 (속성은 제거)
    assert "&lt;table" not in html      # 이스케이프된 여는 태그가 남지 않음
    assert "<td>Mode</td>" in html
    assert "border" not in html         # 임의 속성은 버려짐


def test_html_table_colspan_preserved_attrs_dropped():
    md = '<table><tr><td colspan="2" class="x">merged</td></tr></table>'
    html = render_markdown_html(md, "/b")
    assert '<td colspan="2">merged</td>' in html  # colspan 유지
    assert "class" not in html                     # 그 외 속성 제거


def test_html_table_attribute_xss_stripped():
    md = '<table onclick="alert(1)"><tr onmouseover="x"><td style="a">safe</td></tr></table>'
    html = render_markdown_html(md, "/b")
    assert "<table>" in html
    assert "onclick" not in html and "onmouseover" not in html and "alert" not in html
    assert "<td>safe</td>" in html


def test_tag_name_prefix_not_collapsed_to_table_tag():
    """`<threshold>`/`<trace>` 등 접두가 th/tr인 본문 플레이스홀더가 표 태그로 붕괴돼
    가운데 텍스트가 삭제되던 회귀(2026-07-21) 방지 — 태그명 뒤 경계 강제."""
    import re

    for raw, kept in [
        ("<threshold> 값을 넘으면", "threshold"),
        ("<trace> 로깅", "trace"),
        ("<tableau> 대시보드", "tableau"),
        ("<td-custom>x", "td-custom"),
        ("<theme>y", "theme"),
    ]:
        html = render_markdown_html(raw, "/b")
        body = re.sub(r"<[^>]*>", "", html)
        assert kept in body, f"{raw!r}: '{kept}' 텍스트가 삭제됨 → {body!r}"


def test_data_colspan_not_promoted():
    """data-colspan/x-rowspan 같은 접미 속성이 진짜 colspan으로 오승격되지 않는다."""
    html = render_markdown_html('<table><tr><td data-colspan="9">x</td></tr></table>', "/b")
    assert "<table>" in html
    assert "colspan" not in html  # data-colspan은 유지도 승격도 안 됨(속성 제거)


def test_math_inline_normalized():
    md = "질량은 \\( E = mc^{2} \\) 이고 인용은 \\( [10, 30, 33] \\) 형태다."
    html = render_markdown_html(md, "/b")
    assert '<span class="math-inline">E = mc^{2}</span>' in html
    assert '<span class="math-inline">[10, 30, 33]</span>' in html
    assert "\\(" not in html


def test_math_display_multiline():
    md = "앞 문장.\n\n\\[\nx = \\frac{a}{b}, \\quad y_i^2\n\\]\n\n뒤 문장."
    html = render_markdown_html(md, "/b")
    assert '<div class="math-display">' in html
    assert "x = \\frac{a}{b}, \\quad y_i^2" in html
    # dollarmath가 emphasis/서브스크립트 오염을 막는다 — _, ^ 가 태그로 변하지 않음
    assert "<em>" not in html


def test_unbalanced_display_delimiter_does_not_swallow_paragraphs():
    """짝이 어긋난 여는 `$$`/`\\[`가 다음 델리미터까지의 문단을 통째로 tex로 삼켜
    헤딩·이미지가 화면에서 사라지던 것 방지 — 폭주 범위는 한 문단으로 갇힌다."""
    md = "Eq $$ a=b\n\n## 결과\n\n![](images/p1.jpg)\n\n다음 식 $$ c=d $$ 끝."
    html = render_markdown_html(md, "/b")
    assert "<h2>결과</h2>" in html and "<img" in html

    md2 = "앞 \\[ a=b\n\n## 소제목\n\n뒤 \\[ c=d \\] 끝."
    html2 = render_markdown_html(md2, "/b")
    assert "<h3>소제목</h3>" in html2 or "<h2>소제목</h2>" in html2


def test_math_untouched_inside_code():
    md = "```\n\\( raw \\) 코드\n```\n\n그리고 `\\( inline \\)` 코드 스팬."
    html = render_markdown_html(md, "/b")
    assert "math-inline" not in html
    assert "\\( raw \\)" in html


def test_math_xss_escaped():
    html = render_markdown_html("\\( <script>alert(1)</script> \\)", "/b")
    assert "math-inline" in html
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_currency_dollars_not_math():
    html = render_markdown_html("가격은 $5 그리고 $10 입니다.", "/b")
    assert "math-inline" not in html
    assert "$5" in html and "$10" in html


def test_figure_width_injected_from_boxes():
    boxes = {
        "p0001_0.jpg": {"x1": 100, "y1": 0, "x2": 500, "y2": 300, "image_width": 1000, "image_height": 1400},
        "p0002_0.jpg": {"x1": 20, "y1": 0, "x2": 980, "y2": 300, "image_width": 1000, "image_height": 1400},
    }
    md = "![](images/p0001_0.jpg)\n\n![](images/p0002_0.jpg)\n\n![](images/p0009_9.jpg)"
    html = render_markdown_html(md, "/b", figure_boxes=boxes)
    # 40% → 센터링 포함
    assert 'style="width:40.0%;height:auto;display:block;margin-left:auto;margin-right:auto;"' in html
    # 96% → 센터링 없음
    assert 'style="width:96.0%;height:auto;"' in html
    # 메타 없는 이미지는 원래 태그 유지 (폴백)
    assert '<img src="/b/images/p0009_9.jpg" alt="" />' in html


def test_figure_width_fallback_without_boxes():
    md = "![](images/p0001_0.jpg)"
    html = render_markdown_html(md, "/b")
    assert 'style=' not in html
    html2 = render_markdown_html(md, "/b", figure_boxes={"p0001_0.jpg": {"x1": 0}})  # 불완전 메타
    assert 'style=' not in html2


def test_document_html_wraps_pages_in_sections():
    md = "# P1 제목\n\n본문 1\n\n---\n\n본문 2 \\( x^2 \\)\n\n---\n\n본문 3"
    html = render_document_html(md, "/b", page_separator="\n\n---\n\n")
    assert html.count('<section class="doc-page"') == 3
    assert 'data-page="1"' in html and 'data-page="3"' in html
    assert "<hr" not in html  # 구분자가 hr로 렌더되지 않고 섹션 경계로 승격됨
    assert "본문 3" in html
    assert '<span class="math-inline">x^2</span>' in html  # 섹션 내부도 동일 렌더러


def test_document_html_single_page_stays_flat():
    html = render_document_html("한 페이지 문서", "/b", page_separator="\n\n---\n\n")
    assert "<section" not in html
    assert "한 페이지 문서" in html
    assert render_document_html("", "/b") == ""


def test_model_html_tables_restored_safely():
    # Unlimited-OCR 실출력 형태: HTML 표 + 잠재적 악성 태그 혼재
    md = ('<table><tr><td>Mode</td><td colspan="2">base</td></tr></table>\n\n'
          '<img src=x onerror=alert(1)> <table onclick="x"><tr><td>bad</td></tr></table>')
    html = render_markdown_html(md, "/base")
    assert "<table><tr><td>Mode</td>" in html          # 구조 태그 복원
    assert '<td colspan="2">' in html                   # 숫자 속성만 허용
    assert "<img" not in html                           # img 등 다른 태그는 그대로 이스케이프
    assert "onerror" in html and "&lt;img" in html
    assert '<table onclick' not in html                 # 속성 붙은 table은 복원 안 함


def test_page_texts_treat_a_quarantined_page_as_empty(tmp_path):
    """앞서 시간 상한을 넘은 페이지는 기다리지 않고 빈 원문으로 둔다 — 같은 청크의 나머지
    페이지 정합까지 포기하지 않는다. 새로 실패한 페이지만 정합 전체를 끈다(None)."""
    from app.pipeline import pdf_worker
    from app.pipeline.pdf import page_plain_texts

    pdf = _write_pdf(tmp_path, pages=3, with_image=False)
    pdf_worker.quarantine(pdf, 1)
    texts = page_plain_texts(pdf, [0, 1, 2])
    assert texts is not None and texts[1] == ""
    assert "Sample page 1" in texts[0] and "Sample page 3" in texts[2]
    assert page_plain_texts(tmp_path / "missing.pdf", [0]) is None


def test_placeholder_is_marked_before_exposure_even_if_render_is_interrupted(tmp_path, monkeypatch):
    from app.pipeline import artifacts, pdf
    from conftest import make_pdf_bytes

    source = tmp_path / "source.pdf"
    source.write_bytes(make_pdf_bytes(pages=2))
    directory = tmp_path / "pages"

    def fail(*args):
        raise RuntimeError("temporary failure")

    def cancel(number, _total):
        assert number == 1 and artifacts.render_failures(directory) == {1}
        raise InterruptedError

    monkeypatch.setattr(pdf, "render_page_local", fail)
    with pytest.raises(InterruptedError):
        pdf.render_pdf_pages(source, directory, dpi=72, max_pages=2, progress_cb=cancel)
    assert artifacts.render_failures(directory) == {1}
