"""번역 PDF 내보내기 테스트 — pipeline/pdf_export.py + GET /api/jobs/{id}/pdf.

e2e는 FakeEngine 잡 위에 번역 아티팩트(layout.ko.json·result.ko.md·state.json)를
계약대로 심어 검증하고(test_api_translate.py의 페이크 관례), 리댁션 기하학처럼
좌표가 중요한 검증은 소스 PDF와 레이아웃을 직접 만드는 유닛 테스트로 고정한다.
"""

import io
import json
import os
from pathlib import Path

import pytest
from conftest import make_pdf_bytes, wait_done

from app.pipeline.pdf_export import (
    PDF_EXPORT_FORMAT_VERSION,
    PdfExportError,
    _PORTABLE_SYMBOL_FALLBACKS,
    _free_growth_rect,
    _metrics_font,
    _plain_text,
    _portable_text_for_font,
    _resolve_font,
    build_dual_pdf,
    build_translated_pdf,
)

KO_TEXT = "한국어 번역 텍스트 블록입니다"


# ── 헬퍼 ──────────────────────────────────────────────────────────────────
def _make_done_job(client, pages: int = 2) -> str:
    r = client.post(
        "/api/jobs",
        files={"file": ("sample.pdf", io.BytesIO(make_pdf_bytes(pages=pages)),
                        "application/pdf")},
        data={"mode": "multi"},
    )
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    wait_done(client, job_id)
    return job_id


def _job_dir(client, job_id: str) -> Path:
    return client.app.state.store.get(job_id).dir


def _add_translation(job_dir: Path, lang: str = "ko") -> None:
    """FakeEngine이 만든 layout.json을 복제해 text 블록만 한국어로 바꾼 번역
    아티팩트를 심는다. title 블록은 원문 유지 → '변경 없음' 경로도 함께 검증."""
    pages = json.loads((job_dir / "layout.json").read_text(encoding="utf-8"))
    for page in pages:
        for block in page.get("blocks", []):
            if block.get("type") == "text":
                block["content"] = f"{KO_TEXT} (p{page['page']})"
    (job_dir / f"layout.{lang}.json").write_text(
        json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    (job_dir / f"result.{lang}.md").write_text(
        f"# 번역본\n\n{KO_TEXT}\n", encoding="utf-8")
    tdir = job_dir / "translations" / lang
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "state.json").write_text(
        json.dumps({"lang": lang, "status": "done"}), encoding="utf-8")


def _pdf_text(data: bytes) -> str:
    import fitz

    with fitz.open(stream=data, filetype="pdf") as doc:
        # 일부 폰트는 공백을 NBSP(U+00A0)로 추출한다 — 비교 전에 정규화
        return "\n".join(page.get_text() for page in doc).replace("\xa0", " ")


# ── API 계약 ──────────────────────────────────────────────────────────────
def test_pdf_export_e2e(client):
    job_id = _make_done_job(client, pages=2)
    _add_translation(_job_dir(client, job_id))

    r = client.get(f"/api/jobs/{job_id}/pdf")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert "sample.ko.pdf" in r.headers.get("content-disposition", "")
    assert r.content.startswith(b"%PDF")
    assert int(r.headers["x-uocr-pdf-replaced"]) >= 1
    assert int(r.headers["x-uocr-pdf-preserved"]) >= 0
    assert int(r.headers["x-uocr-pdf-warnings"]) >= 0
    assert int(r.headers["x-uocr-pdf-specialist-preserved"]) >= 0

    import fitz

    with fitz.open(stream=r.content, filetype="pdf") as doc:
        assert doc.page_count == 2
    text = _pdf_text(r.content)
    assert KO_TEXT in text          # 번역 블록 삽입됨
    # 캐시 파일 생성
    assert (_job_dir(client, job_id) / "export.ko.pdf").is_file()
    report_path = _job_dir(client, job_id) / "export.ko.report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["format_version"] == PDF_EXPORT_FORMAT_VERSION

    # 조판 규칙 버전이 오래된 캐시는 입력 mtime이 그대로여도 재생성한다.
    report["format_version"] = PDF_EXPORT_FORMAT_VERSION - 1
    report_path.write_text(json.dumps(report), encoding="utf-8")
    refreshed = client.get(f"/api/jobs/{job_id}/pdf")
    assert refreshed.status_code == 200
    refreshed_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert refreshed_report["format_version"] == PDF_EXPORT_FORMAT_VERSION

    # 같은 PDF를 기준면으로 쓰는 한국어 HTML/리더 페이지도 생성된다.
    page = client.get(f"/api/jobs/{job_id}/page/1?lang=ko")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("image/png")
    document = client.get(f"/api/jobs/{job_id}/document.html?lang=ko")
    assert document.status_code == 200
    assert "data:image/png;base64," in document.text
    assert "facsimile-text-block" in document.text
    assert (_job_dir(client, job_id) / "rendered" / "ko" / ".source.json").is_file()

    # UI가 쓰는 대조형은 한 장마다 좌측 원문·우측 한국어를 벡터로 붙인다.
    dual = client.get(f"/api/jobs/{job_id}/pdf?view=dual")
    assert dual.status_code == 200
    assert dual.headers["content-type"] == "application/pdf"
    assert (_job_dir(client, job_id) / "export.ko.dual.pdf").is_file()
    with fitz.open(stream=r.content, filetype="pdf") as single_doc, \
            fitz.open(stream=dual.content, filetype="pdf") as dual_doc:
        assert dual_doc.page_count == single_doc.page_count
        page = dual_doc[0]
        assert page.rect.width == pytest.approx(single_doc[0].rect.width * 2)
        assert page.rect.height == pytest.approx(single_doc[0].rect.height)
        page_text = page.get_text().replace("\xa0", " ")
        assert "Sample page 1" in page_text
        assert KO_TEXT in page_text
        center = single_doc[0].rect.width
        assert any(
            drawing["rect"].x0 == pytest.approx(center)
            and drawing["rect"].x1 == pytest.approx(center)
            and drawing["rect"].height == pytest.approx(page.rect.height)
            and drawing["width"] == pytest.approx(1)
            for drawing in page.get_drawings()
        )


def test_pdf_409_before_done(client):
    job_id = _make_done_job(client)
    job = client.app.state.store.get(job_id)
    job.status = "running"  # 결정적 재현 (test_api_translate 관례)
    try:
        assert client.get(f"/api/jobs/{job_id}/pdf").status_code == 409
    finally:
        job.status = "done"


def test_pdf_404_without_translation(client):
    job_id = _make_done_job(client)
    r = client.get(f"/api/jobs/{job_id}/pdf")
    assert r.status_code == 404
    assert "번역" in r.json()["detail"]


def test_pdf_400_bad_lang(client):
    job_id = _make_done_job(client)
    assert client.get(f"/api/jobs/{job_id}/pdf?lang=jp").status_code == 400


def test_pdf_400_bad_view(client):
    job_id = _make_done_job(client)
    assert client.get(f"/api/jobs/{job_id}/pdf?view=stacked").status_code == 400


def test_pdf_409_without_layout(client):
    job_id = _make_done_job(client)
    job_dir = _job_dir(client, job_id)
    _add_translation(job_dir)
    (job_dir / "layout.ko.json").unlink()
    r = client.get(f"/api/jobs/{job_id}/pdf")
    assert r.status_code == 409
    assert "HTML" in r.json()["detail"]


def test_pdf_cache_and_rebuild(client):
    job_id = _make_done_job(client)
    job_dir = _job_dir(client, job_id)
    _add_translation(job_dir)

    assert client.get(f"/api/jobs/{job_id}/pdf").status_code == 200
    out = job_dir / "export.ko.pdf"
    first = out.stat().st_mtime_ns

    assert client.get(f"/api/jobs/{job_id}/pdf?view=dual").status_code == 200
    dual = job_dir / "export.ko.dual.pdf"
    dual_first = dual.stat().st_mtime_ns

    assert client.get(f"/api/jobs/{job_id}/pdf").status_code == 200
    assert out.stat().st_mtime_ns == first  # 캐시 히트 — 재생성 없음
    assert client.get(f"/api/jobs/{job_id}/pdf?view=dual").status_code == 200
    assert dual.stat().st_mtime_ns == dual_first

    # 번역 레이아웃이 갱신되면(더 새로운 mtime) 재생성
    newer = out.stat().st_mtime + 5
    os.utime(job_dir / "layout.ko.json", (newer, newer))
    assert client.get(f"/api/jobs/{job_id}/pdf").status_code == 200
    assert out.stat().st_mtime_ns != first
    assert client.get(f"/api/jobs/{job_id}/pdf?view=dual").status_code == 200
    assert dual.stat().st_mtime_ns != dual_first


def test_unknown_job_404(client):
    assert client.get("/api/jobs/j_missing000000/pdf").status_code == 404


# ── 빌더 유닛 (좌표를 직접 통제) ──────────────────────────────────────────
def _unit_job(tmp_path: Path, *, rotate: int = 0, block_type: str = "text",
              src_text: str = "Original English sentence", with_graphic: bool = False) -> Path:
    """source.pdf의 실제 글리프 위치와 레이아웃 bbox를 일치시킨 잡 디렉토리."""
    import fitz

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    if rotate:
        # 회전 페이지의 원문은 **화면에서 똑바로** 읽히게 넣는다. OCR은 렌더된 화면을
        # 보고 bbox를 내므로, 표시 공간 bbox [100,100,900,300] 자리에 가로 글자가
        # 있어야 현실적인 픽스처다(회전 전에 넣은 글자는 화면에서 세로쓰기가 된다).
        page.set_rotation(rotate)
        width, height = page.rect.width, page.rect.height
        shown = fitz.Rect(
            width * 100 / 999 + 0.5, height * 100 / 999 + 0.5,
            width * 900 / 999, height * 300 / 999,
        )
        inner = shown * page.derotation_matrix
        inner.normalize()
        page.insert_textbox(inner, src_text, fontsize=12, rotate=rotate)
    else:
        # bbox [100,100,900,300] (0–999) ↔ 표시 공간 (59.5,84.2)–(535.5,252.6)pt
        page.insert_textbox(fitz.Rect(60, 85, 535, 250), src_text, fontsize=12)
    if with_graphic:
        # 번역 대상 bbox 안에 완전히 포함된 벡터 도형. apply_redactions()의
        # graphics 기본값이면 제거되므로 레이아웃 보존 회귀를 잡아낸다.
        page.draw_rect(fitz.Rect(100, 150, 220, 190), color=(1, 0, 0), width=2)
    doc.save(job_dir / "source.pdf")
    doc.close()

    blocks = [{"type": block_type, "bbox": [100, 100, 900, 300],
               "content": src_text, "fs": 2.0}]
    orig = [{"page": 1, "width": 1000, "height": 1414, "blocks": blocks}]
    trans = json.loads(json.dumps(orig))
    trans[0]["blocks"][0]["content"] = KO_TEXT
    (job_dir / "layout.json").write_text(json.dumps(orig), encoding="utf-8")
    (job_dir / "layout.ko.json").write_text(
        json.dumps(trans, ensure_ascii=False), encoding="utf-8")
    return job_dir


def test_build_replaces_and_redacts(tmp_path):
    job_dir = _unit_job(tmp_path)
    result = build_translated_pdf(job_dir, "ko")
    assert result.replaced == 1 and not result.warnings
    text = _pdf_text(result.path.read_bytes())
    assert KO_TEXT in text
    assert "Original English sentence" not in text  # 리댁션으로 원문 제거


# Unlimited-OCR-2는 쪽을 넘어가는 문단의 앞·뒤 조각을 cross_text·append_text로, 표 아래 제목을
# other로 낸다(sample/2504.19874v1.pdf 실측: 25쪽에 6·4·2개). 셋 다 글이라 번역본에 들어가야 한다.
@pytest.mark.parametrize("block_type", ["cross_text", "append_text", "other"])
def test_build_replaces_the_text_blocks_of_the_current_model(tmp_path, block_type):
    result = build_translated_pdf(_unit_job(tmp_path, block_type=block_type), "ko")
    assert (result.replaced, result.kept, result.warnings) == (1, 0, [])
    text = _pdf_text(result.path.read_bytes())
    assert KO_TEXT in text
    assert "Original English sentence" not in text


@pytest.mark.parametrize("block_type", ["list", "other"])
def test_build_does_not_count_an_empty_container_as_kept_text(tmp_path, block_type):
    """목록 항목을 감싼 빈 블록에는 남길 원문이 없다 — '번역문이 원문과 같음'으로 세지 않는다."""
    job_dir = _unit_job(tmp_path)
    for name in ("layout.json", "layout.ko.json"):
        pages = json.loads((job_dir / name).read_text(encoding="utf-8"))
        pages[0]["blocks"].insert(0, {"type": block_type, "bbox": [90, 90, 910, 310], "content": ""})
        (job_dir / name).write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    result = build_translated_pdf(job_dir, "ko")
    assert (result.replaced, result.kept, result.kept_reasons) == (1, 0, {})


def test_build_reports_a_translated_block_of_an_unknown_type(tmp_path):
    """모르는 종류의 블록은 원문을 두되 조용히 넘기지 않는다 — 사유와 쪽이 리포트에 남는다."""
    result = build_translated_pdf(_unit_job(tmp_path, block_type="brand_new"), "ko")
    assert result.replaced == 0
    assert result.kept_reasons == {"preserve_type:brand_new": 1}
    assert result.kept_pages == {1: 1}
    assert len(result.warnings) == 1 and "brand_new" in result.warnings[0]
    assert "Original English sentence" in _pdf_text(result.path.read_bytes())


def test_build_keeps_a_translated_page_number_without_a_warning(tmp_path):
    """'Page 1 of 32' 같은 쪽 번호는 머리글·바닥글처럼 원문을 둔다 — 쪽마다 경고하지 않는다."""
    job_dir = _unit_job(tmp_path, block_type="page_number", src_text="Page 1 of 32")
    result = build_translated_pdf(job_dir, "ko")
    assert (result.replaced, result.kept_reasons, result.warnings) == (
        0, {"preserve_type:page_number": 1}, [],
    )


def test_build_does_not_report_an_untranslated_block_of_an_unknown_type(tmp_path):
    """번역하지 않은 블록(인식 불가 줄·그림)은 번역이 사라진 것이 아니다."""
    job_dir = _unit_job(tmp_path, block_type="unreadable")
    (job_dir / "layout.ko.json").write_bytes((job_dir / "layout.json").read_bytes())
    result = build_translated_pdf(job_dir, "ko")
    assert (result.replaced, result.kept, result.warnings) == (0, 0, [])


def test_build_dual_pdf_keeps_each_page_as_a_source_translation_pair(tmp_path):
    import fitz

    job_dir = _unit_job(tmp_path)
    translated = build_translated_pdf(job_dir, "ko")
    out = build_dual_pdf(
        job_dir / "source.pdf",
        translated.path,
        job_dir / "export.ko.dual.pdf",
    )

    with fitz.open(out) as doc:
        page = doc[0]
        assert page.rect.width == pytest.approx(595 * 2)
        assert page.rect.height == pytest.approx(842)
        text = page.get_text().replace("\xa0", " ")
        assert "Original English sentence" in text
        assert KO_TEXT in text
        assert any(
            drawing["rect"].x0 == pytest.approx(595)
            and drawing["rect"].height == pytest.approx(842)
            for drawing in page.get_drawings()
        )


def test_build_dual_pdf_rejects_different_page_counts(tmp_path):
    import fitz

    job_dir = _unit_job(tmp_path)
    translated = build_translated_pdf(job_dir, "ko")
    mismatched = tmp_path / "mismatched.pdf"
    with fitz.open(translated.path) as doc:
        doc.new_page()
        doc.save(mismatched)

    with pytest.raises(PdfExportError, match="페이지 수가 일치하지"):
        build_dual_pdf(job_dir / "source.pdf", mismatched, job_dir / "dual.pdf")
    assert not (job_dir / "dual.pdf").exists()


def test_build_preserves_vector_graphics_inside_replaced_block(tmp_path):
    """텍스트 리댁션은 같은 bbox 안의 밑줄·도형·차트 선을 제거하지 않는다."""
    import fitz

    job_dir = _unit_job(tmp_path, with_graphic=True)
    with fitz.open(job_dir / "source.pdf") as source:
        assert len(source[0].get_drawings()) == 1
    result = build_translated_pdf(job_dir, "ko")
    with fitz.open(result.path) as exported:
        assert len(exported[0].get_drawings()) == 1


def test_growth_stops_when_next_column_block_touches_current_bbox():
    """연속 문단(y1 == next.y0)은 확장 공간이 아니다 — 겹침 회귀 방지."""
    import fitz

    page = type("PageStub", (), {
        "rect": fitz.Rect(0, 0, 600, 800),
        "derotation_matrix": fitz.Identity,
    })()
    current = fitz.Rect(50, 100, 280, 200)
    touching = fitz.Rect(50, 200, 280, 310)
    grown = _free_growth_rect(page, current, [touching])
    assert grown == current


def test_같은_폰트_파일은_resource_이름이_달라도_한_번만_파싱된다(tmp_path):
    """캐시 키에 무시되는 fontname을 넣으면 18MB 파일이 최대 네 번 상주한다.

    한 번의 내보내기가 같은 파일을 uocr-serif·uocr-sans·uocr-table·uocr-serif-2로
    참조하므로 키를 정규화하지 않으면 파싱과 상주 비용이 그대로 곱해진다.
    """
    fontfile, _fontname = _resolve_font("")
    if not fontfile:
        pytest.skip("파일 한글 폰트가 없는 환경")
    _metrics_font.cache_clear()

    first = _metrics_font(fontfile, "uocr-serif")
    assert _metrics_font(fontfile, "uocr-sans") is first
    assert _metrics_font(fontfile, "uocr-table-2") is first
    # 내장 CJK는 fontname이 실제로 폰트를 결정하므로 별개로 캐시된다.
    assert _metrics_font(None, "korea") is not first
    assert _metrics_font.cache_info().currsize == 2


def test_폰트_파일을_같은_경로에_덮어쓰면_측정_캐시가_무효화된다(tmp_path):
    """PDF_EXPORT_FONT 인플레이스 교체가 프로세스 재시작 없이 반영돼야 한다."""
    import os

    source, _fontname = _resolve_font("")
    if not source:
        pytest.skip("파일 한글 폰트가 없는 환경")
    replaced = tmp_path / "deployed.ttf"
    replaced.write_bytes(Path(source).read_bytes())
    _metrics_font.cache_clear()

    before = _metrics_font(str(replaced), "uocr-serif")
    assert _metrics_font(str(replaced), "uocr-serif") is before
    stat = replaced.stat()
    os.utime(replaced, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))

    assert _metrics_font(str(replaced), "uocr-serif") is not before


def test_측정용_폰트를_재사용해도_조판_결과가_같다(tmp_path):
    """계획 함수의 fitz.Font는 블록마다 재파싱하지 않고 캐시를 공유한다."""
    job_dir = _unit_job(tmp_path)
    _metrics_font.cache_clear()
    cold = _pdf_text(build_translated_pdf(job_dir, "ko").path.read_bytes())
    warm = _pdf_text(build_translated_pdf(job_dir, "ko").path.read_bytes())
    assert KO_TEXT in cold
    assert warm == cold


def test_build_skips_unfittable_block_without_redacting_original(tmp_path):
    """번역문이 최소 글자 크기에도 안 들어가면 원문을 지우지 않고 보존한다."""
    job_dir = _unit_job(tmp_path)
    trans = json.loads((job_dir / "layout.ko.json").read_text(encoding="utf-8"))
    trans[0]["blocks"][0]["content"] = "매우 긴 번역문 " * 20_000
    (job_dir / "layout.ko.json").write_text(
        json.dumps(trans, ensure_ascii=False), encoding="utf-8")

    result = build_translated_pdf(job_dir, "ko")
    assert result.replaced == 0 and result.kept >= 1
    assert any("원문 보존" in warning for warning in result.warnings)
    assert "Original English sentence" in _pdf_text(result.path.read_bytes())


def test_build_rejects_misaligned_translation_layout_before_redaction(tmp_path):
    """content 이외의 구조가 달라지면 잘못된 사각형을 리댁션하지 않고 중단한다."""
    job_dir = _unit_job(tmp_path)
    trans = json.loads((job_dir / "layout.ko.json").read_text(encoding="utf-8"))
    trans[0]["blocks"][0]["bbox"] = [0, 0, 999, 999]
    (job_dir / "layout.ko.json").write_text(
        json.dumps(trans, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(PdfExportError, match="블록이 일치하지 않습니다"):
        build_translated_pdf(job_dir, "ko")
    assert not (job_dir / "export.ko.pdf").exists()


def test_build_uses_source_font_metrics_without_layout_view(tmp_path, monkeypatch):
    """사용자가 레이아웃 탭을 먼저 열지 않아도 원본 12pt 실측값을 PDF에 쓴다."""
    import fitz

    job_dir = _unit_job(tmp_path)
    for name in ("layout.json", "layout.ko.json"):
        pages = json.loads((job_dir / name).read_text(encoding="utf-8"))
        pages[0]["blocks"][0].pop("fs", None)
        (job_dir / name).write_text(
            json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    # 실측 백필이 없다면 0.1cqw → 최소 4pt로 떨어지는 확실한 대조군.
    monkeypatch.setattr("app.pipeline.pdf_export.estimate_font_size_cqw", lambda *_: 0.1)

    result = build_translated_pdf(job_dir, "ko")
    with fitz.open(result.path) as exported:
        spans = [
            span
            for block in exported[0].get_text("dict")["blocks"]
            for line in block.get("lines", [])
            for span in line.get("spans", [])
            if "한국어" in span.get("text", "")
        ]
    assert spans and spans[0]["size"] > 8, spans


def test_build_rotated_page(tmp_path):
    import fitz

    job_dir = _unit_job(tmp_path, rotate=90)
    result = build_translated_pdf(job_dir, "ko")
    assert result.replaced == 1
    exported_text = _pdf_text(result.path.read_bytes())
    assert KO_TEXT in exported_text
    # 회전 페이지에서도 원문 글리프가 남으면 번역문과 겹쳐 찍힌다.
    assert "Original English sentence" not in exported_text
    dual = build_dual_pdf(job_dir / "source.pdf", result.path, job_dir / "dual.pdf")
    with fitz.open(job_dir / "source.pdf") as source, fitz.open(dual) as exported:
        page = exported[0]
        assert page.rect.width == pytest.approx(source[0].rect.width * 2)
        assert page.rect.height == pytest.approx(source[0].rect.height)
        assert "Original English sentence" in page.get_text()
        # PyMuPDF can expose CJK word separators as NBSP after show_pdf_page().
        # Normalize them before checking semantic text preservation.
        assert KO_TEXT in page.get_text().replace("\xa0", " ")


def test_build_keeps_unreplaceable_types(tmp_path):
    job_dir = _unit_job(tmp_path, block_type="equation")
    result = build_translated_pdf(job_dir, "ko")
    assert result.replaced == 0
    text = _pdf_text(result.path.read_bytes())
    assert "Original English sentence" in text  # 수식 블록은 원본 유지
    assert KO_TEXT not in text


def test_build_preserves_reference_entry_and_url(tmp_path):
    job_dir = _unit_job(
        tmp_path,
        block_type="ref_text",
        src_text="[1] Author, Original Paper Title, https://example.test/paper.",
    )
    translated = json.loads((job_dir / "layout.ko.json").read_text(encoding="utf-8"))
    translated[0]["blocks"][0]["content"] = (
        "[1] Author, 번역된 논문 제목, https://example.test/paper."
    )
    (job_dir / "layout.ko.json").write_text(
        json.dumps(translated, ensure_ascii=False), encoding="utf-8",
    )

    result = build_translated_pdf(job_dir, "ko")
    text = _pdf_text(result.path.read_bytes())
    assert result.replaced == 0
    assert result.specialist_kept["reference"] == 1
    assert "https://example.test/paper." in text
    assert "Original Paper Title" in text
    assert "번역된 논문 제목" not in text


def test_참고문헌_중복scheme_url은_미세교정으로_한번만_남는다(tmp_path):
    """보존 대상 ref_text에서도 allowlist된 조판 오류(`https://https://`)만 고친다.

    `_microfix_plan` 경로는 원문 한 행 안의 더 짧은 치환만 허용하므로 서지
    항목의 다른 글리프는 그대로 남아야 한다. 겹친 링크 annotation의 URI도 같은
    정상 주소로 맞춘다 — 교정 행 위의 링크도 리댁션 뒤 다시 달린다(링크 보존).
    """
    import fitz

    job_dir = tmp_path / "microfix-job"
    job_dir.mkdir()
    doubled = "https://https://"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((60, 100), "[1] Author, Paper Title,", fontsize=9)
    # 중복 scheme만 별도 span이 되도록 다른 위치·폰트로 기록한다.
    page.insert_text((60, 114), doubled, fontsize=9, fontname="cour")
    for link_rect in (fitz.Rect(58, 104, 160, 118), fitz.Rect(58, 150, 160, 164)):
        # 첫 annotation은 교정 행 위라 리댁션이 걷어냈다가 다시 달리고, 다음 행으로
        # 이어진 같은 URI의 링크는 그대로 남는다 — 둘 다 같은 정상 주소로 맞춰야 한다.
        page.insert_link({
            "kind": fitz.LINK_URI,
            "from": link_rect,
            "uri": f"{doubled}example.test/paper",
        })
    doc.save(job_dir / "source.pdf")
    doc.close()

    content = f"[1] Author, Paper Title, {doubled}example.test/paper"
    original = [{"page": 1, "width": 595, "height": 842, "blocks": [{
        "type": "ref_text",
        "bbox": [round(58 / 595 * 999), round(88 / 842 * 999),
                 round(300 / 595 * 999), round(120 / 842 * 999)],
        "content": content,
        "fs": 9 / 595 * 100,
    }]}]
    translated = json.loads(json.dumps(original))
    (job_dir / "layout.json").write_text(json.dumps(original), encoding="utf-8")
    (job_dir / "layout.ko.json").write_text(
        json.dumps(translated, ensure_ascii=False), encoding="utf-8")

    result = build_translated_pdf(job_dir, "ko")
    text = _pdf_text(result.path.read_bytes())
    with fitz.open(result.path) as exported:
        uris = [link.get("uri") for link in exported[0].get_links()]

    assert result.specialist_kept["reference"] == 1
    assert result.replaced == 1, result.report()
    assert doubled not in text, text
    assert "https://" in text and "Paper Title" in text, text
    assert uris == ["https://example.test/paper"] * 2, uris


def test_참고문헌_Tulu_미세교정은_폰트에_없는_글리프를_찍지_않는다(tmp_path):
    """`T\\"ulu 3:`로 깨진 bib 교정이 serif 폰트에 없는 'ü'를 그대로 찍어 tofu를 만들던 회귀.

    AppleMyungjo처럼 'ü'가 없는 폰트에서는 다른 번역문과 같은 이식성 보정으로
    'Tulu 3:'을 찍고, 글리프가 있는 폰트(Noto CJK)는 'Tülu 3:'을 그대로 찍는다.
    어느 쪽이든 추출 텍스트에 U+0000이 섞이면 안 된다.
    """
    import fitz

    fontfile, _name = _resolve_font("")
    if fontfile is None:
        pytest.skip("파일 기반 한글 폰트가 없다")
    job_dir = tmp_path / "tulu-job"
    job_dir.mkdir()
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((60, 100), "T", fontsize=9, fontname="tiro")
    page.insert_text((65.5, 100), "\\", fontsize=9, fontname="cour")
    page.insert_text((71, 100), '"ulu 3:', fontsize=9, fontname="tiro")
    # 실제 bib처럼 뒤 제목은 다른 글꼴(이탤릭) span이다.
    page.insert_text((100, 100), "Open frontiers", fontsize=9, fontname="tiit")
    doc.save(job_dir / "source.pdf")
    doc.close()

    content = 'T\\"ulu 3: Open frontiers'
    original = [{"page": 1, "width": 595, "height": 842, "blocks": [{
        "type": "ref_text",
        "bbox": [round(58 / 595 * 999), round(88 / 842 * 999),
                 round(300 / 595 * 999), round(104 / 842 * 999)],
        "content": content,
        "fs": 9 / 595 * 100,
    }]}]
    (job_dir / "layout.json").write_text(json.dumps(original), encoding="utf-8")
    (job_dir / "layout.ko.json").write_text(json.dumps(original), encoding="utf-8")

    result = build_translated_pdf(job_dir, "ko", fontfile=fontfile)
    text = _pdf_text(result.path.read_bytes())
    expected = _portable_text_for_font("Tülu 3:", fontfile)
    assert expected in text, text
    assert "\x00" not in text, repr(text)
    assert "Open frontiers" in text, text


def test_build_redaction_includes_source_glyphs_past_ocr_bbox(tmp_path):
    """OCR bbox 밖으로 조금 나온 긴 원문 span 꼬리도 번역문 옆에 남기지 않는다."""
    import fitz

    job_dir = tmp_path / "short-bbox-job"
    job_dir.mkdir()
    original_text = "Original reference URL ending.pdf."
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((60, 100), original_text, fontsize=12)
    doc.save(job_dir / "source.pdf")
    doc.close()

    # 실제 span은 x≈250pt까지 가지만 OCR bbox는 x=210pt에서 끝나는 상황.
    original = [{"page": 1, "width": 595, "height": 842, "blocks": [{
        "type": "text",
        "bbox": [round(60 / 595 * 999), round(84 / 842 * 999),
                 round(210 / 595 * 999), round(104 / 842 * 999)],
        "content": original_text,
        "fs": 12 / 595 * 100,
    }]}]
    translated = json.loads(json.dumps(original))
    translated[0]["blocks"][0]["content"] = "번역 참고문헌"
    (job_dir / "layout.json").write_text(json.dumps(original), encoding="utf-8")
    (job_dir / "layout.ko.json").write_text(
        json.dumps(translated, ensure_ascii=False), encoding="utf-8",
    )

    result = build_translated_pdf(job_dir, "ko")
    text = _pdf_text(result.path.read_bytes())
    assert "번역 참고문헌" in text
    assert "Original" not in text
    assert "ending.pdf." not in text


def test_build_keeps_unchanged_blocks(tmp_path):
    job_dir = _unit_job(tmp_path)
    # 번역본 내용 = 원문 → 아무것도 바꾸지 않아야 한다
    (job_dir / "layout.ko.json").write_text(
        (job_dir / "layout.json").read_text(encoding="utf-8"), encoding="utf-8")
    result = build_translated_pdf(job_dir, "ko")
    assert result.replaced == 0 and result.kept >= 1
    assert "Original English sentence" in _pdf_text(result.path.read_bytes())


def test_build_keeps_unchanged_list_item_blocks(tmp_path):
    """원문 그대로 남은 목록 블록(번역 실패 → 원문 유지)은 다시 조판하지 않는다.

    OCR content의 '- ' 글머리표는 번역문 쪽 정규화에서만 '• '로 바뀐다. 예전에는 그
    차이 때문에 내용이 같은 블록이 '바뀐 블록'으로 교체돼, 실서버 25쪽 논문(MLX 엔진 +
    로컬 MLX 번역)에서 목록 12개가 인라인 수식 대신 평문('1.57/d')으로 다시 찍히고
    원문 분수선만 남았다.
    """
    src_text = "- Bullet item kept in English because its translation failed"
    job_dir = _unit_job(tmp_path, src_text=src_text)
    (job_dir / "layout.ko.json").write_text(
        (job_dir / "layout.json").read_text(encoding="utf-8"), encoding="utf-8")
    result = build_translated_pdf(job_dir, "ko")
    assert result.replaced == 0, result.kept_reasons
    assert result.kept_reasons == {"unchanged": 1}
    assert "Bullet item kept in English" in _pdf_text(result.path.read_bytes())


def test_build_missing_inputs(tmp_path):
    job_dir = _unit_job(tmp_path)
    (job_dir / "layout.ko.json").unlink()
    with pytest.raises(PdfExportError):
        build_translated_pdf(job_dir, "ko")


def test_plain_text_strips_markup():
    assert _plain_text("<b>굵게</b>  두  칸") == "굵게 두 칸"
    assert _plain_text("줄1\n\n<i>줄2</i>") == "줄1\n줄2"
    assert _plain_text(r"가격은 \( E = mc^{2} \) 이다") == "가격은 E = mc² 이다"


def test_build_translates_table_cells_without_removing_grid(tmp_path):
    """구조가 같은 HTML 표는 셀 단위로 번역하고 원본 벡터 격자를 유지한다."""
    import fitz

    job_dir = tmp_path / "table-job"
    job_dir.mkdir()
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((90, 120), "Header", fontsize=11)
    page.insert_text((330, 120), "Value", fontsize=11)
    page.insert_text((90, 170), "alpha", fontsize=11)
    page.insert_text((330, 170), "42", fontsize=11)
    for y in (90, 140, 190):
        page.draw_line(fitz.Point(60, y), fitz.Point(535, y))
    page.draw_line(fitz.Point(300, 90), fitz.Point(300, 190))
    doc.save(job_dir / "source.pdf")
    doc.close()

    original_html = (
        "<table><tr><td>Header</td><td>Value</td></tr>"
        "<tr><td>alpha</td><td>42</td></tr></table>"
    )
    translated_html = (
        "<table><tr><td>항목</td><td>값</td></tr>"
        "<tr><td>alpha</td><td>42</td></tr></table>"
    )
    original = [{"page": 1, "width": 1000, "height": 1414, "blocks": [
        {"type": "table", "bbox": [100, 100, 900, 250], "content": original_html},
    ]}]
    translated = json.loads(json.dumps(original))
    translated[0]["blocks"][0]["content"] = translated_html
    (job_dir / "layout.json").write_text(json.dumps(original), encoding="utf-8")
    (job_dir / "layout.ko.json").write_text(
        json.dumps(translated, ensure_ascii=False), encoding="utf-8")

    with fitz.open(job_dir / "source.pdf") as source:
        drawings = len(source[0].get_drawings())
    result = build_translated_pdf(job_dir, "ko")
    text = _pdf_text(result.path.read_bytes())
    assert result.table_cells_replaced == 2
    assert "항목" in text and "값" in text
    assert "Header" not in text and "Value" not in text
    assert "alpha" in text and "42" in text
    with fitz.open(result.path) as exported:
        assert len(exported[0].get_drawings()) == drawings
    report = json.loads((job_dir / "export.ko.report.json").read_text(encoding="utf-8"))
    assert report["table_cells_replaced"] == 2 and report["warning_count"] == 0


def test_build_expands_only_into_collision_free_space(tmp_path):
    """짧은 bbox의 번역문은 아래 빈 공간을 쓰되 다음 블록 전에서 멈춘다."""
    import fitz

    job_dir = tmp_path / "growth-job"
    job_dir.mkdir()
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(fitz.Rect(60, 85, 300, 110), "Original", fontsize=12)
    page.insert_textbox(fitz.Rect(60, 253, 300, 278), "Footer obstacle", fontsize=12)
    doc.save(job_dir / "source.pdf")
    doc.close()

    original = [{"page": 1, "width": 1000, "height": 1414, "blocks": [
        {"type": "text", "bbox": [100, 100, 500, 130], "content": "Original", "fs": 2.0},
        {"type": "footer", "bbox": [100, 300, 500, 330], "content": "Footer obstacle", "fs": 2.0},
    ]}]
    translated = json.loads(json.dumps(original))
    translated[0]["blocks"][0]["content"] = "충돌을 피해서 아래 빈 공간에 배치하는 긴 번역 문장이다. " * 8
    (job_dir / "layout.json").write_text(json.dumps(original), encoding="utf-8")
    (job_dir / "layout.ko.json").write_text(
        json.dumps(translated, ensure_ascii=False), encoding="utf-8")

    result = build_translated_pdf(job_dir, "ko")
    text = _pdf_text(result.path.read_bytes())
    assert result.relocated == 1 and result.replaced == 1
    assert "충돌을 피해서" in text
    assert "Footer obstacle" in text


def test_build_preserves_title_size_weight_and_center_alignment(tmp_path, monkeypatch):
    """CJK 행높이 때문에 제목을 축소하지 않고 빈 공간·굵기·가운데 정렬을 쓴다."""
    import fitz

    # 개발 머신의 시스템 한글 폰트 유무와 관계없이 Linux 최종 폴백을 검증한다.
    # PyMuPDF 내장 CJK 폰트는 Font.text_length()와 실제 삽입 폭이 다르다.
    monkeypatch.setattr(
        "app.pipeline.pdf_export._resolve_font",
        lambda *args, **kwargs: (None, "korea"),
    )

    job_dir = tmp_path / "styled-title-job"
    job_dir.mkdir()
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((207, 78), "Original Paper Title", fontsize=18, fontname="hebo")
    page.insert_text((70, 125), "Next block must remain", fontsize=10)
    doc.save(job_dir / "source.pdf")
    doc.close()

    def norm_x(x):
        return round(x / 595 * 999)

    def norm_y(y):
        return round(y / 842 * 999)

    original = [{"page": 1, "width": 595, "height": 842, "blocks": [
        {
            "type": "title",
            "bbox": [norm_x(180), norm_y(59), norm_x(415), norm_y(79)],
            "content": "Original Paper Title",
        },
        {
            "type": "text",
            "bbox": [norm_x(70), norm_y(112), norm_x(250), norm_y(128)],
            "content": "Next block must remain",
        },
    ]}]
    translated = json.loads(json.dumps(original))
    translated[0]["blocks"][0]["content"] = "한국어 논문 제목"
    (job_dir / "layout.json").write_text(json.dumps(original), encoding="utf-8")
    (job_dir / "layout.ko.json").write_text(
        json.dumps(translated, ensure_ascii=False), encoding="utf-8",
    )

    result = build_translated_pdf(job_dir, "ko")
    with fitz.open(result.path) as exported:
        page = exported[0]
        spans = [
            span
            for block in page.get_text("dict")["blocks"]
            for line in block.get("lines", [])
            for span in line.get("spans", [])
            if "한국어" in span.get("text", "")
        ]
        streams = b"\n".join(
            exported.xref_stream(xref) for xref in page.get_contents()
        )

    assert spans, "번역 제목이 삽입되어야 한다"
    title = spans[0]
    assert title["size"] >= 16, title
    assert abs((title["bbox"][0] + title["bbox"][2]) / 2 - 595 / 2) < 5, title
    assert b"2 Tr" in streams, "CJK 제목도 fill+stroke로 굵기 계층을 보존해야 한다"
    assert "Next block must remain" in _pdf_text(result.path.read_bytes())


# ── 폰트 폴백·이모지 이미지·그림 위 텍스트 (Docker 폰트 부재 회귀) ─────────
def test_resolve_font_falls_back_to_builtin_when_no_candidates(tmp_path, monkeypatch):
    """후보 폰트가 전부 없으면 (None, 'korea') 내장 폴백 계약을 지킨다.

    ⚠ candidates 기본값은 def 시점에 바인딩되므로 모듈 상수 monkeypatch 대신
    빈 튜플을 직접 전달한다. fc-list 런타임 탐색도 결정적으로 비활성화한다.
    """
    monkeypatch.setattr("app.pipeline.pdf_export._fontconfig_candidates", lambda: ())
    assert _resolve_font("", ()) == (None, "korea")
    assert _resolve_font(str(tmp_path / "missing.ttf"), ()) == (None, "korea")


def test_resolve_font_uses_fontconfig_discovery_as_last_resort(monkeypatch):
    """정적 후보 전멸 시 fc-list가 찾은 한글 폰트를 같은 has_glyph 검증으로 채택."""
    from app.pipeline.pdf_export import _SYSTEM_FONT_CANDIDATES

    real_font = next((p for p in _SYSTEM_FONT_CANDIDATES if Path(p).is_file()), None)
    if real_font is None:
        pytest.skip("시스템 한글 폰트가 없어 fc-list 탐색을 대리 검증할 수 없음")
    monkeypatch.setattr(
        "app.pipeline.pdf_export._fontconfig_candidates", lambda: (real_font,))
    assert _resolve_font("", ()) == (real_font, "uocr-ko")


def test_build_warns_when_only_builtin_cjk_font_available(tmp_path, monkeypatch):
    """내장 'korea' 폴백은 실패 대신 경고를 리포트로 드러낸다(방어적 폴백 유지)."""
    monkeypatch.setattr(
        "app.pipeline.pdf_export._resolve_font",
        lambda *args, **kwargs: (None, "korea"),
    )
    job_dir = _unit_job(tmp_path)
    result = build_translated_pdf(job_dir, "ko")
    assert result.replaced == 1  # 폴백에도 내보내기는 성공한다
    assert any("폰트" in w for w in result.warnings)
    report = json.loads((job_dir / "export.ko.report.json").read_text(encoding="utf-8"))
    assert report["warning_count"] >= 1
    assert any("폰트" in w for w in report["warnings"])


# ── 글리프 폴백 3단계 (_portable_text_for_font) ────────────────────────────
class _GlyphlessFont:
    """지정한 문자만 글리프가 없는 측정용 가짜 폰트 (fitz.Font의 has_glyph 대역)."""

    def __init__(self, missing: str):
        self._missing = {ord(ch) for ch in missing}

    def has_glyph(self, code: int) -> bool:
        return code not in self._missing


def _portable(monkeypatch, text: str, missing: str) -> str:
    """missing 문자만 빠진 폰트로 조판할 때의 이식성 보정 결과."""
    monkeypatch.setattr(
        "app.pipeline.pdf_export._metrics_font",
        lambda fontfile, fontname: _GlyphlessFont(missing),
    )
    return _portable_text_for_font(text, "/fake/font.ttf")


@pytest.mark.parametrize(("char", "expected"), [
    ("−", "-"),   # MINUS SIGN — 실측: AppleMyungjo에 없어 `1 −PL`이 tofu가 됐다
    ("‐", "-"),   # HYPHEN
    ("‑", "-"),   # NON-BREAKING HYPHEN
    ("×", "x"),   # MULTIPLICATION SIGN
    ("⁄", "/"),   # FRACTION SLASH
    # TILDE OPERATOR — `\sim`의 치환 결과. 컨테이너 기본 폰트(Noto Serif/Sans CJK)
    # 둘 다 이 글리프가 없어 실제 산출물에 tofu가 나왔다(실측 j_afea33c8b77a p4:
    # `샘플( ⊠ 8M개의 토큰)`). 폰트 서브셋 뒤에는 tofu 대신 빈칸이 돼 더 조용히
    # 사라지므로, 여기서 ASCII 물결표로 낮추는 것이 유일한 방어선이다.
    ("∼", "~"),
    ("≈", "~="),
    # `\langle`·`\rangle`의 치환 결과 — AppleMyungjo·AppleSDGothicNeo에 없다(실측).
    # KS X 1001의 CJK 꺾쇠로 낮춘다.
    ("⟨", "〈"),
    ("⟩", "〉"),
])
def test_폰트에_없는_수학기호는_대체문자로_낮춘다(monkeypatch, char, expected):
    """2단계(_PORTABLE_SYMBOL_FALLBACKS) 없이는 구제되지 않는 문자들이다.

    이 기호들은 NFKD 분해가 자기 자신(또는 비ASCII)이라 3단계 분해 경로로는
    ASCII가 나오지 않는다 — 딕셔너리를 비우거나 매핑을 바꾸면 tofu가 되며 이
    테스트가 실패한다(복구 사고에서 수작업 복원된 바로 그 표).
    """
    assert _portable(monkeypatch, f"1 {char} 2", missing=char) == f"1 {expected} 2"
    # 대조군 — 같은 폰트에 글리프가 있으면 원 문자를 그대로 보존한다.
    assert _portable(monkeypatch, f"1 {char} 2", missing="") == f"1 {char} 2"


def test_approximation_fallback_requires_both_ascii_glyphs(monkeypatch):
    for missing in ("≈=", "≈~"):
        assert _portable(monkeypatch, "1 ≈ 2", missing=missing) == "1 ≈ 2"


def test_기호_폴백표는_수학기호_9종을_모두_덮는다():
    """표 자체를 고정한다 — 항목이 사라지면 조판이 조용히 tofu로 회귀한다."""
    assert _PORTABLE_SYMBOL_FALLBACKS == {
        "−": "-", "‐": "-", "‑": "-", "×": "x", "⁄": "/", "∼": "~",
        "≈": "~=", "⟨": "〈", "⟩": "〉",
    }


def test_내적_괄호는_macOS_명조에서도_tofu_없이_그려진다():
    """실제 폰트로 확인 — `\\langle y, x \\rangle`이 'langle y, xrangle'(예전)도 tofu도 아니다."""
    myungjo = "/System/Library/Fonts/Supplemental/AppleMyungjo.ttf"
    if not Path(myungjo).is_file():
        pytest.skip("macOS AppleMyungjo가 없는 환경")
    flattened = _plain_text(r"\( \langle y, x \rangle \)")
    assert flattened == "⟨ y, x ⟩"
    assert _portable_text_for_font(flattened, myungjo) == "〈 y, x 〉"


def test_대체문자마저_없는_폰트에서는_원문자를_유지한다(monkeypatch):
    """폴백은 '있는 글리프로만' 낮춘다 — 없는 ASCII로 바꾸면 tofu만 옮겨간다."""
    assert _portable(monkeypatch, "1 − 2", missing="−-") == "1 − 2"


def test_NFKD_분해_경로는_기호표와_독립이다(monkeypatch):
    """3단계 — 표에 없는 precomposed 라틴은 분해해 ASCII 기반 문자만 남긴다."""
    assert "ö" not in _PORTABLE_SYMBOL_FALLBACKS
    assert _portable(monkeypatch, "Schrödinger", missing="ö") == "Schrodinger"
    # 폰트가 ö를 지원하면(컨테이너 Noto) 원 철자를 보존한다.
    assert _portable(monkeypatch, "Schrödinger", missing="") == "Schrödinger"


def test_위첨자_경로가_기호표보다_먼저_적용된다(monkeypatch):
    """1단계 — _UNICODE_SUPERSCRIPT_ASCII 치환. ⁻는 표(U+2212)와 다른 코드포인트다."""
    assert _portable(monkeypatch, "x²", missing="²") == "x2"
    assert _portable(monkeypatch, "10⁻³", missing="⁻³") == "10-3"


def test_내장폰트_경로는_문자를_변형하지_않는다(monkeypatch):
    """fontfile이 없으면(내장 CJK) 측정할 폰트가 없어 원문 그대로 통과한다."""
    monkeypatch.setattr(
        "app.pipeline.pdf_export._metrics_font",
        lambda fontfile, fontname: pytest.fail("fontfile 없이 폰트를 로드하면 안 된다"),
    )
    assert _portable_text_for_font("1 − 2", None) == "1 − 2"
    assert _portable_text_for_font("", "/fake/font.ttf") == ""


def _png_stamp(size: int = 8, value: int = 120) -> bytes:
    import fitz

    pm = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, size, size))
    pm.clear_with(value)
    return pm.tobytes("png")


def test_build_removes_inline_emoji_image_inside_replaced_block(tmp_path):
    """교체 블록 안에 완전히 포함된 소형 이미지(이모지의 '이미지 절반')는 제거된다.

    macOS Quartz 산출 PDF는 컬러 이모지를 보이지 않는 텍스트 글리프 + 이미지
    XObject로 이중 기록한다 — 텍스트 리댁션만으로는 이미지가 번역문 위에 남는다.
    같은 이미지라도 블록 밖 인스턴스는 보존되어야 한다(인스턴스 단위 제거).
    """
    import fitz

    job_dir = tmp_path / "emoji-job"
    job_dir.mkdir()
    stamp = _png_stamp()
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(
        fitz.Rect(60, 85, 535, 250), "Original English sentence", fontsize=12)
    page.insert_image(fitz.Rect(100, 120, 112, 132), stream=stamp)  # 블록 안 '이모지'
    page.insert_image(fitz.Rect(100, 700, 112, 712), stream=stamp)  # 블록 밖 — 보존
    doc.save(job_dir / "source.pdf")
    doc.close()

    original = [{"page": 1, "width": 1000, "height": 1414, "blocks": [
        {"type": "text", "bbox": [100, 100, 900, 300],
         "content": "Original English sentence", "fs": 2.0},
    ]}]
    translated = json.loads(json.dumps(original))
    translated[0]["blocks"][0]["content"] = KO_TEXT
    (job_dir / "layout.json").write_text(json.dumps(original), encoding="utf-8")
    (job_dir / "layout.ko.json").write_text(
        json.dumps(translated, ensure_ascii=False), encoding="utf-8")

    result = build_translated_pdf(job_dir, "ko")
    assert result.replaced == 1
    assert KO_TEXT in _pdf_text(result.path.read_bytes())
    with fitz.open(result.path) as exported:
        boxes = [fitz.Rect(info["bbox"]) for info in exported[0].get_image_info()]
    assert any(abs(box.y0 - 700) < 2.0 for box in boxes), boxes  # 블록 밖 보존
    assert not any(box.y0 < 200 for box in boxes), boxes         # 블록 안 제거


def test_build_keeps_letter_sized_limit_and_preserves_inline_figure(tmp_path):
    """이모지 2차 패스는 '글자 한 칸 크기'만 지운다 — 인라인 그림·아이콘은 보존.

    면적비(25%)만 보면 넓은 텍스트 블록 안의 100x100pt 로고·차트도 걸려 경고
    없이 사라진다. docs/ARCHITECTURE.md의 "리댁션은 블록 안의 그림을 제거하지
    않는다" 계약을 지키려면 절대 크기 상한이 함께 필요하다.
    """
    import fitz

    job_dir = tmp_path / "inline-figure-job"
    job_dir.mkdir()
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(
        fitz.Rect(60, 85, 535, 250), "Original English sentence", fontsize=12)
    # 블록(59.5,84.2)–(535.5,252.6) 안에 완전히 든 100x100pt 인라인 그림.
    # 면적비는 약 12%라 기존 25% 조건만으로는 제거 대상이 된다.
    page.insert_image(
        fitz.Rect(400, 130, 500, 230), stream=_png_stamp(32, 90),
        keep_proportion=False)
    doc.save(job_dir / "source.pdf")
    doc.close()

    original = [{"page": 1, "width": 1000, "height": 1414, "blocks": [
        {"type": "text", "bbox": [100, 100, 900, 300],
         "content": "Original English sentence", "fs": 2.0},
    ]}]
    translated = json.loads(json.dumps(original))
    translated[0]["blocks"][0]["content"] = KO_TEXT
    (job_dir / "layout.json").write_text(json.dumps(original), encoding="utf-8")
    (job_dir / "layout.ko.json").write_text(
        json.dumps(translated, ensure_ascii=False), encoding="utf-8")

    result = build_translated_pdf(job_dir, "ko")
    assert result.replaced == 1, result.report()
    with fitz.open(result.path) as exported:
        boxes = [fitz.Rect(info["bbox"]) for info in exported[0].get_image_info()]
    assert any(
        abs(box.width - 100) < 2.0 and abs(box.height - 100) < 2.0 for box in boxes
    ), boxes


def test_build_keeps_text_block_overlapping_figure_image(tmp_path):
    """래스터 그림과 크게 겹치는(≥30%) OCR 텍스트 블록은 교체하지 않는다.

    그림 속 텍스트는 OCR 오독이 잦고, 번역을 스탬프하면 리댁션되지 않은 원문
    그림·텍스트와 이중으로 겹쳐 보인다 — 원본 조판 보존이 항상 우월하다.
    """
    import fitz

    job_dir = tmp_path / "figure-job"
    job_dir.mkdir()
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    # keep_proportion=False: 블록 표시 영역(59.5,84.2..535.5,252.6)을 거의 다
    # 덮는 그림 — 겹침비 약 98%.
    page.insert_image(
        fitz.Rect(60, 85, 535, 250), stream=_png_stamp(32, 200),
        keep_proportion=False)
    page.insert_textbox(
        fitz.Rect(60, 85, 535, 250), "Original English sentence", fontsize=12)
    doc.save(job_dir / "source.pdf")
    doc.close()

    original = [{"page": 1, "width": 1000, "height": 1414, "blocks": [
        {"type": "text", "bbox": [100, 100, 900, 300],
         "content": "Original English sentence", "fs": 2.0},
    ]}]
    translated = json.loads(json.dumps(original))
    translated[0]["blocks"][0]["content"] = KO_TEXT
    (job_dir / "layout.json").write_text(json.dumps(original), encoding="utf-8")
    (job_dir / "layout.ko.json").write_text(
        json.dumps(translated, ensure_ascii=False), encoding="utf-8")

    result = build_translated_pdf(job_dir, "ko")
    assert result.replaced == 0 and result.kept >= 1
    assert result.specialist_kept.get("figure_text") == 1
    assert any("그림" in w for w in result.warnings)
    text = _pdf_text(result.path.read_bytes())
    assert "Original English sentence" in text  # 원문·그림 그대로 보존
    assert KO_TEXT not in text


def test_build_replaces_text_over_full_page_scan_background(tmp_path):
    """전면 스캔 래스터(페이지 85% 이상)는 배경으로 간주 — 번역이 생략되지 않는다."""
    import fitz

    job_dir = tmp_path / "scan-job"
    job_dir.mkdir()
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(page.rect, stream=_png_stamp(32, 250), keep_proportion=False)
    page.insert_textbox(
        fitz.Rect(60, 85, 535, 250), "Original English sentence", fontsize=12)
    doc.save(job_dir / "source.pdf")
    doc.close()

    original = [{"page": 1, "width": 1000, "height": 1414, "blocks": [
        {"type": "text", "bbox": [100, 100, 900, 300],
         "content": "Original English sentence", "fs": 2.0},
    ]}]
    translated = json.loads(json.dumps(original))
    translated[0]["blocks"][0]["content"] = KO_TEXT
    (job_dir / "layout.json").write_text(json.dumps(original), encoding="utf-8")
    (job_dir / "layout.ko.json").write_text(
        json.dumps(translated, ensure_ascii=False), encoding="utf-8")

    result = build_translated_pdf(job_dir, "ko")
    assert result.replaced == 1
    assert "figure_text" not in result.specialist_kept
    assert KO_TEXT in _pdf_text(result.path.read_bytes())
    with fitz.open(result.path) as exported:
        # 전면 배경 이미지는 이모지 패스(완전 포함 + 소면적 한정)에 걸리지 않는다.
        assert exported[0].get_image_info(), "전면 스캔 배경은 보존되어야 한다"


# ── 패키지 글루 불변식 (pdf_export/__init__.py) ─────────────────────────────
def test_서브모듈_등록표가_실제_모듈_목록과_일치한다():
    """`_SUBMODULES` 누락은 조용하다 — 그 모듈만 monkeypatch가 안 먹는다.

    패키지는 monkeypatch 의미(단일 모듈 시절 = 전역 하나)를 `__setattr__` 전파로
    흉내내는데, 전파 대상이 이 표다. 새 서브모듈을 추가하고 등록을 잊으면 그
    모듈을 지나는 테스트만 실제 구현을 계속 호출한다.
    """
    import pkgutil

    import app.pipeline.pdf_export as pkg

    registered = {mod.__name__.rsplit(".", 1)[-1] for mod in pkg._SUBMODULES}
    discovered = {info.name for info in pkgutil.iter_modules(pkg.__path__)}
    assert registered == discovered, "서브모듈 추가 시 _SUBMODULES 등록도 함께 해야 한다"


def test_여러_서브모듈에_있는_동명_심볼은_모두_같은_객체다():
    """이름이 같은데 객체가 다르면 `__setattr__` 전파가 의미를 잃는다.

    전파는 이름 기준(`hasattr(sub, name)`)이라, 두 모듈이 같은 이름으로 서로 다른
    객체를 들고 있으면 monkeypatch가 한쪽의 진짜 정의를 다른 쪽 값으로 덮어써
    테스트가 관측하는 대상과 실행되는 대상이 갈라진다.
    """
    import app.pipeline.pdf_export as pkg

    seen: dict[str, tuple[str, object]] = {}
    conflicts: list[str] = []
    for mod in pkg._SUBMODULES:
        for name, value in vars(mod).items():
            if name.startswith("__"):
                continue
            owner = seen.setdefault(name, (mod.__name__, value))
            if owner[1] is not value:
                conflicts.append(f"{name}: {owner[0]} vs {mod.__name__}")
    assert conflicts == []


def test_패키지_속성_대입은_모든_서브모듈_전역에_전파된다(monkeypatch):
    """단일 모듈 시절의 monkeypatch 의미 — undo(원상 복구)까지 함께 전파된다."""
    import app.pipeline.pdf_export as pkg

    owners = [mod for mod in pkg._SUBMODULES if hasattr(mod, "_resolve_font")]
    assert len(owners) >= 2, "정의 모듈 + 사용 모듈 양쪽에서 관측돼야 의미가 있다"
    original = pkg._resolve_font

    def _stub(*args, **kwargs):
        return (None, "korea")

    monkeypatch.setattr("app.pipeline.pdf_export._resolve_font", _stub)
    assert all(mod._resolve_font is _stub for mod in owners)
    monkeypatch.undo()
    assert pkg._resolve_font is original
    assert all(mod._resolve_font is original for mod in owners)


# ── 리댁션 청킹 ───────────────────────────────────────────────────────────
def test_리댁션을_끊어_걸어도_같은_문서가_나온다(tmp_path, monkeypatch):
    """`_redact_in_chunks`는 성능 최적화다 — 결과가 달라지면 최적화가 아니다.

    PyMuPDF의 annot 이름 부여가 페이지당 2차라 add→apply를 끊어서 반복한다
    (constants._REDACT_CHUNK). 지우는 사각형 집합·순서는 그대로이므로 추출
    텍스트와 리포트가 완전히 같아야 한다.
    """
    from app.pipeline.pdf_export import build as build_mod

    def _build(chunk: int) -> tuple[str, dict]:
        root = tmp_path / f"c{chunk}"
        root.mkdir()
        job_dir = _unit_job(root)
        real = build_mod._redact_in_chunks
        with monkeypatch.context() as m:
            m.setattr(
                build_mod, "_redact_in_chunks",
                lambda page, rects, _c=chunk, **kw: real(page, rects, _c, **kw),
            )
            result = build_translated_pdf(job_dir, "ko")
        return _pdf_text(result.path.read_bytes()), result.report()

    # 1이면 사각형마다 apply, 10000이면 예전처럼 페이지당 한 번.
    one_at_a_time, report_one = _build(1)
    all_at_once, report_all = _build(10_000)
    assert one_at_a_time == all_at_once
    assert report_one == report_all
    assert KO_TEXT in all_at_once


def test_리댁션_청킹은_지울_것이_없으면_페이지를_건드리지_않는다():
    """빈 목록에 apply_redactions를 부르면 안 된다 — 콘텐츠 스트림 재기록 위험."""
    from app.pipeline.pdf_export.build import _redact_in_chunks

    calls = []

    class _Page:
        def add_redact_annot(self, rect):
            calls.append(("add", rect))

        def apply_redactions(self, **kwargs):
            calls.append(("apply", kwargs))

    _redact_in_chunks(_Page(), [])
    assert calls == []


def test_latex_escapes_become_literal_symbols():
    """`\\%`는 LaTeX 이스케이프지 명령이 아니다 — 평문에서는 기호 자체가 답이다.

    `_LATEX_COMMAND_RE`가 알파벳 명령만 잡아 번역 면에 백슬래시가 그대로 찍혔다
    (실측 8건: "96\\% 정밀도"). `\\_`·`\\^`는 첨자 표기가 아니라 글자 그대로의
    밑줄·캐럿이므로 첨자 정규식보다 먼저 봉인한다.
    """
    from app.pipeline.pdf_export.text import _plain_text

    assert _plain_text(r"96\% 정밀도") == "96% 정밀도"
    assert _plain_text(r"R\&D 예산") == "R&D 예산"
    assert _plain_text(r"\#1 항목") == "#1 항목"
    assert _plain_text(r"snake\_case 이름") == "snake_case 이름"
    assert _plain_text(r"x\^2 표기") == "x^2 표기"
    # 이스케이프가 아닌 기호와 실제 수식은 그대로 동작한다
    assert _plain_text("50% 감소") == "50% 감소"
    assert _plain_text(r"\(E=mc^{2}\)") == "E=mc²"


_SHARED_SPACE_FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"


@pytest.mark.skipif(
    not Path(_SHARED_SPACE_FONT).is_file(),
    reason="공백과 NBSP가 같은 글리프인 폰트(AppleSDGothicNeo)가 없는 환경",
)
def test_공백과_NBSP가_같은_글리프인_폰트도_공백을_U0020으로_추출한다(tmp_path):
    """같은 글리프를 쓰는 폰트로 삽입하면 모든 공백이 U+00A0으로 추출되던 회귀.

    화면은 같지만 복사·검색·grep에서 단어가 이어 붙는다. 테스트 헬퍼들이 NBSP를
    정규화해 가려 왔으므로 여기서는 정규화 없이 원시 추출 텍스트를 본다.
    """
    import fitz

    job_dir = _unit_job(tmp_path)
    result = build_translated_pdf(job_dir, "ko", fontfile=_SHARED_SPACE_FONT)
    with fitz.open(result.path) as exported:
        raw = exported[0].get_text()
    assert result.replaced == 1, result.report()
    assert KO_TEXT in raw, repr(raw)
    assert "\xa0" not in raw, repr(raw)


def test_ToUnicode_공백_복원은_같은_글리프인_폰트에서만_한_줄을_고친다(tmp_path, monkeypatch):
    """폰트 cmap이 공백·NBSP를 같은 gid로 매핑할 때만 그 bfchar를 U+0020으로 고친다."""
    import fitz

    from app.pipeline.pdf_export import build as build_mod

    fontfile, _name = _resolve_font("")
    if fontfile is None:
        pytest.skip("파일 기반 한글 폰트가 없다")
    doc = fitz.open()
    page = doc.new_page(width=300, height=100)
    page.insert_text((20, 50), "번역 문장", fontsize=12, fontname="uocr-serif", fontfile=fontfile)
    xref = next(entry[0] for entry in page.get_fonts(full=True) if entry[4] == "uocr-serif")
    cmap_xref = int(doc.xref_get_key(xref, "ToUnicode")[1].split()[0])
    gid = fitz.Font(fontfile=fontfile).has_glyph(0x20)
    fake = (
        b"begincmap\n1 beginbfchar\n"
        + f"<{gid:04x}> <00a0>\n".encode()
        + b"endbfchar\n1 beginbfrange\n<0100> <0101> <00a0>\nendbfrange\nendcmap\n"
    )
    doc.update_stream(cmap_xref, fake)
    fonts = build_mod._ExportFonts(fontfile, "uocr-serif", None, "korea", None, "korea")

    monkeypatch.setattr(build_mod, "_space_sharing_glyph", lambda path: None)
    assert build_mod._restore_space_tounicode(doc, fonts) == 0
    assert doc.xref_stream(cmap_xref) == fake

    monkeypatch.setattr(build_mod, "_space_sharing_glyph", lambda path: gid)
    assert build_mod._restore_space_tounicode(doc, fonts) == 1
    fixed = doc.xref_stream(cmap_xref)
    assert f"<{gid:04x}> <0020>".encode() in fixed
    # bfrange는 건드리지 않는다(다른 글리프의 실제 NBSP 매핑일 수 있다).
    assert b"<0100> <0101> <00a0>" in fixed
    doc.close()


def test_build_keeps_the_original_line_under_an_unreadable_marker(tmp_path):
    """영역 재처리가 '인식 불가'로 남긴 줄은 번역 PDF에서 원문 그대로다 — text로 두면
    원문 줄을 지우고 안내문(의 번역)을 그 자리에 조판해, 블록이 없던 페이지 자리표시자보다
    오히려 원문을 잃는다."""
    from app.engine.region_rescue import UNREADABLE_LABEL, UNREADABLE_TEXT

    job_dir = _unit_job(
        tmp_path, block_type=UNREADABLE_LABEL,
        src_text="C'D''^2 = 7^2 + 13^2 - 2 * 7 * 13 * (-13/14)",
    )
    translated = json.loads((job_dir / "layout.ko.json").read_text(encoding="utf-8"))
    translated[0]["blocks"][0]["content"] = "This line could not be recognized"
    (job_dir / "layout.ko.json").write_text(
        json.dumps(translated, ensure_ascii=False), encoding="utf-8",
    )

    result = build_translated_pdf(job_dir, "ko")
    text = _pdf_text(result.path.read_bytes())
    assert result.replaced == 0
    assert "13^2" in text
    assert "could not be recognized" not in text and UNREADABLE_TEXT not in text
