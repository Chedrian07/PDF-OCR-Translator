"""모델 없이 파이프라인 전체를 구동하는 가짜 엔진 (테스트/데모용).

실엔진과 동일한 출력 규약을 지킨다 — base.py 모듈 docstring 참조.
figure 크롭은 페이지 좌상단 사분면, 오버레이는 빨간 사각형으로 흉내낸다.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from PIL import Image, ImageDraw

from .base import EngineCapabilities, JobCanceled, OCREngine, StreamSink

_PAGE_MD = """## 페이지 {page} — {stem}

이 문서는 FakeEngine이 생성한 데모 출력입니다. 실제 모델을 사용하려면
`OCR_ENGINE=unlimited2`로 실행하세요.

| 항목 | 값 |
| --- | --- |
| 페이지 | {page} |
| 원본 | {stem} |

![](images/{img_ref})

본문 텍스트 예시입니다. Unlimited-OCR은 문서의 레이아웃을 인식해 표, 수식,
그림을 마크다운으로 변환합니다.

수식 렌더 예시: \\( E = mc^2 \\)"""

# 영어 페이지 — (블록 종류, bbox 0–999, 내용). 글과 좌표가 sample/sample.pdf 1쪽과 같아야
# 번역 PDF 내보내기가 원본의 글자를 찾아 바꿀 수 있다. 마크다운과 raw_pages를 같은 정의에서 만든다.
_ENGLISH_BLOCKS = (
    ("title", (121, 72, 702, 107), "Unlimited-OCR End-to-End Sample"),
    ("text", (121, 119, 586, 156),
     "This document validates PDF to Markdown conversion, "
     "including embedded figure extraction and table structure."),
    ("image", (121, 178, 873, 477), ""),
    ("text", (121, 495, 385, 514), "Table 1. Model configurations"),
    ("table", (121, 521, 710, 595),
     "<table><tr><td>Mode</td><td>base_size</td><td>image_size</td><td>crop</td></tr>"
     "<tr><td>gundam</td><td>1024</td><td>640</td><td>true</td></tr>"
     "<tr><td>base</td><td>1024</td><td>1024</td><td>false</td></tr></table>"),
    ("text", (121, 674, 725, 692),
     "The pricing follows \\( E = mc^2 \\) style notation and includes 3.3B parameters."),
)


class FakeEngine(OCREngine):
    name = "fake"
    page_template = _PAGE_MD
    # 영어로 낼 페이지의 이미지 이름(확장자 제외, 예: page_0001). 번역 검증 하네스가 채운다 —
    # 기본 데모 출력은 전부 한국어라 번역할 문장이 없다.
    english_pages: frozenset[str] = frozenset()

    def __init__(self, device: str = "cpu", delay: float = 0.02) -> None:
        self.device = device
        self.dtype_name = "none"
        self._delay = delay
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def capabilities(self) -> EngineCapabilities:
        """청크·스트리밍 의미는 기존 Unlimited와 동일하게 두되 **모델 정체만** 밝힌다.

        model_id를 비워 두면 health/잡 메타가 settings.model_id(baidu/Unlimited-OCR-2)로
        폴백해, 데모 출력이 실제 모델의 결과인 것처럼 기록된다."""
        return EngineCapabilities(
            model_id="fake-engine",
            model_revision="",
            provider="in-process",
            runtime="fake",
            supports_multi_page=True,
            preferred_chunk_size=None,
            stream_granularity="token",
            layout_capability="full",
            figure_capability=True,
        )

    # ── 내부 유틸 ──────────────────────────────────────────────

    def _emit(self, sink: StreamSink, text: str) -> None:
        # 실엔진처럼 후처리 전 원출력을 몇 조각으로 나눠 전달한다. 마크다운을 보내면 라이브
        # 미리보기가 병합 전 그림 이름(images/page_0_0.jpg)을 요청해 404가 난다.
        step = max(1, len(text) // 4)
        for i in range(0, len(text), step):
            sink.on_text(text[i : i + step])

    def _record_box(self, out_dir: Path, img_name: str, crop_box: tuple, size: tuple) -> None:
        """실엔진(벤더 P13)과 동일한 boxes.json 계약을 흉내낸다."""
        import json

        p = out_dir / "boxes.json"
        data = {}
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        x1, y1, x2, y2 = crop_box
        data[img_name] = {
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "image_width": size[0], "image_height": size[1],
        }
        p.write_text(json.dumps(data), encoding="utf-8")

    def _write_raw_pages(self, out_dir: Path, raw_pages: list[str]) -> None:
        """벤더 P14의 raw_pages.json 계약 재현 (레이아웃 뷰 E2E용)."""
        import json

        (out_dir / "raw_pages.json").write_text(
            json.dumps({"pages": raw_pages}, ensure_ascii=False), encoding="utf-8"
        )

    def _fake_page(
        self, image_path: Path, out_dir: Path, page_idx: int, img_name: str, overlay_name: str
    ) -> tuple[str, str]:
        with Image.open(image_path) as im:
            im = im.convert("RGB")
            w, h = im.size
            crop_box = (w // 8, h // 8, w // 2, h // 2)
            english = image_path.stem in self.english_pages
            if english:
                x1, y1, x2, y2 = next(box for kind, box, _ in _ENGLISH_BLOCKS if kind == "image")
                crop_box = (x1 * w // 999, y1 * h // 999, x2 * w // 999, y2 * h // 999)
            im.crop(crop_box).save(out_dir / "images" / img_name, quality=90)
            self._record_box(out_dir, img_name, crop_box, (w, h))
            overlay = im.copy()
            ImageDraw.Draw(overlay).rectangle(crop_box, outline=(220, 30, 30), width=4)
            overlay.save(out_dir / overlay_name, quality=85)
        if english:
            return self._english_page(img_name)
        md = self.page_template.format(page=page_idx + 1, stem=image_path.stem, img_ref=img_name)
        nx1, ny1, nx2, ny2 = (
            int(crop_box[0] / w * 999), int(crop_box[1] / h * 999),
            int(crop_box[2] / w * 999), int(crop_box[3] / h * 999),
        )
        raw = (
            f"<|det|>title [60, 30, 700, 80]<|/det|>페이지 {page_idx + 1} — {image_path.stem}\n"
            f"<|det|>image [{nx1}, {ny1}, {nx2}, {ny2}]<|/det|>\n"
            f"<|det|>text [60, 620, 930, 820]<|/det|>본문 텍스트 예시입니다. 수식 \\( E = mc^2 \\) 포함."
        )
        return md, raw

    @staticmethod
    def _english_page(img_name: str) -> tuple[str, str]:
        def markdown(kind: str, content: str) -> str:
            if kind == "image":
                return f"![](images/{img_name})"
            return f"## {content}" if kind == "title" else content

        md = "\n\n".join(markdown(kind, content) for kind, _, content in _ENGLISH_BLOCKS)
        raw = "\n".join(
            f"<|det|>{kind} {list(box)}<|/det|>{content}" for kind, box, content in _ENGLISH_BLOCKS
        )
        return md, raw

    # ── OCREngine 구현 ─────────────────────────────────────────

    def run_multi(
        self,
        image_paths: list[Path],
        out_dir: Path,
        sink: StreamSink,
        cancel: threading.Event,
    ) -> str:
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        parts: list[str] = []
        raws: list[str] = []
        for i, p in enumerate(image_paths):
            if cancel.is_set():
                raise JobCanceled()
            md, raw = self._fake_page(p, out_dir, i, f"page_{i}_0.jpg", f"result_with_boxes_{i}.jpg")
            sink.on_text("<PAGE>\n")
            self._emit(sink, raw)
            sink.on_text("\n")
            parts.append(md)
            raws.append(raw)
            time.sleep(self._delay)
        self._write_raw_pages(out_dir, raws)
        return "<PAGE>\n" + "\n<PAGE>\n".join(parts)

    def run_single(
        self,
        image_path: Path,
        out_dir: Path,
        sink: StreamSink,
        cancel: threading.Event,
    ) -> str:
        if cancel.is_set():
            raise JobCanceled()
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        md, raw = self._fake_page(image_path, out_dir, 0, "0.jpg", "result_with_boxes.jpg")
        self._write_raw_pages(out_dir, [raw])
        self._emit(sink, raw)
        time.sleep(self._delay)
        return md
