"""변환 다시 시도 — 멈춘 변환은 끝난 앞 페이지에 이어서, 완료된 변환은 실패한 페이지만.

- 이어서 하기: 러너가 청크를 마칠 때마다 `resume.json`에 '여기까지 온전하다'는 증명을 남긴다.
  다시 실행할 때 디스크의 result.md·layout.json·그림이 그 증명과 맞을 때만 이어서 하고, 아니면
  처음부터 한다.
- 실패한 페이지만: 새 결과를 `.retry/`에 완성한 뒤 한 번에 옮긴다. 옮길 목록(commit.json)을 먼저
  확정하므로 도중에 죽어도 다음 기동이 마저 옮긴다 — 옛 결과와 새 결과가 섞인 채 완료로 보이지 않는다.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from pathlib import Path

from ..storage import atomic_json, sync_directory
from . import artifacts, publication
from .merge import ChunkResult, IncrementalMerger, _atomic_write_json, _render_warnings
from .page_index import index_path, read_markdown_text, read_pages

logger = logging.getLogger(__name__)

_CHECKPOINT = "resume.json"
_STAGING = ".retry"
_COMMIT = "commit.json"
_PAGE_FILE = re.compile(r"^(?:p(\d+)_.+|page_(\d+)\.jpg)$")


# ── 이어서 하기 ────────────────────────────────────────────────────────────
def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _boxes_digest(boxes: dict) -> str:
    return _sha256(json.dumps(boxes, ensure_ascii=False, sort_keys=True))


def _page_files(out_dir: Path) -> dict[str, tuple[int, int]]:
    """페이지마다 나온 그림·박스 그림 — 상대 경로 → (페이지, 크기)."""
    files: dict[str, tuple[int, int]] = {}
    for folder in ("images", "layout"):
        with os.scandir(out_dir / folder) as entries:
            for entry in entries:
                match = _PAGE_FILE.match(entry.name)
                if match:
                    files[f"{folder}/{entry.name}"] = (
                        int(match[1] or match[2]), entry.stat().st_size,
                    )
    return files


def save_checkpoint(merger: IncrementalMerger, identity: dict, run: dict) -> None:
    """지금까지 병합한 페이지가 모두 온전하다는 기록. 못 쓰면 앞선 기록이 그대로 유효하다."""
    pages = len(merger.pages_md)
    try:
        atomic_json(merger.job_dir / _CHECKPOINT, {
            "version": 1,
            **identity,
            "lengths": [len(page) for page in merger.pages_md],
            "sha256": _sha256(merger.page_separator.join(merger.pages_md)),
            # 텍스트 좌표가 아직 없으면 layout.json도 없다 — 그림 블록은 여기에만 남는다
            "layout": (
                publication._layout_digest(merger.layout_pages) if merger.has_layout_data
                else merger.layout_pages
            ),
            "boxes": _boxes_digest(merger.figure_boxes),
            "files": {
                name: size
                for name, (page, size) in _page_files(merger.out_dir).items() if page <= pages
            },
            "render_warnings": _render_warnings(merger.job_dir),
            "warnings": merger.warnings,
            "notices": merger.notices,
            "run": run,
        }, durable=False)
    except OSError:
        logger.warning("이어서 할 지점을 기록하지 못했습니다: %s", merger.job_dir.name, exc_info=True)


def forget_checkpoint(job_dir: Path) -> None:
    (job_dir / _CHECKPOINT).unlink(missing_ok=True)


def _proven_pages(merger: IncrementalMerger, record: dict, identity: dict) -> dict:
    """기록과 디스크가 맞으면 병합기를 채울 값들, 아니면 ValueError."""
    if record["version"] != 1 or any(record[key] != value for key, value in identity.items()):
        raise ValueError("변환 조건이 달라졌습니다")
    if record["render_warnings"] != _render_warnings(merger.job_dir):
        raise ValueError("페이지 이미지가 달라졌습니다")
    text = read_markdown_text(merger.job_dir / "result.md")
    pages: list[str] = []
    start = 0
    for length in record["lengths"]:
        pages.append(text[start:start + length])
        start += length + len(merger.page_separator)
    # 뒤에 더 병합된 페이지(취소로 끊긴 청크 등)가 있어도 앞부분만 맞으면 된다
    count = len(pages)
    if (not 0 < count <= identity["page_count"] or [len(page) for page in pages] != record["lengths"]
            or _sha256(merger.page_separator.join(pages)) != record["sha256"]):
        raise ValueError("본문이 기록과 다릅니다")
    layout = record["layout"]
    has_layout = isinstance(layout, str)
    if has_layout:
        stored = json.loads(artifacts.layout(merger.job_dir).read_bytes())[:count]
        if publication._layout_digest(stored) != layout:
            raise ValueError("좌표가 기록과 다릅니다")
        layout = stored
    if [page["page"] for page in layout] != list(range(1, count + 1)):
        raise ValueError("좌표의 페이지가 기록과 다릅니다")
    boxes_path = artifacts.figure_boxes(merger.job_dir)
    boxes = {
        name: box
        for name, box in (json.loads(boxes_path.read_bytes()) if boxes_path.is_file() else {}).items()
        if (match := _PAGE_FILE.match(name)) and int(match[1]) <= count
    }
    files = _page_files(merger.out_dir)
    kept = {name: size for name, (page, size) in files.items() if page <= count}
    if _boxes_digest(boxes) != record["boxes"] or kept != record["files"]:
        raise ValueError("그림이 기록과 다릅니다")
    return {
        "pages_md": pages, "layout_pages": layout, "has_layout_data": has_layout,
        "figure_boxes": boxes, "stale": [name for name in files if name not in kept],
        "warnings": [str(w) for w in record["warnings"]],
        "notices": [str(n) for n in record["notices"]], "run": record["run"],
    }


def resume(merger: IncrementalMerger, identity: dict) -> dict | None:
    """끝난 앞 페이지로 병합기를 채우고 러너가 남긴 상태를 돌려준다. 이어 갈 수 없으면 None.

    증명된 페이지 뒤의 것(취소로 끊긴 페이지 등)은 지운다. 도중에 죽어도 기록은 여전히 맞는다."""
    try:
        record = json.loads((merger.job_dir / _CHECKPOINT).read_bytes())
    except FileNotFoundError:
        return None
    except ValueError:
        logger.warning("이어서 할 지점의 기록이 손상돼 처음부터 변환합니다: %s", merger.job_dir.name)
        return None
    try:
        proven = _proven_pages(merger, record, identity)
    except (FileNotFoundError, ValueError, KeyError, TypeError, AttributeError) as error:
        logger.info("처음부터 다시 변환합니다: %s (%s)", merger.job_dir.name, error)
        return None
    for name in proven.pop("stale"):
        (merger.out_dir / name).unlink(missing_ok=True)
    run = proven.pop("run")
    for name, value in proven.items():
        setattr(merger, name, value)
    merger._write_boxes()
    if merger.has_layout_data:
        _atomic_write_json(artifacts.layout(merger.job_dir), merger.layout_pages)
    else:
        artifacts.layout(merger.job_dir).unlink(missing_ok=True)
    merger._write_partial()
    return run


def start_over(job_dir: Path) -> None:
    """앞선 실행이 남긴 결과를 비운다 — 새 결과에 옛 페이지·그림이 섞이지 않게."""
    forget_checkpoint(job_dir)
    markdown = artifacts.markdown(job_dir)
    for path in (markdown, index_path(markdown), artifacts.layout(job_dir)):
        path.unlink(missing_ok=True)
    for name in ("images", "layout", "work"):
        if (job_dir / name).exists():
            shutil.rmtree(job_dir / name)


# ── 실패한 페이지만 ────────────────────────────────────────────────────────
def _sync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle)


class FailedPagesMerger(IncrementalMerger):
    """완료된 결과에서 다시 읽은 페이지만 바꾼 새 결과를 `.retry/`에 만든다.

    publish() 전까지 잡의 결과는 그대로다. warnings·notices에는 이번 실행의 것만 쌓인다."""

    def __init__(self, job_dir: Path, page_separator: str, failed_pages: list[int]) -> None:
        discard(job_dir)
        staging = job_dir / _STAGING
        staging.mkdir()  # parents 없이 — 지워진 잡의 디렉터리를 되살리지 않는다
        super().__init__(job_dir, page_separator, out_dir=staging)
        self.warnings = []
        markdown = artifacts.markdown(job_dir)
        self.pages_md = read_pages(markdown, read_markdown_text(markdown), page_separator, strict=True)
        self.pages_md[-1] = self.pages_md[-1].removesuffix("\n")
        boxes = artifacts.figure_boxes(job_dir)
        if boxes.is_file():
            self.figure_boxes = json.loads(boxes.read_bytes())
        layout = artifacts.layout(job_dir)
        if layout.is_file():
            self.layout_pages = json.loads(layout.read_bytes())
            self.has_layout_data = True
        else:
            self.layout_pages = [self._figure_page(n) for n in range(1, len(self.pages_md) + 1)]
        self.failed_pages = set(failed_pages)
        self.replaced: set[int] = set()
        # 이번에 결론이 난 페이지 — 다시 읽었거나 또 실패했다. 취소로 못 끝낸 페이지는 아니다
        self.settled: set[int] = set()

    def _figure_page(self, number: int) -> dict:
        """layout.json이 없는 결과(텍스트 좌표가 하나도 없었다)의 한 페이지 — 그림만 있다."""
        width, height = self._page_size(number)
        blocks = []
        for name, box in self.figure_boxes.items():
            match = _PAGE_FILE.match(name)
            if match and int(match[1]) == number:
                w, h = box["image_width"], box["image_height"]
                blocks.append({
                    "type": "image", "content": "", "image": name,
                    "bbox": [box["x1"] / w * 999, box["y1"] / h * 999,
                             box["x2"] / w * 999, box["y2"] / h * 999],
                })
        return {"page": number, "width": width, "height": height, "blocks": blocks}

    def add_chunk(self, chunk: ChunkResult, *, warn: bool = True) -> None:
        if not self.replace_page(chunk.start_page, chunk):
            raise ValueError(f"결과에 없는 페이지입니다: {chunk.start_page}")
        self.failed_pages.discard(chunk.start_page)
        self.replaced.add(chunk.start_page)
        self.settled.add(chunk.start_page)

    def add_failed_page(self, chunk: ChunkResult) -> None:
        self.settled.add(chunk.start_page)  # 자리표시자는 이미 결과에 있다

    def messages(self, old: list[str], new: list[str]) -> list[str]:
        """결론이 난 페이지의 옛 메시지를 이번 것으로 바꾼 목록."""
        def about(message: str) -> int | None:
            match = re.match(r"(\d+)페이지:", message)
            return int(match[1]) if match else None

        return [m for m in old if about(m) not in self.settled] + [
            m for m in new if about(m) is None or about(m) in self.settled
        ]

    def publish(self, warnings: list[str], notices: list[str]) -> dict:
        """다시 읽은 페이지를 잡의 결과로 옮긴다. 잡에 기록할 필드들을 돌려준다."""
        self._warn_empty_pages(self.replaced)
        fields = {
            "failed_pages": sorted(self.failed_pages),
            "warnings": self.messages(warnings, self.warnings),
            "notices": self.messages(notices, self.notices),
        }
        if self.replaced:
            self._write_partial(final=True)
            files = [
                str(path.relative_to(self.out_dir))
                for path in sorted(self.out_dir.rglob("*")) if path.is_file()
            ]
            for folder in ("images", "layout", "."):
                for name in files:
                    if str(Path(name).parent) == folder:
                        _sync_file(self.out_dir / name)
                sync_directory(self.out_dir / folder)
            atomic_json(self.out_dir / _COMMIT, {
                "pages": sorted(self.replaced), "files": files, "fields": fields,
            })
            roll_forward(self.job_dir)
            self.replaced = set()
        return fields


def _commit_record(job_dir: Path) -> dict | None:
    try:
        return json.loads((job_dir / _STAGING / _COMMIT).read_bytes())
    except (FileNotFoundError, ValueError):
        return None


def unfinished(job_dir: Path) -> bool:
    """확정한 새 결과를 다 옮기지 못했는가 — 이 상태의 결과는 옛것과 새것이 섞여 있을 수 있다."""
    record = _commit_record(job_dir)
    return record is not None and any(
        (job_dir / _STAGING / name).exists() for name in record["files"]
    )


def roll_forward(job_dir: Path) -> dict | None:
    """확정한 새 결과를 마저 옮긴다(되풀이해도 같다). 잡에 기록할 필드들, 확정된 것이 없으면 None."""
    record = _commit_record(job_dir)
    if record is None:
        return None
    staging = job_dir / _STAGING
    publication.withdraw_translations(job_dir)
    for folder in ("images", "layout"):
        (job_dir / folder).mkdir(exist_ok=True)
    files = set(record["files"])
    pages = set(record["pages"])
    for name, (page, _size) in _page_files(job_dir).items():
        if page in pages and name not in files:
            (job_dir / name).unlink(missing_ok=True)
    # 새 이름이 생기는 그림을 먼저 — 본문은 가리키는 그림이 모두 있을 때 바뀐다
    for name in sorted(files, key=lambda name: (name.count("/") == 0, name)):
        if (staging / name).exists():
            os.replace(staging / name, job_dir / name)
    for folder in ("images", "layout", "."):
        sync_directory(job_dir / folder)
    return record["fields"]


def discard(job_dir: Path) -> None:
    """옮기지 않은 새 결과를 버린다. 확정한 것은 먼저 roll_forward로 옮겨야 한다."""
    shutil.rmtree(job_dir / _STAGING, ignore_errors=True)
