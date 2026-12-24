"""내려받는 HTML의 이미지 총량 상한 — 넘으면 먼저 줄이고, 그래도 뺀 것은 알린다.

200dpi 스캔은 페이지 PNG가 쪽당 2MB를 넘어 30쪽쯤이면 상한에 닿았다. 그때 페이지 이미지를 전부
버리고 OCR 텍스트만 담았는데, 파일에도 응답에도 그 사실이 없어 사용자는 스캔본이 사라진 HTML을
온전한 결과로 알았다. 좌표 렌더가 넣는 크롭에는 상한이 아예 없었다.
"""

import base64
import io
import re

import pytest
from PIL import Image

from app.pipeline import layout as layout_mod
from conftest import wait_done


def _noise_png(path, side: int, seed: int = 1) -> int:
    """PNG로는 거의 줄지 않는 이미지 — 스캔 페이지처럼 JPEG가 훨씬 작다."""
    import random

    small = Image.frombytes("RGB", (side // 4, side // 4),
                            random.Random(seed).randbytes((side // 4) ** 2 * 3))
    small.resize((side, side), Image.Resampling.BICUBIC).save(path)
    return path.stat().st_size


def _pages(count: int, *, crops: bool = False) -> list[dict]:
    return [
        {"page": n, "width": 612, "height": 792, "blocks": [
            {"type": "text", "bbox": [100, 50, 900, 90], "content": f"{n}쪽 본문"},
            *([{"type": "image", "bbox": [100, 100, 900, 900], "image": f"c{n}.png"}] if crops else []),
        ]}
        for n in range(1, count + 1)
    ]


def _render(tmp_path, pages, notices=None, facsimile=True) -> str:
    return layout_mod.render_layout_standalone(
        pages, tmp_path, "문서", None, pages_dir=tmp_path / "pages", facsimile=facsimile,
        notices=notices,
    )


def _inlined(html: str) -> list[tuple[str, bytes]]:
    return [(kind, base64.b64decode(data)) for kind, data in
            re.findall(r"data:image/(png|jpeg);base64,([A-Za-z0-9+/=]+)", html)]


@pytest.fixture
def dirs(tmp_path):
    (tmp_path / "pages").mkdir()
    (tmp_path / "images").mkdir()
    return tmp_path


def test_large_scan_keeps_every_page_image_by_shrinking_the_large_ones(dirs, monkeypatch):
    big = [_noise_png(dirs / "pages" / f"page_{n:04d}.png", 600, n) for n in (1, 2, 4)]
    small_path = dirs / "pages" / "page_0003.png"
    Image.new("RGB", (600, 600), "white").save(small_path)
    cap = sum(big) // 3
    monkeypatch.setattr(layout_mod, "_FACSIMILE_MAX_TOTAL_BYTES", cap)
    notices: list[str] = []

    html = _render(dirs, _pages(4), notices)

    images = _inlined(html)
    assert [kind for kind, _data in images] == ["jpeg", "jpeg", "png", "jpeg"]
    assert images[2][1] == small_path.read_bytes()         # 작은 쪽은 손대지 않는다
    assert sum(len(data) for _kind, data in images) <= cap
    for _kind, data in images:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            assert image.width == image.height
    assert html.count('class="layout-canvas facsimile-canvas"') == 4
    assert notices == [] and 'role="status"' not in html   # 빠진 것이 없으면 안내도 없다


def test_smaller_pages_stay_whole_next_to_large_ones(dirs, monkeypatch):
    """큰 쪽을 줄이려고 고른 단계는 크기가 다른 쪽에 맞지 않는다 — 몫에 드는 작은 쪽까지 줄이거나 뺐다."""
    sides = (2000, 2000, 1100, 700, 2000)                  # 1100은 두 단계(1000·1200) 사이
    sizes = [_noise_png(dirs / "pages" / f"page_{n:04d}.png", side, n)
             for n, side in enumerate(sides, 1)]
    full = io.BytesIO()
    with Image.open(dirs / "pages" / "page_0003.png") as image:
        image.save(full, "JPEG", quality=85)
    limit = full.tell()
    assert min(sizes) > limit                              # 모든 쪽이 PNG로는 몫을 넘는다
    monkeypatch.setattr(layout_mod, "_FACSIMILE_MAX_TOTAL_BYTES", limit * len(sides))
    notices: list[str] = []

    images = _inlined(_render(dirs, _pages(len(sides)), notices))

    widths = []
    for _kind, data in images:
        with Image.open(io.BytesIO(data)) as image:
            widths.append(image.width)
    assert len(widths) == len(sides) and notices == []
    assert widths[2:4] == [1100, 700]
    assert max(widths[0], widths[1], widths[4]) < 2000


def test_page_that_cannot_be_shrunk_becomes_text_with_a_notice_on_top(dirs, monkeypatch):
    size = _noise_png(dirs / "pages" / "page_0001.png", 600)
    (dirs / "pages" / "page_0002.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * size)
    monkeypatch.setattr(layout_mod, "_FACSIMILE_MAX_TOTAL_BYTES", size)
    notices: list[str] = []

    html = _render(dirs, _pages(2), notices)

    assert [kind for kind, _data in _inlined(html)] == ["jpeg"]
    assert len(notices) == 1 and "페이지 이미지 1쪽" in notices[0] and "원본 PDF" in notices[0]
    main = html[html.index("<main"):]
    assert main.index(notices[0]) < main.index("layout-page")      # 첫 페이지보다 앞
    assert 'role="status"' in main[:main.index(notices[0])]
    second = main[main.index('data-page="2"'):]
    assert "2쪽 본문" in second and "facsimile-text-block" not in second


@pytest.mark.parametrize("facsimile", [True, False])
def test_crops_share_the_same_limit(dirs, monkeypatch, facsimile):
    """페이지 이미지 없이 좌표 렌더로 나가는 문서의 크롭 — 상한 없이 전부 base64로 쌓였다."""
    sizes = [_noise_png(dirs / "images" / f"c{n}.png", 200, n) for n in (1, 2, 3)]
    monkeypatch.setattr(layout_mod, "_FACSIMILE_MAX_TOTAL_BYTES", sizes[0] + sizes[1])
    notices: list[str] = []

    html = _render(dirs, _pages(3, crops=True), notices, facsimile)

    assert [len(data) for _kind, data in _inlined(html)] == sizes[:2]
    assert "3페이지 그림이 누락되었습니다" in html
    assert len(notices) == 1 and "그림 1개" in notices[0]


@pytest.fixture
def scanned(client, sample_pdf):
    jid = client.post(
        "/api/jobs", files={"file": ("a.pdf", sample_pdf, "application/pdf")},
    ).json()["job_id"]
    assert wait_done(client, jid)["status"] == "done"
    return jid, client.app.state.store.get(jid).dir


def test_download_says_when_images_were_left_out(client, scanned, monkeypatch):
    jid, job_dir = scanned
    url = f"/api/jobs/{jid}/document.html"
    whole = client.get(url)
    assert whole.status_code == 200 and "x-html-fallback" not in whole.headers
    assert "data:image/png;base64," in whole.text and "일부를 뺐습니다" not in whole.text

    # 상한을 넘지만 줄이면 들어간다 — 빠진 것이 없으니 표시도 없다
    page = next((job_dir / "pages").glob("page_*.png"))
    size = _noise_png(page, 800)
    monkeypatch.setattr(layout_mod, "_FACSIMILE_MAX_TOTAL_BYTES", size)
    shrunk = client.get(url)
    assert shrunk.status_code == 200 and "x-html-fallback" not in shrunk.headers
    assert "data:image/jpeg;base64," in shrunk.text

    monkeypatch.setattr(layout_mod, "_FACSIMILE_MAX_TOTAL_BYTES", 100)
    reduced = client.get(url)
    assert reduced.status_code == 200 and reduced.headers["x-html-fallback"] == "1"
    assert "일부를 뺐습니다" in reduced.text


def test_shrinking_takes_a_request_place(client, scanned, monkeypatch):
    """수백 쪽을 다시 인코딩하는 요청이 몰려도 공용 스레드풀을 다 쓰지 않는다."""
    from app.pipeline import derived

    jid, _job_dir = scanned
    url = f"/api/jobs/{jid}/document.html"
    monkeypatch.setattr(derived, "_export_request_limit", lambda: 0)
    assert client.get(url).status_code == 200
    monkeypatch.setattr(layout_mod, "_FACSIMILE_MAX_TOTAL_BYTES", 100)
    busy = client.get(url)
    assert busy.status_code == 503 and int(busy.headers["Retry-After"]) >= 1


def test_download_says_when_page_images_could_not_be_made(client, scanned, monkeypatch):
    import app.api as api_mod

    jid, _job_dir = scanned
    monkeypatch.setattr(api_mod, "_try_facsimile_pages", lambda *args, **kwargs: None)
    response = client.get(f"/api/jobs/{jid}/document.html")
    assert response.status_code == 200 and response.headers["x-html-fallback"] == "1"
    assert "페이지 이미지를 만들 수 없어" in response.text
