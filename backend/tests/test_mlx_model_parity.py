"""V2 prompt/image parity and the real-weight gate; full SR-SWA arithmetic is test_unlimited2_sparse.py.

실가중치 게이트(OCR_MLX_REAL_TESTS=1, make test-mlx-real)는 앱의 UnlimitedMLXEngine으로 8쪽 청크와
타일 단독 1쪽을 돌려 tests/fixtures/mlx-golden의 기준 토큰과 비교한다(출처는 각 파일의 origin).

- 잡는 것: 큰 수치 결함(어텐션 헤드 순서 등), 깨진 단독 1쪽 경로, 빠지거나 두 번 나온 본문, 쪽을 넘는
  n-gram 이력(기준 문서는 5쪽과 6쪽에 같은 문장이 있다), 풀리지 않는 버퍼 풀.
- 못 잡는 것: top-16 창·top-12 블록·라우팅 편향 같은 작은 라우팅 결함. 실가중치에서는 정상 구현끼리의
  차이에 묻힌다 — torch와의 fp32 비교(test_unlimited2_sparse.py)만 본다. 속도는 여기서 단언하지
  않는다(scripts/benchmark_mlx.py).
"""

import hashlib
import importlib.util
import json
import os
import random
import re
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw
from app.vendor.unlimited_ocr_mlx.processing import prepare_multi, prepare_single


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        # Real special-token boundaries, with deterministic ordinary test tokens.
        result = []
        while text:
            if text.startswith("<PAGE>"):
                result.append(128827)
                text = text[6:]
            else:
                result.append(10 + ord(text[0]))
                text = text[1:]
        return result


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("washed", [False, True])
def test_v2_prompt_tokens_and_image_masks(tmp_path, single, washed):
    torch = pytest.importorskip("torch")
    from app.vendor.unlimited_ocr2.modeling_unlimitedocr import _uocr_build_inputs

    paths = []
    for i in range(1 if single else 2):
        p = tmp_path / f"p{i}.png"
        image = Image.new("RGB", (800, 1000), "white" if washed else (127, 150, 210))
        if washed:
            ImageDraw.Draw(image).rectangle((100, 100, 699, 139), fill=(80, 80, 80))
        image.save(p)
        paths.append(p)
    tok = Tokenizer()
    got = (
        prepare_single(tok, "<image>Multi page parsing.", paths[0])
        if single
        else prepare_multi(tok, "<image>Multi page parsing.", paths, image_size=1024)
    )
    for path, original in zip(paths, got.images):
        with Image.open(path) as source:
            assert original.tobytes() == source.convert("RGB").tobytes()
    if washed:
        assert got.global_views.min() == -1.0
    originals_before_native = [image.tobytes() for image in got.images]
    ids, imgs, mask, spatial = _uocr_build_inputs(
        tok,
        "<PAGE><image>" * len(paths) + "Multi page parsing.",
        got.images,
        crop_mode=single,
    )
    assert [image.tobytes() for image in got.images] == originals_before_native
    np.testing.assert_array_equal(got.input_ids, ids.numpy())
    np.testing.assert_array_equal(got.images_seq_mask, mask.numpy())
    np.testing.assert_array_equal(got.images_spatial_crop, spatial.numpy())
    # Upstream quantizes preprocessing to bf16 before device placement.
    expected = imgs[1].float().permute(0, 2, 3, 1).numpy()
    quantized = torch.from_numpy(got.global_views).to(torch.bfloat16).float().numpy()
    np.testing.assert_array_equal(quantized, expected)


def test_config_rejects_old_model():
    from app.vendor.unlimited_ocr_mlx.config import TextConfig

    with pytest.raises(ValueError, match="DASH"):
        TextConfig.from_hf({"use_mla": False})
    cfg = json.loads(
        (Path(__file__).parent / "fixtures/unlimited2-config.json").read_text()
    )
    assert TextConfig.from_hf(cfg).sparse_attention_config["page_token_id"] == 128827


# ── 실가중치 게이트 ────────────────────────────────────────────

REPO = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).parent / "fixtures/mlx-golden"
PAGE, EOS = 128827, 1
# 지표별 (하한, 상한). 주석은 M4 Max 실측: 정상 구현(bf16·8비트) / 3쪽의 가장 긴 문단에 만든 결함.
PAGE_LIMITS = {
    "cer": (0.0, 0.02),  # 0 / 0.30
    "length_ratio": (0.97, 1.03),  # 1.0 / 중복 1.30, 유실 0.70
    "repeat_rise": (-1.0, 0.02),  # 0 / 중복 0.22 — 40자 조각이 되풀이되는 비율의 증가
    "containment_drop": (-1.0, 0.01),  # 0 / 유실 0.30
    "copied_blocks": (0, 0),  # 0 / 중복 1 이상 — 짧은 수식처럼 CER에 묻히는 중복도 잡는다
    # 4 / 유실 217 (좌표는 0~999). 같은 글을 다른 단위로 묶은 정상 출력도 넘긴다: 1쪽만 따로 돌리면
    # torch와 MLX가 함께 11블록을 9블록으로 묶어 247이 된다. 다른 칩·mlx에서 이 값만 걸리면 묶음을 본다.
    "box_shift": (0, 10),
}
# 블록 종류는 실행 전체로 센다 — 블록이 9개인 쪽에서는 image/chart 하나만 달라도 0.89다.
RUN_LIMITS = {"same_types": (0.90, 1.0)}
# bf16 0.0022·0.25, 8비트 0.0027·0.50 / 어텐션 헤드 순서를 뒤집으면 0.81·35, n-gram 이력이 쪽을 넘으면
# 0.0023·inf(금지된 토큰의 로짓이 -inf)
FORCED_LIMITS = {"mismatch_share": (0.0, 0.01), "largest_gap": (0.0, 2.0)}
# 디코드 중(텍스트가 나올 때마다) 잰다 — 비전·프리필은 정상 구현도 버퍼를 잠깐 더 쓴다. 돌려준 버퍼가
# footprint에서 빠지기까지 0.1초쯤 걸려서 footprint는 첫 텍스트 0.5초 뒤부터 본다.
# 풀 0.10, 증가는 8쪽 청크 1.0·단독 1쪽 0.5(대부분 KV 캐시) / 재작성 전 디코더 34.7·약 34
MEMORY_LIMITS = {"pool_gb": (0.0, 0.5), "footprint_growth_gb": (-100.0, 1.5)}
FOOTPRINT_SETTLE_S = 0.5


def _script(name):
    spec = importlib.util.spec_from_file_location(f"_parity_{name}", REPO / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    path = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = path
    return module


def _outside(metrics, limits, where):
    """상한·하한을 벗어난 지표 — NaN도 벗어난 것으로 본다."""
    return [
        f"{where}: {key}={metrics[key]:.4f} (허용 {low}~{high})"
        for key, (low, high) in limits.items()
        if not low <= metrics[key] <= high
    ]


def _blocks(raw):
    from app.engine.postprocess import _BLOCK

    return [(m[1], [int(n) for n in re.findall(r"\d+", m[3])]) for m in _BLOCK.finditer(raw)]


def _nearest(box, blocks):
    """box에 가장 가까운 블록 → (좌표 차의 최댓값, 종류)."""
    return min(((max(abs(x - y) for x, y in zip(box, other)), kind) for kind, other in blocks), default=(999, None))


def _page_metrics(golden, got, truth):
    """v2 원출력 한 쪽을 기준과 비교한다 — truth는 PDF 텍스트 레이어."""
    from app.engine.postprocess import _BLOCK
    from app.pipeline.fidelity import containment, normalize

    def repeats(text, size=40):
        grams = [text[i:i + size] for i in range(len(text) - size + 1)]
        return 1 - len(set(grams)) / len(grams) if grams else 0.0

    a, b = (normalize(_BLOCK.sub("\n", raw)) for raw in (golden, got))
    truth, found = normalize(truth), _blocks(got)
    distinct = {(kind, tuple(box)) for kind, box in found}
    edits = 0 if a == b else _script("benchmark_ocr_engines").edit_distance(a, b)
    return {
        "cer": edits / max(1, len(a)),
        "length_ratio": len(b) / max(1, len(a)),
        "repeat_rise": repeats(b) - repeats(a),
        "containment_drop": containment(truth, a) - containment(truth, b),
        "copied_blocks": len(found) - len(distinct),
        "box_shift": max((_nearest(box, found)[0] for _, box in _blocks(golden)), default=0),
    }


def _same_types(golden_pages, got_pages):
    """가장 가까운 블록의 종류가 같은 기준 블록의 비율 (실행 전체)."""
    pairs = [(_blocks(a), _blocks(b)) for a, b in zip(golden_pages, got_pages)]
    same = sum(_nearest(box, found)[1] == kind for wanted, found in pairs for kind, box in wanted)
    return same / max(1, sum(max(len(wanted), len(found)) for wanted, found in pairs))


def _text_problems(golden_pages, got_pages, truth, where="쪽"):
    if len(golden_pages) != len(got_pages):
        return [f"{where}: 쪽 수 {len(got_pages)} (기준 {len(golden_pages)})"]
    problems = _outside({"same_types": _same_types(golden_pages, got_pages)}, RUN_LIMITS, where)
    for number, pages in enumerate(zip(golden_pages, got_pages, truth, strict=True), 1):
        problems += _outside(_page_metrics(*pages), PAGE_LIMITS, f"{where} {number}")
    return problems


def _synthetic_pages():
    """글자 약 2,000자짜리 두 쪽 — 블록마다 다른 문장."""
    rng = random.Random(0)
    pages = []
    for _ in range(2):
        blocks = []
        for row in range(8):
            words = " ".join("".join(rng.choices("abcdefghijklmnop", k=5)) for _ in range(50))
            kind = "title" if row == 0 else "text"
            blocks.append(f"<BLOCK>{kind}[80, {100 * row + 20}, 900, {100 * row + 110}]<FORK>{words}\n")
        pages.append(blocks)
    return pages


@pytest.mark.parametrize(("defect", "caught_by"), [
    (None, set()),
    ("page twice", {"cer", "length_ratio", "repeat_rise", "copied_blocks", "same_types"}),
    ("paragraph twice", {"cer", "length_ratio", "repeat_rise", "copied_blocks"}),
    ("short block twice", {"copied_blocks"}),
    ("paragraph lost", {"cer", "length_ratio", "containment_drop", "box_shift"}),
    ("box moved", {"box_shift"}),
    ("types changed", {"same_types"}),
])
def test_text_gate_catches_gross_defects(defect, caught_by):
    """게이트 자체의 계약 — 가중치 없이 돈다. 실출력으로 잰 값은 PAGE_LIMITS의 주석이다."""
    pages = _synthetic_pages()
    truth = [re.sub(r"<.*?>", " ", "".join(page)) for page in pages]
    if defect == "short block twice":
        pages[0].append("<BLOCK>equation[80, 910, 900, 930]<FORK>a = b + c\n")
    golden = ["".join(page) for page in pages]
    first = list(pages[0])
    if defect == "short block twice":
        first.append(first[-1])
    elif defect == "page twice":
        first *= 2
    elif defect == "paragraph twice":
        first.insert(4, first[3])
    elif defect == "paragraph lost":
        del first[3]
    elif defect == "box moved":
        first[3] = first[3].replace("[80,", "[91,")
    elif defect == "types changed":
        first = [block.replace("<BLOCK>text", "<BLOCK>table") for block in first]
    problems = _text_problems(golden, ["".join(first), golden[1]], truth)
    assert {re.search(r"(\w+)=", problem)[1] for problem in problems} == caught_by, problems


def test_text_gate_catches_a_missing_page():
    golden = ["".join(page) for page in _synthetic_pages()]
    assert _text_problems(golden, golden[:1], [""] * 2)


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    """앱 엔진(실가중치)과 앱 렌더러가 그린 기준 문서 1~8쪽 — 이 파일의 실가중치 테스트가 함께 쓴다."""
    if os.environ.get("OCR_MLX_REAL_TESTS") != "1":
        pytest.skip("OCR_MLX_REAL_TESTS=1 enables real Apple Silicon inference")
    import pymupdf

    from app.config import Settings
    from app.engine.unlimited_mlx import UnlimitedMLXEngine
    from app.pipeline.pdf import render_pdf_pages

    settings = Settings(device="mlx", mlx_quant_bits=int(os.environ.get("OCR_MLX_QUANT_BITS") or 0))
    golden = [json.loads(path.read_text()) for path in sorted(GOLDEN.glob("*.json"))]
    pdf = REPO / golden[0]["document"]
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    assert {item["document_sha256"] for item in golden} == {digest}, "기준을 만든 PDF와 다르다"
    images = render_pdf_pages(pdf, tmp_path_factory.mktemp("pages"), settings.render_dpi,
                              settings.max_pages, only_pages=set(range(1, 9)))
    with pymupdf.open(pdf) as doc:
        truth = [doc[i].get_text() for i in range(8)]
    engine = UnlimitedMLXEngine(settings)
    engine.load()

    import mlx.core as mx

    mx.clear_cache()
    bench = _script("benchmark_mlx")
    return SimpleNamespace(engine=engine, images=images, truth=truth, bench=bench,
                           golden={item["mode"]: item for item in golden},
                           loaded_gb=bench.phys_footprint_gb())


def _run(real, golden, out, sink=None, cancel=None):
    """기준 파일의 쪽을 그 모드로 앱 엔진에 넣는다 → GenerationResult."""
    from app.engine.base import NullSink

    images = [real.images[page - 1] for page in golden["pages"]]
    sink, cancel = sink or NullSink(), cancel or threading.Event()
    if golden["mode"] == "single":
        real.engine.run_single(images[0], out, sink, cancel)
    else:
        real.engine.run_multi(images, out, sink, cancel)
    return real.engine.last_generation


@pytest.mark.parametrize("mode", ["multi", "single"])
def test_real_pages_match_the_golden_text(real, tmp_path, mode):
    """자유 생성 — 쪽별 본문·상자와 실행 중 메모리. 토큰 id는 비교하지 않는다(정상 구현끼리도 다르다)."""
    from app.engine.postprocess import _split_multi_pages, decode_outputs

    golden = real.golden[mode]
    settings = real.engine._settings
    assert (golden["revision"], golden["dpi"]) == (settings.model_revision, settings.render_dpi)
    memory = real.bench.MemorySampler()
    result = _run(real, golden, tmp_path / "out", SimpleNamespace(on_text=lambda text: memory.sample()))
    settled = memory.samples[0][0] + FOOTPRINT_SETTLE_S
    usage = {"pool_gb": max(pool for _, pool, _ in memory.samples),
             "footprint_growth_gb": max(gb for at, _, gb in memory.samples if at >= settled) - real.loaded_gb}
    pages = [
        _split_multi_pages(decode_outputs(real.engine._tokenizer, ids))
        for ids in (golden["ids"], result.token_ids)
    ]
    truth = [real.truth[page - 1] for page in golden["pages"]]
    print(mode, len(result.token_ids), "tokens", usage)  # -rP로 여유를 본다
    print(mode, "same_types", round(_same_types(*pages), 4))
    for number, page in enumerate(zip(*pages, truth), 1):
        print(mode, number, {key: round(value, 4) for key, value in _page_metrics(*page).items()})

    ending = (result.prompt_length, result.finish_reason, result.token_ids.count(PAGE))
    assert ending == (golden["prompt_tokens"], "eos", len(golden["pages"]))
    problems = _text_problems(*pages, truth, where=f"{mode} 쪽") + _outside(usage, MEMORY_LIMITS, mode)
    assert not problems, "\n".join(problems)


def _force(monkeypatch, golden):
    """생성 루프가 golden의 토큰을 그대로 따라가게 하고, 스텝마다 [argmax가 기준과 다른가, 로짓 차]를 모은다.

    루프의 토큰 선택(generation._pick)만 바꾸므로 프롬프트·캐시·선행 실행·EOS 금지·n-gram 금지는
    제품 그대로다. n-gram 금지가 걸리면 루프가 같은 로짓 배열로 다시 고르므로 그 스텝을 덮어쓴다."""
    import mlx.core as mx

    from app.vendor.unlimited_ocr_mlx import generation

    ids = golden["ids"][:golden.get("torch_fp32_steps")]
    torch_top = golden.get("torch_fp32_argmax", {})
    pick, rows, last = generation._pick, [], [None]

    def forced(logits, *guard):
        if logits is last[0]:
            rows.pop()
        last[0], step = logits, len(rows)
        top = pick(logits, *guard)[0]
        if step >= len(ids):  # 선행 실행이 마지막 토큰 뒤를 한 번 더 묻는다
            rows.append(mx.zeros(2))
            return mx.array([EOS], mx.int32)
        want = torch_top.get(str(step), ids[step])
        scores = logits[0].astype(mx.float32)
        rows.append(mx.stack([(top != want).astype(mx.float32), scores[top] - scores[want]]))
        mx.async_eval(rows[-1])
        return mx.array([ids[step]], mx.int32)

    monkeypatch.setattr(generation, "_pick", forced)
    return ids, rows


def test_real_forced_tokens_stay_close_to_torch(real, tmp_path):
    """기준 토큰을 강제했을 때 스텝별 argmax와 로짓 차 — 자유 생성에서는 첫 갈림 뒤를 비교할 수 없다."""
    steps = []
    for mode, golden in real.golden.items():
        with pytest.MonkeyPatch.context() as patch:
            ids, rows = _force(patch, golden)
            result = _run(real, golden, tmp_path / mode)
        assert result.token_ids[:len(ids)] == ids
        steps.append(np.array([np.array(row) for row in rows[:len(ids)]]))
        print(mode, len(ids), "steps,", int(steps[-1][:, 0].sum()), "mismatches, gap", steps[-1][:, 1].max())
    table = np.concatenate(steps)
    metrics = {"mismatch_share": table[:, 0].mean(), "largest_gap": table[:, 1].max()}
    problems = _outside(metrics, FORCED_LIMITS, "forced")
    assert not problems, "\n".join(problems)


def test_real_cancel_keeps_the_partial_text(real, tmp_path):
    from app.engine.base import NullSink

    cancel = threading.Event()

    class CancelOnText(NullSink):
        def on_text(self, text):
            cancel.set()

    golden = real.golden["single"]
    result = _run(real, golden, tmp_path / "out", CancelOnText(), cancel)
    assert result.finish_reason == "stop"
    assert 0 < len(result.token_ids) < len(golden["ids"]) // 2


def test_real_mlx_checkpoint_when_requested(real, tmp_path):
    from app.engine.base import NullSink

    path = tmp_path / "real.png"
    image = Image.new("RGB", (640, 640), "white")
    ImageDraw.Draw(image).text((40, 40), "Unlimited OCR 2", fill="black", font_size=36)
    image.save(path)
    text = real.engine.run_multi([path], tmp_path / "result", NullSink(), threading.Event())
    assert real.engine.loaded and "OCR" in text
    assert real.engine.capabilities().model_id == "baidu/Unlimited-OCR-2"
