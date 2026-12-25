> 과거 구현 기록입니다. 현재 설치·운영은 [Unlimited-OCR-2](UNLIMITED_OCR_2.md)를 따르세요. 아래 엔진·명령은 현재 제품에서 지원하지 않습니다.

# OCR 엔진 벤치마크 — 절차와 후보 조사

## 벤치마크 실행

도구: `scripts/benchmark_ocr_engines.py` (사용법·단일 GPU 순차 실행 절차는
[benchmark_docs/README.md](../benchmark_docs/README.md) 참조).

측정값: 엔진/모델/문서명/페이지 수/전체 시간/초당 페이지/페이지 평균 시간/
Markdown 문자 수/표·수식·figure 수/warning 수/실패 페이지 수/peak VRAM/출력 경로.
ground truth 제공 시에만 normalized edit distance·CER·구조 일치도·figure IoU 추가.
**GT 없이 정확도 점수를 만들지 않는다** — 구조 집계는 존재 확인용이다.

**시간 측정 방식 (2026-10 변경)** — 예전 벤치마크는 잡 상태를 **2초 간격**으로 폴링한
벽시계였다. 몇 초 안에 끝나는 짧은 문서는 2초 단위로 양자화돼 엔진 사이 속도비가 수 배까지
틀릴 수 있었고(아래 2026-07-20 표의 Ovis 1.1 s/page가 그 값이다), 스택을 막 띄운 직후의
첫 문서는 vLLM 컴파일 시간을 포함했다. 지금은:

- 측정 전에 health의 `model_loaded`를 기다리고(`--model-wait`, 기본 1800초),
  endpoint마다 첫 PDF로 `--warmup N`번(기본 1, 0=끔) 돌리고 기록하지 않는다 — 콜드
  스타트(모델 준비·컴파일)를 결과에서 뺀다.
- 0.25초 간격으로 폴링해 `running` 관측 → 완료 관측을 **처리 시간**(`process_s`)으로 잰다.
  `s/page`(`avg_page_s`)는 이 처리 시간을 페이지 수로 나눈 값이다.
- 새 열: `upload_s`(업로드) · `queue_s`(대기열) · `process_s`(처리) ·
  `timing_resolution_s`(폴링 간격 = 오차 상한). 업로드·대기를 포함한 벽시계는 `total_s`로
  따로 남는다. 서버 쪽 잡 시각은 meta·`GET /api/jobs/{id}`의 `started_at`·`finished_at`
  (UTC ISO, 초 단위)으로도 볼 수 있다.

### 실측 (2026-07-20, RTX 5070 Ti 16GB · WSL2 · driver 591.86)

`scripts/benchmark_ocr_engines.py`로 **동일 입력·동일 절차**로 순차 측정한 결과다
(스택을 하나씩 기동 — 단일 GPU). 입력은 저장소에서 재생성 가능한 2종:

```bash
cd backend
uv run python ../scripts/make_sample_pdf.py <dir>/en-mixed.pdf            # 영문 2p (표·차트·수식표기)
uv run python ../scripts/make_sample_pdf.py <dir>/ko-report.pdf --korean  # 한국어 1p (표·수식·figure·각주)
```

| engine | doc | pages | total(s) | s/page | md chars | tables | formulas | figures | peak VRAM |
|---|---|---|---|---|---|---|---|---|---|
| ovis | en-mixed | 2 | 2.2 | **1.1** | 738 | 1 | 0 | 2 | 13,419MB |
| paddle | en-mixed | 2 | 6.8 | 3.4 | 733 | 1 | 0 | 2 | 8,893MB |
| ovis | ko-report | 1 | 2.1 | **2.1** | 579 | 1 | 2 | 1 | 13,419MB |
| paddle | ko-report | 1 | 12.1 | 12.1 | 587 | 1 | 2 | 1 | 10,079MB |

**⚠ 콜드 스타트를 시간에서 반드시 분리할 것**: OvisOCR2의 **첫 요청**은 vLLM
그래프 컴파일 때문에 2페이지에 40~43초가 걸린다(실측 42.8s). 위 표는 그 이후의
정상 상태 수치다 — 컨테이너를 새로 띄운 직후 한 번 측정하고 "20초/페이지"라고
적으면 20배 틀린 값이 된다(이 문서의 초판이 그 오류를 냈다). 지금은 `--warmup`이
이 첫 요청을 기록에서 뺀다.

**⚠ 위 표는 2초 폴링 시절 값이다**: 전체 시간이 2~12초인 1~2쪽 문서라 `total(s)`·
`s/page`의 해상도가 ±2초다. 특히 Ovis의 1.1 s/page는 폴링 간격보다 작은 값이라 믿을 수
없다 — 처리 속도 비교는 아래 25쪽 실문서 결과(Ovis 3.3 s/p, Paddle 17.6 s/p)를 쓰고,
GPU 호스트에서 새 측정 방식으로 다시 잰다.

### 한국어 텍스트 정확도 (같은 입력, 실측 출력 대조)

| 원문 | OvisOCR2 | PaddleOCR-VL-1.6 |
|---|---|---|
| 혼용된 | **훈련된** ✗ | 혼용된 ✓ |
| 한글 자모 ㄱㄴㄷ | **한국 자료 717** ✗ | 한글 자모 ㄱㄴㄷ ✓ |
| 硏究報告書 | 研究**报**告書 (간체 혼입) | 研究報告書 ✓ |
| 보존 | **보준** ✗ | 보존 ✓ |
| 표 셀 `1,234` | `1,234` ✓ | `1, 2 3 4` (숫자 사이 공백) |

→ **한국어 본문 정확도는 PaddleOCR-VL이 명확히 우수**하고, 표 셀의 숫자 붙임은
OvisOCR2가 정확하다. 두 엔진 모두 제목 계층·표 HTML·figure·각주 구조는 보존한다.
(숫자 공백은 이 합성 PDF의 CJK 폰트 자간 특성일 수 있어 실문서로 재확인 권장.)

### 실문서 검증 (2026-07-21, 저장소 내 실제 arxiv 논문 + 스캔 시뮬)

합성 샘플 외에 **실제 문서 유형**으로 확장 검증했다 (입력은 저장소에 있거나
재생성 가능):

| 문서 | 유형 | 엔진 | 결과 |
|---|---|---|---|
| `sample/2504.19874v1.pdf` (25p) | 영문 논문·**2단**·수식 밀집·긴 PDF | Ovis | done 82s(3.3s/p)·figure 27·실패 0 · **저자 블록 읽기순서·display/inline LaTeX·Lemma 구조 정확** |
| 〃 | 〃 | Paddle | done 441s(**17.6s/p**)·figure 14·실패 0 · 저자·초록·인라인 수식·2단 읽기순서 정확, 미지 라벨 경고 1(algorithm) |
| `sample/unlimited-ocr-paper.pdf` (14p) | 영문 논문·figure | Ovis / Paddle | done·실패 0 · figure 2~3 · 표 4 |
| `scan-ko.pdf` (`make_sample_pdf.py --scan`) | **스캔 시뮬**(텍스트 레이어 0·1.4° 기울임·노이즈·JPEG q55) | Ovis / Paddle | **제목·표·수식 구조는 정확**하게 OCR하지만 열화가 심한 CJK 줄은 오독(예: "ㄱㄴㄷ"→"그늘", "硏究報告書"→"컨혈갑"). 내장 텍스트 fallback이 아니라 진짜 OCR(텍스트 레이어 0) — 스캔 견고성의 한계를 보여준다 |

**다단(2-column) 읽기 순서**: OvisOCR2는 2504.19874의 2단 저자 블록·본문을 읽기
순서대로 평탄화하고 수식을 보존했다(발췌: `$$ D(p_X,B):=\inf\{…\} $$`,
`$I(x;y)=h(x)-h(x|y)$`). 실측 출력은 위 표의 판정 근거다.

**속도 격차(실문서에서 확대)**: 밀집 학술 텍스트에서 Ovis는 3.3s/p인데 Paddle은
블록별 layout+VL 비용으로 **~17s/p**까지 느려진다(14p 244s). 짧은/한국어 문서는
Paddle, 길고 밀집한 영문 문서는 Ovis가 유리하다는 앞의 결론이 실문서에서도 유지된다.

> ground truth가 없어 편집거리·CER은 계산하지 않았다(구조·읽기순서·수식 보존은
> 실측 출력 대조로 확인). 정량 정확도가 필요하면 정답 md를 만들어
> `--ground-truth`로 측정할 것.

## Apple Silicon 실측 — Unlimited-OCR (MLX · torch MPS)

**재는 방법 (Unlimited-OCR-2)**: 아래 표는 v1 모델의 기록이다. 지금 모델의 측정값은
[운영 문서](UNLIMITED_OCR_2.md#mlx-설정과-측정)에 있다. 다시 잴 때는
`scripts/benchmark_mlx.py`를 쓴다 — `sample/2504.19874v1.pdf` 1–8쪽을 앱과 같은 렌더·엔진 경로로
3회 돌려 TTFT, ms/token(중앙값·천 토큰별), s/쪽, MLX 피크·버퍼 풀, 프로세스 footprint, 쪽별 텍스트
레이어 잔존율을 낸다. 디코더나 mlx 버전을 바꾸기 전에 `--json before.json`, 바꾼 뒤에
`--json after.json --compare before.json`으로 돌린다. CPU 스레드 하나가 토큰마다 다음
계산을 띄우므로 다른 작업이 도는 머신에서는 느리게 나온다. 정확도는 이 도구가 아니라 `make test`의 torch 비교와
`make test-mlx-real`이 본다.

```bash
cd backend
.venv/bin/python ../scripts/require_hf_snapshot.py -- \
  .venv/bin/python ../scripts/benchmark_mlx.py --json before.json   # 8비트: --quant8, 단독 1쪽 경로: --single
```

**M4 Max · 조용한 머신 · 2026-10-02.** Apple M4 Max(16코어, 128 GB) · macOS 26.6.2 · mlx 0.32.3 ·
torch 2.10.0 · 고정 스냅샷 `ee63731b` · 코드 `fe2e7ca`. 입력은 `sample/2504.19874v1.pdf`(25쪽 2단
논문)를 앱 렌더(200 dpi)로 그린 페이지다. 다른 측정·빌드·테스트 없이 순차로 쟀다 — 머신에는
데스크톱 상주 프로세스만 돌았고(load average 1.8–4.5, 시작 전 GPU 유휴 확인), 로컬 LLM
서버(oMLX·LM Studio)는 모델을 올리지 않은 유휴 상태였다. 앱 엔진을 프로세스 안에서 직접
불렀다(HTTP 없음): 청크 수치는 `run_multi`/`run_single`, 문서 수치는 잡 워커(`jobs.Worker` →
`execute_job`: 렌더·OCR·충실도 게이트·병합)를 그대로 탄 값이다. 같은 설정의 반복은 ±1.5% 안에서
일치했고 출력은 매번 같았다.

- TTFT = 생성 시작 → 첫 토큰(비전 인코딩 + 프리필). 디코드 tok/s = (생성 토큰 − 1) ÷ (첫 토큰 →
  마지막 토큰). s/쪽 = 호출(또는 잡) 벽시계 ÷ 쪽 수.
- 품질 = 텍스트 레이어 대비 단어 재현율(3글자 이상 영단어의 순서 일치 — 2026-10-01 감사와 같은
  지표)과 앱 충실도 점수(`pipeline/fidelity.py`, 재처리 임계 0.70).
- 메모리: MLX 수치는 GB(10⁹ 바이트), 프로세스 RSS·phys_footprint(활성 상태 보기의 '메모리')는
  MB(2²⁰ 바이트).

### MLX 엔진 (`OCR_DEVICE=auto`/`mlx`, Apple Silicon 기본)

| 측정 | bf16 (기본) | 8비트 (`OCR_MLX_QUANT_BITS=8`) |
|---|---|---|
| 8쪽 청크 (1–8쪽, 프롬프트 2,189토큰, 3회) | 30.32–30.38 s = **3.79–3.80 s/쪽**, 8,366토큰, 288 tok/s, TTFT 1.02 s | 20.80–20.93 s = **2.60–2.62 s/쪽**, 8,371토큰, 427–430 tok/s, TTFT 1.02 s |
| 25쪽 잡 전체 (8/8/8/1쪽 청크, 렌더·충실도 게이트·병합 포함) | **96.3–96.4 s = 3.85 s/쪽** (OCR 94.4 s = 3.78 s/쪽), 충실도 재처리 0건 | **67.0 s = 2.68 s/쪽** (OCR 65.1 s = 2.60 s/쪽), 재처리 0건 |
| 1쪽 멀티 (캡 384토큰, 3회) | TTFT 0.14 s, 313 tok/s | TTFT 0.14 s, 468–469 tok/s |
| 단독 1쪽 (gundam 크롭, 프롬프트 1,517토큰 — per_page·충실도 재처리 경로, 5쪽) | 쪽당 2.86–4.50 s(627–1,110토큰), TTFT 0.62 s, 294–295 tok/s | — |
| 모델 준비 (로드 + 워밍업) | 1.8–2.0 s (가중치가 OS 페이지 캐시에 있을 때) · 8.8 s (외장 볼륨에서 다시 읽을 때) | 1.8–1.9 s |
| 파라미터 (MLX 활성 메모리) | 6.67 GB | 3.92 GB |
| MLX 할당 피크 | 8쪽 청크 8.27 GB · 단독 1쪽 8.58 GB | 8쪽 청크 5.52 GB |
| 프로세스 phys_footprint | 잡 사이 약 7,300 MB · 8쪽 청크 중 최고 약 10,050 MB · 최고치 11,540–11,620 MB(단독 1쪽 크롭 경로 — 로드 직후 워밍업이 이 경로를 돈다) | 잡 사이 4,660–4,760 MB · 8쪽 청크 중 약 7,520 MB · 워밍업 약 10,300 MB |
| 연속 잡 5회 (8쪽 PDF, `create_app` 서버 프로세스 하나 — 업로드는 TestClient로 프로세스 안에서, 포트 없음) | 잡당 30.97–31.11 s, RSS 로드 후 2,289 MB → 2,609/2,609/2,612/2,612/2,613 MB(첫 잡만 +320 MB), phys_footprint 6,968 → 7,286–7,330 MB, MLX 활성 6.67 GB 고정 | — |

- **품질**: 8쪽 청크 텍스트 레이어 재현율은 bf16·8비트·torch MPS(융합·비융합) 모두 0.9748로
  같다. 25쪽 전체는 bf16 0.9388 · 8비트 0.9388 · torch MPS 0.9386이고 앱 충실도 평균 0.995(최저
  0.978)로 재처리 임계 미달 쪽이 없다. 재현율이 낮은 쪽(16·17·21·13쪽, 0.77–0.82)은 모든 경로·청크
  크기에서 같아 표 내용 때문이다. 4비트는 arXiv 번호 2504를 2304로 읽어 지원하지 않는다(감사
  스파이크).
- **토큰 동일성**: MLX bf16은 torch MPS bf16과 토큰 단위로 같지 않다(1쪽 첫 분기 122번째
  토큰 — MPS의 fp16과 bf16끼리도 같은 지점에서 갈린다). 회귀 판정은 토큰 일치가 아니라
  유사도·재현율로 한다. fp32에서는 torch CPU와 로짓 상대오차 1e-5 수준으로 맞는다
  (`backend/app/vendor/unlimited_ocr_mlx/PROVENANCE.md`).
- 이번에 다시 재지 않은 항목(2026-10 개선 작업 중 측정): 생성 중 `cancel` 후 27 ms 안에
  반환(부분 출력 저장 포함), 4쪽 청크를 `MAX_LENGTH=4000`으로 잘랐을 때 앞 3쪽 유지 + 단독 1회
  15.3 s, 단독 1쪽 fp32 5.0 s.

### 청크 크기 (`PAGES_PER_CHUNK`) — 기본 8 유지

같은 25쪽 문서를 잡 경로 전체로 돌린 벽시계와 품질(재현율 · 앱 충실도 평균/최저). 출력이
결정적이라 반복 실행(MLX bf16 각 2회)은 같은 출력에 시간 차 0.1% 이내였다.

| 경로 | 4쪽 청크 | 8쪽 청크 (기본) | 12쪽 청크 |
|---|---|---|---|
| MLX bf16 | 93.1 s (3.72 s/쪽) · 0.9375 · 0.994/0.958 | 96.3–96.4 s (3.85 s/쪽) · 0.9388 · 0.995/0.978 | 99.9–100.0 s (4.00 s/쪽) · 0.9372 · 0.994/0.978 |
| MLX 8비트 | 65.0 s (2.60 s/쪽) · 0.9391 · 0.995/0.978 | 67.0 s (2.68 s/쪽) · 0.9388 · 0.995/0.978 | — |
| torch MPS | 234.6 s (9.38 s/쪽) · 0.9389 · 0.995/0.978 | 231.8 s (9.27 s/쪽) · 0.9386 · 0.995/0.978 | — |

- **결정: 기본값 8을 그대로 둔다.** 채택 기준(같은 품질에서 10% 넘게 빠름)을 넘는 값이 없다 —
  가장 큰 차이가 MLX 4쪽 청크의 3.4%(8비트 2.9%) 단축이고, torch MPS는 4쪽이 1.2% 느리며 MLX
  12쪽은 3.8% 느리다. 모든 조합에서 충실도 재처리가 0건이고 재현율 차이는 0.002 안이다.
- MLX 디코드는 이미지 토큰 문맥이 길수록 조금 느려진다(bf16 4쪽 프롬프트 1,097토큰 300 tok/s ·
  8쪽 2,189토큰 287 · 12쪽 3,281토큰 277). 청크당 TTFT는 쪽 수에 비례해(0.52 · 1.02 · 1.54 s)
  총합이 같다. torch MPS는 디스패치 바운드라 4쪽·8쪽 모두 116–119 tok/s다.
- 그래서 디바이스별 기본값도 두지 않는다 — compose·CPU·CUDA를 포함해 `PAGES_PER_CHUNK`
  미설정은 어디서나 8이다.

### 번역 PDF 내보내기와 PyMuPDF 프로세스 격리

25쪽 MLX 잡을 `scripts/mock_llm.py`의 결정적 목 번역(한글 의사 단어, 실제 영→한 길이비 0.4,
플레이스홀더 보존)으로 프로세스 안에서 번역한 뒤 `build_translated_pdf`(기본
`PDF_WORKER_MODE=process` — export 워커 프로세스)를 불렀다.

| 측정 | 결과 |
|---|---|
| 번역 PDF 빌드 (25쪽, 블록 181 교체 · 138 보존 · 60 재배치) | 8.17–8.22 s = **0.33 s/쪽** (첫 호출 8.36 s — export 워커 기동 포함) |
| 대조(dual) PDF | 0.06 s |
| MLX bf16 8쪽 청크 OCR 중에 빌드를 쉬지 않고 반복 | 디코드 290.2 / 289.9 tok/s (빌드 없음 288.1 / 288.1), 청크 30.2 s, 빌드는 건당 8.9–9.95 s(청크마다 4건 겹침) |

빌드 시간은 번역문 길이와 페이지 기하에 크게 좌우된다 — 위 8.2 s는 짧은(길이비 0.4) 번역이고
조판 시험 빈 페이지(trial page) 최적화 전 측정이다. 같은 25쪽 논문의 다른 조건(P4, 다른 작업과
겹친 머신이라 절대값은 참고용):

| 조건 | 빌드 |
|---|---|
| MLX 레이아웃 + 목 번역(길이비 0.4), export 워커 | 8.2 s = 0.33 s/쪽 |
| textlayer 레이아웃 + 길이를 보존하는 목 번역(verify_e2e), 서버 프로세스 안(inline) | 26 s = 1.0 s/쪽 (trial page 최적화 전 40 s) |
| 위 + CropBox≠MediaBox 스트레스 사본 | 144 s = 5.7 s/쪽 (최적화 전 200 s) |

`PDF_EXPORT_BUILD_TIMEOUT_S`(기본 900초)·`PDF_EXPORT_QUEUE_TIMEOUT_S`(30초)는 느린 쪽 조건으로
가늠한다 — 0.33 s/쪽을 기준으로 잡으면 긴 번역·CropBox 문서에서 대기열 503과 빌드 409를
예상하지 못한다.

예전 방식(서버 프로세스 안 빌드, `PDF_WORKER_MODE=inline`)은 같은 머신에서 디코드가 약
70 tok/s로 떨어졌다(2026-10 개선 작업 중 16쪽 측정: 289 → 70.1 / 69.1 tok/s, OCR 65.8 s →
275.6 s, TTFT 1.02 → 2.60 s). MuPDF 호출이 GIL을 쥔 채 돌아 디코드 루프가 토큰마다 GIL을
기다린 것이다(ARCHITECTURE §18).

### torch MPS 폴백 (`make dev-metal`, `OCR_DEVICE=metal`)

개선 전은 a9a4400 기본(2026-10-01 감사 측정), 지금은 벤더 P17(융합 MoE 기본)·P20(eager int 링
슬롯)·정적 ngram 창·ObjC 오토릴리스 풀이 들어간 기본값이다. 세 구성의 출력은 토큰 단위로 같다
(8쪽 청크 8,372토큰·1쪽 801토큰이 a9a4400 출력과 일치하고, 캡 실행은 그 앞부분과 같다).

| 측정 | 개선 전 (a9a4400) | **지금 기본** (P17+P20) | `OCR_MOE_FUSED=0` (P18+P20) |
|---|---|---|---|
| 1쪽 캡 384토큰 (웜) | 50.6 tok/s | **99.3–100.9 tok/s** (TTFT 0.32 s) | 59.2–60.1 tok/s |
| 1쪽 무제한 (801토큰) | 30.5 tok/s · 27.2 s (콜드 프로세스) | 110.1–110.9 tok/s · 7.7 s (웜) | — |
| 8쪽 청크 캡 320토큰 | 34.2 tok/s | 95.8–96.7 tok/s | 53.9–54.7 tok/s |
| 8쪽 청크 무제한 | 272.2 s = 34.0 s/쪽 · 31.2 tok/s (콜드 프로세스) | **72.2–73.1 s = 9.03–9.13 s/쪽** · 119–120 tok/s · TTFT 2.24 s | 131.4–131.8 s = 16.4–16.5 s/쪽 · 65 tok/s |
| 25쪽 잡 전체 (8쪽 청크) | — (외삽 약 850 s) | **231.8 s = 9.27 s/쪽** (OCR 229.9 s), 재처리 0건 | — |
| 로드 · 직후 메모리 (할당 / 드라이버) | 2.1–2.4 s · 6,363 / 7,280 MB | 2.1–2.2 s · 6,363 / 7,112 MB | 2.5 s · 6,363 / 7,272 MB |
| 드라이버 메모리 피크 (1쪽 첫 실행 · 8쪽 청크) | 12.2 GB · 9.98 GB | 12,044 MB · 9,822 MB | 12,204 MB · 9,982 MB |
| 프로세스 RSS 증가 (첫 실행 · 웜 384토큰 실행당) | — | +293 MB · +1.5–4.5 MB | +290 MB · +1.7–4.4 MB |

- 지금 기본은 개선 전보다 8쪽 청크가 3.7배, 1쪽 캡이 2.0배 빠르다. `OCR_MOE_FUSED=0`은
  지금 기본보다 8쪽 청크가 1.8배 느리다 — 레이어당 GPU→CPU 동기화가 남는 P18 경로다.
- RSS 증가 행의 개선 전 값은 감사에 없다. 개선 작업 중 다른 작업과 경합하며 잰 값은 첫 실행
  +1,405 MB, 웜 실행당 +9.5–12.9 MB였다.
- 웜 실행 뒤 `torch.mps.driver_allocated_memory`에 보이는 +1.6 GB는 Metal 내부의 회수
  가능 캐시라 phys_footprint에 잡히지 않고 늘지 않는다.
- `OCR_FAST_DECODE=0`(HF generate 폴백)은 토큰 동일, 웜 61 tok/s(개선 작업 중 측정).
- `OCR_SDPA=1`(P16 옵트인)은 M4 Max에서 15–28% 빠르지만 출력이 비트 동일하지 않다 —
  기본은 eager.
- 같은 8쪽 청크를 MLX는 3.8 s/쪽(8비트 2.6 s/쪽)에 처리한다 — Apple Silicon 기본이 MLX인
  이유다.

## 확정 엔진 요약

| | Unlimited-OCR (유지) | OvisOCR2 | PaddleOCR-VL-1.6 |
|---|---|---|---|
| 모델 | baidu/Unlimited-OCR 3.3B MoE | ATH-MaaS/OvisOCR2 0.9B | PaddlePaddle/PaddleOCR-VL-1.6 0.9B |
| 라이선스 | MIT | Apache-2.0 | Apache-2.0 |
| 실행 | in-process torch(CPU·CUDA·MPS) · in-process MLX(Apple Silicon) | vLLM 0.22.1 sidecar | paddle 3.3.1 sidecar |
| 강점 | 멀티페이지 문맥·토큰 스트리밍 | 페이지 정밀 파싱·figure bbox | 한국어·layout 블록·읽기 순서 |
| layout | full (그라운딩 토큰) | figure_only | full (블록+순서) |
| 16GB 적합성 | 검증됨 (~7GB) | 여유 큼 (util 0.80) | 여유 큼 |

## 후보 조사 (구현 제외 — 2026-07-20 공식 소스 기준)

| 후보 | 크기/라이선스 | CUDA·Blackwell | 16GB BF16 | 한국어 근거 | bbox/layout | 통합 비용 | 판정 |
|---|---|---|---|---|---|---|---|
| `zai-org/GLM-OCR` | 1.33B(safetensors)/MIT | 공식 언급 없음 | 여유 (~2.7GB) | HF 태그에 `ko` (본문 근거·벤치 없음) | 모델 자체 bbox 없음 — 별도 PP-DocLayoutV3 2단 파이프라인 | 높음 (vLLM nightly + transformers git HEAD 요구) | **제외** — OmniDocBench 1위(94.62)지만 bbox가 Paddle layout 의존이라 PaddleOCR-VL과 역할 중복, 스택이 nightly 의존 |
| `baidu/Qianfan-OCR` | 4.74B/Apache-2.0 | A100 벤치만, Blackwell 언급 없음 | **빠듯** (~9.5GB 가중치 + thinking 16K KV + 4K 비전) | 없음 ("192 languages"에 한국어 미명명) | Layout-as-Thought — 좌표 형식 미문서화 | 중간 (trust_remote_code) | **제외** — 16GB 헤드룸 부족, 공식 저비트 경로 없음 |
| `deepseek-ai/DeepSeek-OCR-2` | 3.39B/Apache-2.0 | **공식 스택이 CUDA 11.8 + torch 2.6 + 커스텀 vllm-0.8.5 wheel — sm_120 불가** | 여유 (~6.8GB, 돌릴 수 있다면) | 없음 | grounding 프롬프트 존재하나 출력 형식 미문서화 | 높음 (레거시 고정 스택) | **제외** — Blackwell 공식 경로 부재가 결정적 |
| `rednote-hilab/dots.mocr` | 3.04B/MIT | cu128/cu130 스택 권장 (사실상 Blackwell 가능, 공식 RTX50 언급은 없음) | 여유 (~6.1GB) | 없음 (showcase에 한국어 부재) | **가장 우수** — 페이지 JSON(11개 카테고리+bbox+content) | 중저 (vLLM 0.11+ 통합, trust_remote_code) | **제외** — olmOCR-bench 83.9로 매력적이나 한국어 근거가 전무해 이번 목적(한국어 문서) 대비 이점 불명확. 차기 후보 1순위 |

공통 결론: 네 후보 모두 "공식 Blackwell 지원 + 한국어 근거 + 16GB 여유"를 동시에
만족하지 못한다. OvisOCR2(페이지 파싱·figure)와 PaddleOCR-VL-1.6(한국어·layout)의
역할을 명백히 대체하는 후보가 없어 구현 범위에 추가하지 않았다.
"지원 완료"로 표기된 엔진은 fake/unlimited/textlayer/ovisocr2/paddleocr_vl 5종뿐이다
(unlimited는 torch 구현과 Apple Silicon용 MLX 구현 두 가지 — `OCR_DEVICE`로 고른다).
