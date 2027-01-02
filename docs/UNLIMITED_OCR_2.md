# Unlimited-OCR-2 운영 및 검증

설치·장치 선택은 이 문서를, 작업 저장과 번역 버전·복구는 [서비스 구조](SERVICE_ARCHITECTURE.md)를 따른다.

## 고정 배포물

- 모델: `baidu/Unlimited-OCR-2`
- 코드·토크나이저·safetensors revision: `c14071b549f4fcab10909f3c4acc6a2edb366947`
- CUDA는 공식 `sglang-0.5.20.dev13+g75b9b06b02` 휠에서 만든 OCR 전용 빌드 `1ocr`을 사용한다.
- 원본 SHA-256은 `576c71dab3cacad843f6870739494e13b2e8169a69cc038f84395d6503e801ea`다.
- 설치할 휠의 SHA-256은 [검토한 해시](../services/unlimited_ocr2/audit-policy.json)와 [서비스 잠금 파일](../services/unlimited_ocr2/requirements.lock)에 고정한다.
- Python 3.12. nvcc wheel의 toolkit을 `CUDA_HOME`으로 지정하고 JIT 링크용 `lib64`/`libcudart.so` 경로를 이미지에서 구성한다.
- 이미지 digest와 전체 Python 의존성 해시는
  `services/unlimited_ocr2/Dockerfile`, `requirements.lock`에 고정했다.
- 공식 wheel의 torch 2.13 / torchaudio 2.11 의존성 충돌은 `overrides.txt`로
  torch를 공식 OCR 버전에 유지한다. 오디오 추론은 이 서비스에서 사용하지 않는다.
- CUDA의 torchvision은 torch 2.13.0과 짝이 맞는 0.28.0이다. 이미지 빌드에서 `uv pip check`로 확인한다.

출처: [공식 모델 배포](https://huggingface.co/baidu/Unlimited-OCR-2/tree/c14071b549f4fcab10909f3c4acc6a2edb366947).
원격 코드를 실행하는 대신 CPU·Metal은 저장소의 검토 가능한 벤더 코드를 읽는다.
SGLang은 고정 wheel의 모델 구현을 사용한다.

## Dependency audit

백엔드와 CUDA 서비스는 filelock 4.3.0과 opentelemetry-api 1.45.2를 사용한다.
두 잠금 파일에 같은 하한을 검사한다. torch·transformers·MLX와 모델 리비전은 유지한다.
백엔드의 [Pillow 13.0.0 보안 수정](https://pillow.readthedocs.io/en/stable/releasenotes/13.0.0.html)에는
native storage 재사용과 JPEG 디코더 오버플로 수정이 포함된다.

[CI #186](https://github.com/Chedrian07/PDF-OCR-Translator/actions/runs/49489428657/job/152352136214)에서
공식 휠의 `orjson 3.13.0`에 수정 버전이 제시되지 않은 권고 4건이 보고됐다.
[빌드 도구](../services/unlimited_ocr2/ocr_wheel.py)가 공식 휠의 URL·모델 리비전·SHA-256·
패키지 이름과 버전을 확인한 후 SGLang의 JSON 호출 및 FastAPI 응답 클래스를
[msgspec 어댑터](../services/unlimited_ocr2/ocr_json.py)로 전환한다. 모델 코드, 수치 커널,
상위 패키지 버전과 라이선스는 유지한다. 변경한 파일에 표시를 남기고 휠의 `RECORD`를 다시 계산한다.

OCR에서 사용하지 않는 Outlines와 그 하위 DiskCache도 설치 대상에서 제외했다.
2026년 11월 30일 만료된 DiskCache 감사 예외는 제거했다. 런처는 `--grammar-backend none`과
`--disable-outlines-disk-cache`를 유지한다. 이 빌드는 고정된 OCR 서비스 전용이며
Outlines 기반의 문법 제약 생성은 지원하지 않는다.

`make audit`와 CI는 같은 원본으로 휠을 다시 빌드하고 설치용 해시와 대조한다.
SGLang의 정확한 버전은 OSV에서 검사하고 나머지 200개 패키지는 해시가 포함된 잠금
파일로 PyPI에서 검사한다. CUDA 감사는 두 단계 모두 `--strict`이고, 수용한 권고는 아래 두 건뿐이다.

- CVE-2026-137940: Pillow 13.0.0의 `ImageMath` 정수 나눗셈 크래시. 수정판이 아직 없다.
- CVE-2026-145808: Transformers 5.12.1의 `transformers serve` 명령 결함. SGLang 휠이 이 버전을
  요구해 올릴 수 없다.

서비스는 두 기능을 쓰지 않는다. 수용은 [감사 스크립트](../scripts/audit_unlimited_ocr2.py)에 적은
버전에만 적용되며, 잠금의 버전이 바뀌거나 2027년 4월 1일이 되면 감사가 실패한다. 그때 다시 판단한다.
감사에만 해당하는 설정이라 서비스 이미지는 바뀌지 않는다.

휠 원본이나 어댑터를 갱신할 때는 저장소 루트에서
`python3 services/unlimited_ocr2/ocr_wheel.py --relock`으로 후보 잠금을 만든다.
변경 내용과 실제 OCR 결과를 검토하고 `audit-policy.json`에 새 빌드 해시를 반영한다.

**기존 CUDA 서비스는 이미지를 다시 빌드하고 재시작해야 이 변경이 적용된다.**
`/server_info`의 버전은 원본과 같으므로 빌드 구분에는 설치 검사를 사용한다.
Compose에서는 아래 기동 후 `docker compose --profile cuda exec -T unlimited-ocr2 python /srv/check_install.py`로
확인한다. 로컬 환경에서는 같은 버전의 원본 휠이 남지 않도록 아래의 `--reinstall-package sglang`을 포함해 다시 설치한다.

## 실행

두 웹 서비스가 `ocr-data:/data`와 `hf-cache-v2:/data/hf`를 공유한다. 같은 프로젝트 안에서
전환하며, 실행 중인 작업이 끝날 때까지 기다린 후 기존 웹 서비스를 먼저 멈춘다. 한 번에
웹 서비스 하나만 기동한다. 모델 이름은 명령행에 따로 쓰지 않아도 CUDA 의존성으로 시작한다.

```bash
cp -n .env.example .env
# CPU에서 CUDA로 전환
python3 scripts/check_cuda_environment.py
docker compose stop ocr-cpu
docker compose --profile cuda up -d --build ocr-cuda
docker compose --profile cuda exec -T unlimited-ocr2 python -c 'import torch; print(torch.cuda.get_device_name(0))'
curl -fsS http://127.0.0.1:8001/api/health
```

`GPU_DEVICE`는 PCI 버스 순서의 GPU 번호 한 개 또는 고유한 NVIDIA GPU UUID로 지정한다.
셸 값이 없으면 사전 점검 도구와 벤치마크, Compose가 프로젝트의 `.env`를 읽고, 미지정 시 0이다.
`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES`는 실제 추론을 맡은 `unlimited-ocr2`에
설정한다. 프로세스 내부의 장치 0은 선택한 카드다. 기동 로그는
`docker compose --profile cuda logs -f unlimited-ocr2`로 확인한다. `/api/health`의
`model_loaded`, `runtime`, `model_revision`을 확인하고 카드 이름은 위의 exec 명령으로 확인한다.
CPU 웹 메모리 기본값은 24g, CUDA 웹 메모리 기본값은 16g다. 이 값은 호스트 RAM 상한이다.

```bash
# CUDA에서 CPU로 전환
docker compose --profile cuda stop ocr-cuda unlimited-ocr2
docker compose up -d --build ocr-cpu
curl -fsS http://127.0.0.1:8000/api/health
```

```bash
# Apple Silicon: MLX 기본, 명시적 torch Metal도 동일 모델
make setup-mlx
make dev
OCR_DEVICE=metal make dev
```

### MLX 설정과 측정

Apple M4 Max(128 GB), macOS 27.2.1, mlx 0.32.3에서 2026-12-25에 `sample/2504.19874v1.pdf`로 쟀다.
다시 잴 때는 `scripts/benchmark_mlx.py`를 쓴다.

| 항목 | bf16(기본) | 8비트 |
|---|---|---|
| 8쪽 청크 | 41 s (5.1 s/쪽) | 31 s |
| 토큰당 시간 | 4.7 ms | 3.5 ms |
| 8쪽 청크의 첫 토큰 | 1.1 s | 1.1 s |
| 최대 메모리(프로세스 footprint), 8쪽 청크 | 9.7 GB | 6.9 GB |
| 최대 메모리, 타일로 나눈 단독 1쪽 | 10.6 GB | 7.9 GB |
| 25쪽 앱 작업 전체 | 127 s (5.1 s/쪽) | 재지 않음 |

- `OCR_DTYPE=auto`는 bf16이다.
- `OCR_MLX_QUANT_BITS=8`은 디코더만 8비트로 바꾼다. 위 논문에 한국어·스캔·2단·긴 합성 문서를 더한 49쪽
  비교에서 6쪽의 본문 일치도가 조금 낮아졌고 좋아진 쪽은 없었다. 수식의 빼기 기호가 빠진 곳도 있어
  기본값으로 쓰지 않는다. 메모리가 작은 Mac에 알맞다.
- 토큰당 시간은 문맥 길이와 거의 무관하다. 다른 프로그램이 GPU를 함께 쓰면 느려진다(로컬 LLM과 겹치면
  2배 넘게).

### CUDA 로컬 실행과 공통 설정

CUDA를 로컬에서 실행할 때는 웹과 모델 런타임을 분리한다. 이 명령은 셸의 `GPU_DEVICE`를 사용한다. 첫 기동 전에 빌드 도구와 libnuma, libgomp를 설치한다.

```bash
uv venv .venv-sglang --python 3.12
WHEEL_DIR="$(mktemp -d)"
.venv-sglang/bin/python services/unlimited_ocr2/ocr_wheel.py --out "$WHEEL_DIR"
uv pip sync --python .venv-sglang/bin/python --require-hashes --find-links "$WHEEL_DIR" \
  --reinstall-package sglang services/unlimited_ocr2/requirements.lock
uv pip check --python .venv-sglang/bin/python
.venv-sglang/bin/python services/unlimited_ocr2/check_install.py
export CUDA_HOME="$PWD/.venv-sglang/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
test -e "$CUDA_HOME/lib64" || ln -s lib "$CUDA_HOME/lib64"
test -e "$CUDA_HOME/lib/libcudart.so" || ln -s libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU_DEVICE:-0}" .venv-sglang/bin/python services/unlimited_ocr2/launch.py
# 다른 터미널
cd backend
DISABLE_DOTENV=1 OCR_ENGINE=unlimited2 OCR_DEVICE=cuda \
  OCR_SIDECAR_URL=http://127.0.0.1:10000 uv run uvicorn app.main:app --port 8000
```

로컬 SGLang은 기본적으로 루프백에만 바인딩합니다. Compose의 모델 포트는 내부 서비스 전용이며 호스트에 공개하지 않습니다.

16GB VRAM 기본값은 동시 요청 1, 정적 메모리 비율 0.65, prefill 2048 토큰이다.
`SGLANG_CONCURRENCY`, `SGLANG_MEM_FRACTION`을 실제 여유 VRAM에 맞춰 조정한다. 이 백엔드는 OCR
요청을 한 번에 하나만 보내므로 `SGLANG_CONCURRENCY`를 올려도 OCR이 빨라지지 않는다.
기본 양자화는 없으며 multi는 1024 전역 뷰, single은 공식 1024/640 타일링을 쓴다.
Compose의 `hf-cache-v2`는 이전 볼륨과 분리된다. 로컬 Hub 캐시도 모델 저장소 ID로 분리된다.
`unlimited-ocr2`에는 `/ready` 상태 검사(시작 유예 30분)가 있어 `docker compose --profile cuda ps`로
모델이 준비됐는지 볼 수 있다. `OCR_SGLANG_MEM_LIMIT`·`OCR_SGLANG_PIDS_LIMIT`의 기본값 0은 제한
없음이다. `.env`의 `HF_HUB_OFFLINE=1`은 웹과 모델 컨테이너에 모두 전달된다.
오프라인 기동 시 실행기는 고정 리비전을 `local_files_only=True`로 불러온다.
이 설정을 켜기 전에 해당 런타임의 캐시에 모델과 토크나이저가 모두 있어야 한다.

`OCR_ENGINE=unlimited`, `ovisocr2`, `paddleocr_vl`, `textlayer`는 기동 오류다.
구형 MoE/fast-decode/Tesseract 설정도 제거하고 `.env.example`로 옮겨야 한다. Docker에서는
이 가운데 `OCR_ENGINE`·`MODEL_ID`·`MODEL_REVISION`만 컨테이너에 전달된다. 0.1.0에서 올라오는
순서는 [README](../README.md#010에서-업그레이드)를 따른다.
`fake`는 `OCR_TEST_MODE=1`을 명시하는 테스트 하네스 전용이다.
기존 업로드·조회·SSE·다운로드 URL은 유지된다. health 및 작업 메타데이터의
`model_revision`, `runtime`으로 실제 사용 경로를 확인한다.

## 추론 및 실패 동작

공식 `<PAGE><image>` 반복 프롬프트, page2d RoPE, SR-SWA 라우팅,
35-gram 억제(멀티 1024 / 단일 128 창)를 사용한다. CPU·Metal·MLX는 억제 이력을 `<PAGE>`마다
새로 시작한다. 이력이 쪽을 넘으면 쪽마다 같은 머리말·서식이 반복으로 잡혀 글자가 바뀌고, 본문이
통째로 빠지기도 했다(합성 보고서 8쪽 중 2쪽). SGLang은 겹침 스케줄링이 한 토큰 늦은 이력으로
판정해 같은 글을 막지 않으므로 이 문제가 없다. `<BLOCK>`/`<LEVELn>`/`<FORK>`
출력은 기존 좌표·그림·Markdown 계약으로 변환한다. 토큰 스트림에서도 분할된 헤더를 버퍼링한다.

각 문서는 독립 요청/캐시를 사용한다. 취소·시간 초과에는 스트림을 닫고 해당 request ID만
abort한다. SGLang의 내부 문서 창 세션은 wheel의 disconnect/finally 경로가 회수한다.
CPU·Metal은 직렬화된 공식 생성 루프가 DASH 상태를 복원하며, MLX 캐시는 요청마다 새로 만든다.

청크가 출력 상한(`OutputLimitError`)이나 반복으로 멈추면 그 전에 끝낸 앞 페이지는 남기고
나머지를 페이지별로 다시 읽는다. 텍스트 레이어가 있으면 남길 페이지를 그것과 대조하며, 반복으로
멈춘 스캔 문서는 대조할 것이 없어 청크 처음부터 다시 읽는다. 원본 텍스트 레이어는
충실도 비교와 페이지 정렬, 글꼴 크기 측정에 사용한다. 실패한 페이지 전체를 추출 텍스트로 대체하지 않는다. 실패 페이지는 경고와 자리표시자를 유지하며 전부 실패하면 작업이 실패한다.
유일한 예외는 아래 영역 재처리로도 모델이 끝내 못 읽은 한두 줄이다 — 그 줄은 원본 줄
이미지와 함께, 출처를 표시해 원본 텍스트를 싣는다(페이지·문단 단위 대체는 하지 않는다).

### 서비스 중단·저장 실패·다시 시도

- CUDA 모델 서비스가 작업 도중 재시작하면 작업은 서비스가 돌아오기를 기다렸다가 끊긴 요청을 다시
  보낸다. `OCR_SIDECAR_MODEL_WAIT_S`(기본 900초) 안에 돌아오지 않으면 끝낸 페이지를 남기고 오류로
  끝낸다. 같은 페이지 요청이 서비스를 두 번 내리면 그 페이지만 실패로 두고, 그런 페이지가 연속
  3쪽이면 작업을 끝낸다.
- 첫 모델 기동(다운로드)이 끝나기 전에 올린 작업은 대기 상한이 지나도 대기 상태로 남고, 사유는
  `/api/health`의 `model_load_error`에 보인다. 모델 서비스가 거절하거나 실패한 요청의 사유(메모리
  부족 등)는 로그와 작업에 남는다.
- 디스크가 가득 차거나 쓸 수 없으면 남은 페이지를 실패로 바꾸지 않고, 끝낸 페이지를 남긴 채
  작업을 끝낸다.
- 실패·취소한 작업의 이어서 다시 시도와 실패한 페이지만 다시 읽기는
  [서비스 구조](SERVICE_ARCHITECTURE.md#다시-시도)를 따른다.

### 반복 생성 페이지의 영역 재처리

빽빽한 페이지(실측: 고정폭 상자에 LaTeX 소스를 그대로 인쇄한 LLM 추론 기록)에서 모델은
짧은 패턴을 끝없이 낸다. 35-gram 억제는 같은 글자를 다른 토큰 분할로 내면 위상만 바뀌어 막지
못하고, 청크·페이지별 single이 같은 자리에서 실패했다. 페이지별 single까지 반복·출력
상한으로 실패한 페이지는 자리표시자 전에 `engine/region_rescue.py`로 다시 읽는다. 이 재처리는
CUDA(SGLang)에서만 동작한다. MLX·Metal·CPU는 이런 페이지를 자리표시자로 남긴다.

1. 그 페이지를 공식 README의 300 DPI로 다시 렌더해 한 장으로 읽는다(PDF 워커).
2. 루프면, 이미 끝낸 블록을 두고 루프 블록만 따로 읽은 뒤 그 아래부터 이어 읽는다. 블록이
   겹치거나(상자 통째 블록) 루프 블록이 크면, 줄 사이 빈 행에서 반으로 나눠 각각 읽는다.
3. 한두 줄짜리 영역까지 좁혀도 루프인 줄만 '인식 불가'로 남긴다(아래). 큰 영역을 자를 수
   없으면 원래대로 자리표시자다. 예산은 페이지당 영역 호출 40회이고 시간 상한은 CUDA 240초,
   CPU·Metal 15분이다. 예산을 넘기면 CUDA는 자리표시자를 두고, CPU·Metal은 그때까지 읽은 내용을
   남긴 채 못 읽은 영역을 원본 이미지로 넣는다. CPU·Metal은 첫 전체 읽기에 남은 시간의 절반까지만
   쓴다. 정상 종료했는데 내용이 없는 영역은 다르게 잘라 한
   번 더 읽고, 그래도 비면 '인식 불가'로 남긴다. MLX에는 아직 영역 재처리가 없어 그 페이지는
   자리표시자다.
4. 다단 페이지는 이어 읽기·전폭 자르기가 단을 섞거나 건너뛰므로 단 영역으로 먼저 나눈다.
5. 텍스트 레이어가 있으면 결과를 `OCR_FIDELITY_THRESHOLD`로 판정해 미달이면 버린다 — 루프가
   없다고 내용이 맞는 것은 아니다. 판정할 수 없으면(스캔 문서 등) 인식 불가로 남긴 부분의 높이가
   페이지 높이의 50%를 넘을 때 버린다.

영역마다 페이지 토큰·문자 상한을 높이에 비례해 줄인다(서버 page guard와 클라이언트 판정이 같은
상한을 쓴다). 디코딩은 공식 설정 그대로다 — n-gram 창·크기, 전역 뷰, repetition_penalty는
실측에서 실패하거나 틀린 내용을 냈다. 이 SGLang 이미지에서 `temperature>0`은 sampling 커널
JIT 빌드가 실패해 서버를 재시작시키므로 쓰지 않는다. 문서당 재처리 페이지 수는
`OCR_FIDELITY_MAX_RETRY_RATIO`(최소 4쪽)로 제한한다.

#### 인식 불가 줄: 원본 줄 이미지 + 원본 텍스트

디코딩·해상도·영역 분할로도 못 읽는 줄은 모델의 한계라 모델 밖에서 메운다. 그 줄은 두 블록이 된다.
두 줄이나 페이지 높이의 4%를 넘는 영역(거듭 빈 결과인 영역, CPU·Metal에서 예산이 끝나 남은 영역)은
이미지 하나와 `> ⚠️ 이 부분은 인식하지 못해 원본 이미지로 넣었습니다` 안내가 되며, 원본 텍스트로
채우지 않는다.

- `image` — 저장 페이지에서 그 줄을 잘라 낸 이미지(벤더 그림 크롭 경로, 잉크 상자에 빈 행만큼
  여백). 정보 손실이 없고 렌더된 수식도 그대로 보인다.
- `unreadable` — 같은 상자의 안내. 원본 PDF 텍스트 레이어에서 그 상자 안의 줄(중심이 상자 안,
  위·아래첨자 조각은 한 행으로)을 찾으면 `> ⚠️ 인식하지 못한 줄 — 원본 PDF 텍스트: …`로 싣고
  (검색·복사용), 없으면 `> ⚠️ 이 줄은 인식하지 못해 원본 이미지로 넣었습니다`다. 텍스트 레이어가
  깨졌으면(사용자 영역·`U+FFFD`·기호 위주 — 충실도 정답과 같은 기준) 싣지 않는다. 렌더된 수식의
  텍스트 레이어는 구조가 깨져 있을 수 있어(`C′D′′2 = 72 + 132`) 이미지를 기준으로 둔다.

`unreadable`은 번역에 보내지 않고 번역 PDF의 교체 대상도 아니다 — 원문 줄이 그대로 남는다.
레이아웃 뷰는 안내 블록을 그리지 않는다(크롭·페이지 이미지가 그 줄을 보인다). 충실도 게이트는
안내 블록을 후보에서 빼고 줄 크롭을 그림으로 믿지 않는다 — 채운 텍스트로 정답을 정답과 비교하지
않고, 못 읽은 줄은 못 읽은 만큼 깎인다.

재처리로 살린 페이지는 참고(notices)에 영역 호출 수·충실도와 함께 남는다. 인식 불가 줄을 원본
텍스트까지 채웠으면 참고에, 텍스트 없이 이미지만 남은 줄이 있으면 경고(warnings)에 남는다.

2026-12-25에 실모델을 CPU에서 돌려, 스크립트로 첫 읽기를 반복으로 끊은 두 페이지를 영역 재처리로
읽었을 때 단어의 100%와 95.9%를 11분과 13분에 되살렸다.

## WSL GPU 상태

2026-10-31 재검증에서는 기본 `nvidia-smi`, Docker `--gpus`, 표준 Compose의
`gpus: all`로 실제 CUDA 추론이 성공했다. 드라이버 경로·장치를 수동 지정할 필요가 없다.

2026-10-30에는 WSL NVML 라이브러리 로딩에서 SIGSEGV가 발생해 검증 프로세스에만
설치된 드라이버 디렉터리를 지정했다. 충돌 위치는 확인했지만 그 상태의 근본 원인은
확정하지 못했다. 시스템 드라이버 파일은 수정하지 않았다. 그 우회는 과거 진단 기록이다.

## 검증 명령

```bash
cd backend
uv run --extra cpu pytest
cd ../frontend
npm test
npm run test:e2e-mock
npm run test:e2e-resilience
npm run test:e2e-markdown
E2E_BASE_URL=http://127.0.0.1:8001 npm run test:e2e
```

저장소 루트의 `make replay`는 녹화한 실모델 출력을 제품 파이프라인에 다시 통과시켜 커밋한 기준과
비교한다(GPU·네트워크 불필요, 한글 글꼴 필요). CI도 실행한다.

준비된 로컬 CUDA 서버에서 실제 OCR과 모의 번역·질문을 조합하려면 저장소 루트에서 아래 명령을 순서대로 실행한다. `--cuda-ocr`는 연구 리더에서 합성 PDF를 인식한 뒤 실제 엔진·장치·공급자·로드 상태를 확인한다. CUDA 서버는 위 로컬 실행 절차에서 GPU 한 장을 선택해 기동한다.

```bash
export OCR_SIDECAR_URL=http://127.0.0.1:10000
E2E_OCR_ENGINE=unlimited2 E2E_OCR_DEVICE=cuda npm --prefix frontend run test:e2e-mock
E2E_OCR_ENGINE=unlimited2 E2E_OCR_DEVICE=cuda npm --prefix frontend run test:e2e-markdown
npm --prefix frontend run test:e2e-research -- --cuda-ocr
```

실제 번역 공급자까지 쓰는 옵트인 브라우저 검증은 다음 명령이다. `.env`의 등록된
`OPENAI_`/`TRANSLATE_` 설정만 격리된 테스트 백엔드에 전달하며, 공개 합성 문서를 쓴다.
인증 실패는 `blocked-auth`, 설정 오류는 `blocked-config`, 공급자 장애는
`blocked-provider`로 기록하고 종료 코드 2를 반환한다. 실행별 기록은
`tmp/live-e2e-*/report.json`에 남는다. 이 명령은 실제 공급자 비용이 발생할 수 있다.

```bash
E2E_OCR_DEVICE=cuda OCR_SIDECAR_URL=http://127.0.0.1:10000 npm --prefix frontend run test:e2e-live
```

모델 포트는 Compose 내부 전용이므로, 이 호스트 하네스는 로컬 SGLang 주소나 해당
호스트에서 접근 가능한 컨테이너 주소가 필요하다. 실제 번역 성공 분기는 유효한 공급자
인증 설정이 있어야 실행된다.

수식 구분자가 없는 출력은 제한된 문법으로만 조판을 복구한다. 원 모델 출력은 보존하며
코드·URL·기존 수식은 바꾸지 않는다. 흐린 흰 종이의 모델 입력에는 제한적 명암 확장을,
직사각형 그림에는 네 변의 픽셀 근거에 따른 경계 정제를 적용한다. 원본 이미지와 해상도는
유지한다. [개발 보고서](DEVELOPMENT_REPORT.md)에 범위와 실제 지표를 남겼다.

실모델 비교는 `scripts/benchmark_unlimited2.py`로 PDF를 같은 DPI로 렌더하고 준비 실행
1회 후 3회를 측정한다. JSON에는 입력·래스터 해시, 실제 GPU, OCR 시간 중앙값,
첫 텍스트 시간, 페이지 처리량, VRAM 최대값, 페이지 마커와 그림 수를 기록한다.
추론 서버와 같은 호스트에서 같은 `GPU_DEVICE`를 지정한다. PCI 순서와 NVIDIA 인덱스가
다를 수 있어 사전 점검과 벤치마크는 PCI 순번을 같은 장치 UUID로 변환한다.

```bash
export GPU_DEVICE=0
python3 scripts/check_cuda_environment.py
PYTHONPATH=backend DISABLE_DOTENV=1 backend/.venv/bin/python scripts/benchmark_unlimited2.py \
  --runtime-url http://127.0.0.1:10000 --pdf benchmark_docs/unlimited2/en-mixed.pdf --out /tmp/ocr-en-mixed
```

`BENCH_GPU`를 지정하면 측정에만 우선한다. 여기서 숫자는 `nvidia-smi`가 표시하는
인덱스이며, 고유한 `GPU-…` UUID도 사용할 수 있다. 예를 들어 PCI 0번이 NVIDIA 1번인
경우 `GPU_DEVICE=0`만 지정하면 1번 카드를 측정한다. `BENCH_GPU=0`까지 지정하면
NVIDIA 0번 카드의 전체 사용량을 읽게 된다. 원격 추론 서버를 가리키는 URL만으로
그 서버의 GPU를 확인할 수 없다.

`measurements.json`의 `gpu_device`와 `bench_gpu`는 입력값이고 `gpu_index`, `gpu_uuid`,
`pci_bus_id`, `gpu`는 확인한 장치다. 각 표본의 인덱스·UUID·PCI 주소를 모두 대조한다.
장치를 확인하지 못하면 `gpu_error`를 남긴다. 실행별 유효 표본이 없으면
`vram_samples=0`, `peak_vram_mib=null`과 `vram_error`가 기록된다. 다른 카드의 수치로
대체하지 않는다. VRAM은 해당 카드 전체의 사용량이므로 같은 카드의 다른 작업도 포함된다.

비교할 체크아웃마다 같은 명령을 실행한 뒤 `score_unlimited2.py`에 두 결과 경로를 전달한다.
품질 평가는 동일 평가셋의 정답·표 구조·수식·읽기 순서·좌표와 함께 수행해야 한다.
단순 구조 개수나 텍스트 레이어 유사도만으로 품질 비퇴행을 판정하지 않는다.

Apple Silicon에서는 저장소 루트에서 아래 명령으로 확인한다. 디코더나 생성 루프를 고치거나 mlx를 올리기
전후에 모두 돌린다.

```bash
make test-mlx        # 가중치 없이 torch와 비교하고 디코드 비용을 센다
make test-mlx-real   # 실가중치로 8쪽 청크와 단독 1쪽을 기준과 비교한다
```

torch MPS 계약 테스트와 앱은 다음과 같이 돌린다. 둘 다 실가중치를 쓴다.

```bash
cd backend
OCR_MPS_TESTS=1 uv run --extra metal --extra mlx pytest tests/test_mps_contract.py
OCR_DEVICE=mlx DISABLE_DOTENV=1 uv run --extra metal --extra mlx uvicorn app.main:app
# 별도 터미널에서 E2E_BASE_URL=http://127.0.0.1:8000 npm --prefix frontend run test:e2e
```

MLX sparse 연산은 `tests/test_unlimited2_sparse.py`가 torch reference와 실제 배열 연산을
비교한다. Linux에서는 `mlx[cpu]==0.32.3`을 설치하고 `OCR_MLX_CPU_TESTS=1`로 실행한다(CI
`backend-mlx-cpu` 잡과 같다). 이 변수가 없으면 mlx를 쓸 수 없는 환경으로 보고 건너뛴다.
이 수치 검증은 Apple GPU 실검증을 대신하지 않는다.

## 실모델 CI 선택 실행

일반 push/PR CI는 모델 없는 회귀와 브라우저 하네스를 사용한다. GitHub Actions의
수동 실행에서 `run_real_ocr=true`를 선택한 경우에만 실모델 브라우저 작업을 실행한다.
러너 라벨은 `self-hosted`, `linux`, `x64`, `ocr-gpu`이며 다음 준비가 필요하다.

- Docker Compose와 정상 NVIDIA Container Toolkit/CUDA GPU 접근.
- 기본 설정 기준 VRAM 16GB 및 모델·빌드 캐시를 담을 충분한 RAM/디스크.
- Chromium 실행에 필요한 OS 라이브러리와 Noto Sans/Serif CJK 폰트.

작업은 호스트 패키지나 드라이버를 수정하지 않는다. 실행/재시도 ID별로 고유한 Compose
프로젝트를 만들어 모델만 기동하고, `/ready`를 최대900초 기다린 뒤 실제 CUDA OCR과
모의 번역/Q&A 브라우저 검사를 실행한다. 종료 시 해당 프로젝트의 컨테이너·볼륨만 정리한다.
실제 유료 번역 공급자의 성공 검증은 별도 `test:e2e-live` 하네스에서 수행한다.

## 번역 공급자 호환 처리

공급자가 HTTP400으로 temperature 미지원을 명시하면 같은 모델·추론 설정을 유지하고
해당 필드를 한 번만 생략 재시도한다. Responses의 문자열 input 축약을 거절하고 메시지
목록을 요구하면 동일한 instructions/원문을 정식 user 메시지 목록으로 한 번만 재시도한다.
성공한 호환 설정은 클라이언트에 기억하고 상태/리포트의 `temperature_omitted`,
`responses_input_list`와 안내문에 기록한다. 명시적인 reasoning=off가 지켜지지 않는 경우는
조용히 무시하지 않고 설정 오류로 알린다. 사용자 `.env`나 선택 모델을 자동 변경하지 않는다.
