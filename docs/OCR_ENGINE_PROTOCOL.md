> 현재 제품의 OCR 엔진 계약입니다. 설치·운영·모델 고정값은 [Unlimited-OCR-2](UNLIMITED_OCR_2.md)를 따르세요.
> 0.1.0의 sidecar 프로토콜 v1(`/v1/parse`, OvisOCR2·PaddleOCR-VL)은 삭제됐습니다. 그 내용은 `v0.1.0` 태그의 이 파일에 있습니다.

# OCR 엔진 계약 — 파이프라인 ↔ 모델 런타임

모델은 `baidu/Unlimited-OCR-2` 하나이고 실행 경로만 셋이다. 파이프라인(`pipeline/runner.py`)은
어느 경로인지 구분하지 않고 `engine/base.py`의 `OCREngine`만 부른다. 엔진을 고치거나 새 경로를
더할 때 지켜야 할 것을 여기에 적는다. 이 계약을 바꾸면 세 엔진과 `engine/fake.py`(테스트 전용),
이 문서를 함께 갱신한다.

| `OCR_DEVICE` | 클래스 (`backend/app/engine/`) | 모델이 도는 곳 |
|---|---|---|
| `cuda` | `SGLangEngine` (`sglang.py`) | 별도 프로세스 — compose의 `unlimited-ocr2` 서비스 또는 로컬 `services/unlimited_ocr2/launch.py`. 웹 프로세스는 GPU를 쓰지 않는다 |
| `cpu` · `metal` | `UnlimitedEngine` (`unlimited.py`) | 웹 프로세스 안의 torch |
| `mlx` | `UnlimitedMLXEngine` (`unlimited_mlx.py`) | 웹 프로세스 안의 MLX |

`auto`가 어느 것을 고르는지는 [ARCHITECTURE.md](ARCHITECTURE.md) §6에 있다. `OCR_ENGINE`,
`MODEL_ID`, `MODEL_REVISION`이 고정값과 다르면 `build_engine()`이 기동을 거부한다.

## 설계 원칙

- **모델 출력은 비신뢰 입력이다.** 좌표는 `ast.literal_eval`로만 읽고 페이지 안으로 자른다. 그림
  파일의 이름과 크롭은 모델이 아니라 후처리(`engine/postprocess.py`)가 정한다.
- **좌표는 [0, 999]로 정규화한 값이다.** 입력 해상도와 무관하므로 고해상도 렌더로 읽고 저장
  페이지에서 그림을 자를 수 있다.
- **잘린 출력을 정상 결과로 돌려주지 않는다.** 총 길이·페이지 상한에 닿거나 반복에 빠지면 예외로
  알리고, 끝까지 생성된 앞 페이지를 알 수 있으면 예외에 싣는다.
- **살아 있는 서비스의 실패와 서비스 중단을 구분한다.** 중단이면 파이프라인이 기다렸다 같은 요청을
  다시 보내고, 그 밖의 실패는 페이지 단위로 격리한다.
- 예외 메시지는 사용자와 로그에 그대로 보인다. 문서 내용·요청 본문을 넣지 않는다.

## 호출 계약 (`OCREngine`)

| 멤버 | 의미 |
|---|---|
| `load()` | 모델 준비. 여러 번 불러도 되고 프리로드 스레드와 워커가 동시에 불러도 된다. SGLang에서는 준비·버전·모델 확인이다 |
| `loaded` | 지금 쓸 수 있는가. SGLang은 연결이 끊기면 다시 `False`가 된다 |
| `ever_ready` | 이 프로세스에서 한 번이라도 준비됐는가. in-process 엔진은 항상 `True`다 |
| `wait_until_ready(cancel, on_wait)` | 준비될 때까지 막는다. 취소하면 `JobCanceled`. 기본 구현은 `load()` 한 번이다 |
| `renew_wait_budget()` | 다음 대기부터 상한을 새로 잰다. 워커가 대기열이 비었을 때 부른다 |
| `run_multi(image_paths, out_dir, sink, cancel)` | 여러 쪽을 한 문맥으로 읽어 `<PAGE>`로 나뉜 Markdown을 돌려준다 |
| `run_single(image_path, out_dir, sink, cancel)` | 한 쪽을 읽어 마커 없는 Markdown을 돌려준다 |
| `run_single_rescue(...)` | 반복·출력 상한으로 실패한 한 쪽을 영역으로 나눠 다시 읽는다. `supports_region_rescue`가 참인 엔진만 구현한다 |
| `capabilities()` | 모델 ID·리비전·provider·runtime과 멀티페이지·스트리밍·좌표·그림 지원 여부. health와 작업 메타데이터의 출처다 |
| `provider_health()` | 외부 서비스의 상태. in-process 엔진은 `None`이다 |
| `drain_warnings()` / `drain_notices()` | 직전 실행의 품질 경고 / 처리 경위. runner가 청크마다 꺼내 작업에 합친다 |
| `deterministic_rerun` | 다시 돌려도 결과가 같은 테스트 엔진인가. 참이면 충실도 게이트가 재처리를 하지 않는다 |

`provider`/`runtime`은 SGLang이 `sglang`/`sglang-0.5.20.dev13+g75b9b06b02`, torch가
`in-process`/`torch`, MLX가 `in-process`/`mlx`다.

`sink.on_text()`에는 생성된 텍스트를 순서대로 넣는다. 델타를 넣기 전에 `BlockStream`이 v2 블록
머리(`<BLOCK>종류[x1,y1,x2,y2]<FORK>`)를 앱의 `<|ref|>…<|/ref|><|det|>…<|/det|>` 표기로 바꾼다.
머리가 델타 사이에서 갈리면 완성될 때까지 잡아 둔다. 페이지 경계는 엔진이 아니라 runner의
`BrokerSink`가 맞춘다 — `run_single`은 마커를 내지 않아도 된다.

## 산출물과 markdown 규약

`run_multi`와 `run_single`은 결과 문자열을 돌려주기 전에 `out_dir`에 파일을 남긴다.

| 파일 | 내용 |
|---|---|
| `images/page_{i}_{k}.jpg` (multi) · `images/{k}.jpg` (single) | 그림 크롭. `i`는 청크 안의 0부터 센 쪽, `k`는 그 쪽의 그림 번호 |
| `result_with_boxes_{i}.jpg` (multi) · `result_with_boxes.jpg` (single) | 인식 상자를 그린 페이지. 저장에 실패해도 로그만 남기고 결과는 유지한다 |
| `raw_pages.json` | `{"pages": ["…"]}` — 태그를 지우기 전의 페이지별 원문. 병합기가 좌표 레이아웃을 만들고 충실도 게이트가 다시 읽은 결과를 채점하는 출처다 |
| `boxes.json` | 크롭 이름 → 픽셀 상자와 원본 이미지 크기. 그림 경계를 다듬었으면 `refined: true` |

Markdown에서 그림은 `![](images/…)` 참조로만 나타난다. 모델이 그림의 좌표를 잘못 내도 번호는
소비한다 — 뒤 그림의 이름이 밀리지 않게 하기 위해서다. 제목 블록은 모델이 준 단계(1–6)의
제목이 되고 단계가 없으면 `##`이다. 블록 사이는 빈 줄로 나눈다. 문서에 인쇄된 `<…>` 글자는
그대로 두고 제어 태그만 지운다.

모델에 보내는 이미지는 바랜 흰 종이일 때만 명암을 편다(`image_input.py`). 크롭과 상자 그림은 항상
저장된 원래 페이지에서 만든다.

## 실패 분류

runner는 예외의 종류만 보고 다음 행동을 정한다.

| 예외 | 뜻 | runner가 하는 일 |
|---|---|---|
| `JobCanceled` | 취소 | 그대로 전파한다. 이미 병합한 페이지는 남는다 |
| `EngineUnavailable` | 모델 서비스가 내려가 있음 — 연결 거부·끊김, 이름 조회 실패, `503`, 아직 준비 안 됨 | 부분 출력을 버리고 복구를 기다려 같은 요청을 다시 보낸다([잡 도중 중단](#잡-도중-모델-서비스가-중단되면)) |
| `RepetitiveOutputError` | 반복 생성 또는 페이지 문자 상한 | 같은 요청을 다시 보내지 않는다. 페이지별로 다시 읽고, 그래도 같으면 영역 재처리 |
| `OutputLimitError` (`RepetitiveOutputError`의 하위) | 총 길이(`MAX_LENGTH`)나 페이지 토큰(`MAX_PAGE_OUTPUT_TOKENS`) 상한에서 잘림. `limit_label`이 상한의 이름이다 | 위와 같다. `partial_output`이 있으면 끝까지 생성된 앞 페이지는 그대로 쓴다 |
| `retry_same_page = False`인 `EngineError` | 같은 입력을 곧바로 다시 보내 봐야 소용없음 — 읽기 시간 초과, 거부된 요청(4xx) | 재시도 없이 페이지 단위 격리로 넘어간다 |
| 그 밖의 예외 | 일반 실패(OOM, 잘못된 응답 등) | 캐시를 비우고 한 번 더 시도한 뒤 격리한다 |

`partial_output`은 `run_multi` 형식이고 **마지막 세그먼트가 멈춘 페이지**여야 한다. runner는 모델의
페이지 마커를 그대로 믿지 않고 원본 PDF의 텍스트 레이어와 대조해 남길 앞부분을 정한다. 반복으로
멈춘 출력은 대조할 텍스트 레이어가 없으면(스캔) 하나도 남기지 않고 청크 전체를 페이지별로 다시
읽는다.

엔진마다 다른 점은 다음과 같다.

| | SGLang (`cuda`) | torch (`cpu`·`metal`) | MLX (`mlx`) |
|---|---|---|---|
| 페이지 토큰 상한 | 서버의 page guard와 토큰 ID로 판정 → `OutputLimitError` | 생성 루프와 토큰 ID로 판정 → `OutputLimitError` | 반복 감지기가 센다 → `RepetitiveOutputError` |
| 상한에서 끊긴 앞 페이지 | 싣는다 | 싣는다 | `MAX_LENGTH`일 때만 싣는다 |
| 반복으로 멈춘 앞 페이지 | 싣는다 | 싣지 않는다 | 싣지 않는다 |
| 영역 재처리 | 40회·240초 | 40회·15분. 첫 읽기(페이지 전체)는 시간의 절반까지 | 없음 — 자리표시자가 된다 |
| 시간이 다 된 영역 재처리 | 실패로 끝난다 | 읽은 내용을 두고 나머지를 원본 이미지로 남긴다 | — |

영역 재처리를 어떻게 나누고 채택하는지는 [UNLIMITED_OCR_2.md](UNLIMITED_OCR_2.md)와
[ARCHITECTURE.md](ARCHITECTURE.md) §4에 있다.

## 취소

- SGLang: 0.1초마다 취소를 확인한다. 스트림을 닫고 `/abort_request`로 그 요청 ID만 중단한 뒤
  `JobCanceled`를 낸다. 준비 대기 중에도 바로 멈춘다 — 확인은 별도 스레드에서 돌므로 이름 조회가
  멈춰 있어도 취소를 막지 않는다.
- torch: 생성 루프가 취소를 확인하고 멈춘 뒤 `JobCanceled`를 낸다. 요청은 한 번에 하나만 돈다.
- MLX: 토큰마다 확인한다. 예외 대신 **그때까지의 부분 출력**을 돌려준다. runner가 취소 여부를 다시
  보고 그 부분까지만 병합한 뒤 경고를 남긴다.
- 영역 재처리는 세 경우 모두 영역 사이와 영역을 읽는 중에 취소를 확인한다.

서버 종료도 같은 취소 이벤트를 쓴다. 사용자 취소와의 구분은 엔진이 아니라 `JobStore`가 한다.

## SGLang 연결 (`engine/sglang.py`)

### 준비 확인

`load()`는 부를 때마다 세 주소를 읽는다. 어느 것도 추론을 만들지 않는다.

1. `GET /ready` — 기동·일시 정지·종료 상태.
2. `GET /model_info` — `model_path`가 고정 모델의 고정 리비전 스냅샷인지 확인한다.
3. `GET /server_info` — 고정한 SGLang 버전인지, 문법 백엔드와 Outlines 디스크 캐시가 꺼져 있는지
   확인한다.

연결 실패와 읽을 수 없는 응답은 `SGLangUnavailable`(기다리면 풀린다)이고, 버전·모델·설정 불일치는
`EngineError`(기다려도 풀리지 않는다)다. 연결·읽기 시간 상한은 `OCR_SIDECAR_HEALTH_TIMEOUT_S`(5초)다.

`/api/health`의 `provider_health`는 같은 확인을 백그라운드 스레드 하나에서 돌리고 최대 1초만
기다린다. 늦으면 직전 결과를 낸다. `status`는 `ready`, `starting`(이 프로세스에서 아직 한 번도
준비된 적 없음), `unavailable` 중 하나다.

### 생성 요청

`POST /v1/chat/completions`에 페이지 이미지(data URL)와 `<PAGE><image>`를 쪽 수만큼 되풀이한 공식
프롬프트를 보내고 SSE로 받는다. `temperature`는 0, 35-gram 억제 창은 multi 1024·single 128이다.
타일링(`crop_mode`)은 single에만 켠다. 페이지 토큰 상한은 `custom_params.max_page_tokens`로 서버와
맞춘다.

응답은 JSON으로 읽기 전에 크기를 제한하고(`OCR_SIDECAR_MAX_RESPONSE_MB`, 20) 형식을 검사한다. 종료
사유가 없는 스트림, 종료 뒤의 내용, 토큰 목록이 없는 응답은 실패다. 오류 본문은 64 KiB까지만 읽고
요청 내용이 되돌아온 부분을 뺀 300자만 남긴다.

| 상황 | 예외 |
|---|---|
| 연결 거부·끊김, 이름 조회 실패, `503`, 스트림 안의 503 오류 | `SGLangUnavailable` |
| 요청 하나가 `OCR_SIDECAR_READ_TIMEOUT_S`(600초)를 넘김 | `SGLangTimeout` |
| `503`이 아닌 4xx | `SGLangRequestRejected` |
| 그 밖의 서버 오류·잘못된 응답 | `EngineError` |

`SGLangUnavailable.during_request`는 요청을 처리하던 중에 끊겼는지를 알린다. 참이면 그 페이지가
서비스를 내렸을 수 있다. 시간 초과·4xx·잘못된 응답은 서비스가 살아 있다는 뜻이므로 health를 바꾸지
않는다.

### 최초 기동 — 모델 로딩 대기

처음 기동할 때는 모델을 내려받고 CUDA 그래프를 만드느라 오래 걸린다. 그동안 올린 작업은 `queued`로
남고 `progress.phase`가 `loading`, `progress.note`가 대기 문구다. 대기 상한
`OCR_SIDECAR_MODEL_WAIT_S`(기본 900초)를 넘기면 `/api/health`의 `model_load_error`에 사유가
나타나지만, **한 번도 준비된 적 없는 서비스라면 작업을 실패시키지 않는다**. 준비되거나 사용자가
취소할 때까지 계속 기다린다.

### 잡 도중 모델 서비스가 중단되면

1. 끊긴 요청의 부분 산출물과 라이브 출력을 버리고 진행 문구로 대기를 알린다.
2. 1초 뒤부터 준비를 확인한다. 추론 프로세스가 죽는 순간에는 HTTP 서버가 아직 준비됐다고 답할 수
   있어서다. 같은 요청에서 되풀이되면 이 간격을 두 배씩 늘린다.
3. 돌아오면 같은 청크나 페이지를 다시 보낸다. 성공하면 기다린 시간을 참고(notices)에 남긴다.
4. 다시 보낸 요청도 **처리 중에** 끊기면 그 입력이 원인일 수 있다. 서비스가 돌아온 뒤 여러 쪽
   청크는 페이지별로 다시 읽고, 한 쪽이면 `모델 서비스 장애로 플레이스홀더 삽입` 경고와 함께
   자리표시자를 두고 넘어간다.
5. 다음이면 작업을 `error`로 끝낸다. 끝낸 페이지는 남고 다시 시도하면 이어서 변환한다
   ([ARCHITECTURE.md](ARCHITECTURE.md) §5의 `retry`).
   - 대기 상한 안에 돌아오지 않는다: `모델 서비스가 돌아오지 않아 변환을 중단했습니다`.
   - 준비됐다고 답하면서 요청을 받지 않는 일이 여섯 번 이어진다: 같은 문구.
   - 보낼 때마다 서비스를 내린 페이지가 성공한 요청 없이 세 쪽 이어진다:
     `모델 서비스가 요청을 처리할 때마다 중단돼 변환을 중단했습니다`.

대기 상한은 **장애 한 번에 하나**다. 이어지는 호출과 대기열의 다른 작업이 같은 데드라인을 나눠 쓴다.
준비 확인에 성공하거나 대기열이 비면 새로 잰다.

충실도 게이트의 재처리 중에 5번 상황이 되면 그 청크의 원래 결과를 유지하고 경고를 남긴 뒤 게이트만
끝낸다. 남은 청크가 있으면 그 첫 요청에서 작업이 끝난다.

## in-process 엔진의 로드와 메모리

- torch 엔진의 모델 로드는 프로세스 전체에서, 생성은 요청마다 직렬화한다. v2의 DASH 상태를 생성이
  끝날 때 되돌려야 하기 때문이다.
- 고정 리비전 스냅샷이 로컬 캐시에 있으면 Hub에 접속하지 않고 읽는다(`hf_snapshot.py`). 없거나
  불완전하면 내려받는다.
- MLX는 `load()`에서야 `mlx`를 임포트한다. Linux에서 이 모듈을 임포트해도 `mlx`는 필요 없다.
- 로드 실패는 `/api/health`의 `model_load_error`에 남고, 다음 작업이 로드를 다시 시도한다.
- Metal은 생성과 캐시 반환을 ObjC 오토릴리스 풀로 감싼다(`objc_pool.py`). 끝나지 않는 워커 스레드에
  임시 객체가 쌓이지 않게 하기 위해서다.

## 운영 — 컨테이너

CUDA 구성은 웹(`ocr-cuda`)과 모델 서비스(`unlimited-ocr2`)로 나뉜다. 모델 포트 10000은 compose
내부에만 열리고 인증이 없다. 네트워크에 직접 공개하지 않는다. `GPU_DEVICE`와 `SGLANG_*` 설정은
모델 서비스가, `OCR_SIDECAR_*` 설정은 웹이 읽는다. 재시작은 [서비스 구조](SERVICE_ARCHITECTURE.md),
기동 명령과 이미지 빌드는 [UNLIMITED_OCR_2.md](UNLIMITED_OCR_2.md)를 따른다.

## 새 엔진 경로를 더할 때

1. `OCREngine`을 구현하고 `engine/registry.py`에 디바이스를 더한다.
2. 산출물은 `save_results_multi`/`save_results_single`로 만든다. 파일 이름을 새로 정하지 않는다.
3. 실패를 위 표의 예외로 옮긴다. 특히 중단과 시간 초과를 구분한다.
4. `tests/test_runner_failures.py`, `tests/test_model_service_outage.py`,
   `tests/test_output_limit_recovery.py`가 다루는 경우를 그 엔진에서도 확인한다.
