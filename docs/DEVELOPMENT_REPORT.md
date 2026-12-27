# PDF OCR Translator 개발 보고서

## 2026년 12월 15일 · 후속 코드 리뷰 16건

**P1 2건, P2 12건, P3 2건을 수정했다.** 비교 기준은 작업 시작 시점의 로컬 변경을 포함한
작업 트리다. 증상을 재현하는 테스트부터 실행하고 수정 뒤 같은 조건으로 검증했다.
아래 번호는 이번 리뷰의 번호다. 12월 13일의 검토 항목과 측정 기록은 뒤에 그대로 남겼다.

**실제 번역 공급자 인증은 통과하지 못했다.** 승인된 공개 샘플 `en-mixed.pdf`로
실제 CUDA OCR, SSE 텍스트 수신, 원문 HTML·Markdown·ZIP 다운로드를 확인했다.
고정 공개 문장으로 수행한 [준비 확인](../benchmark_docs/unlimited2/validation/2026-12-15/provider.json)에서
`blocked-auth`가 반환되어 문서 본문은 전송하지 않았다. 아래 번역·Q&A 결과는 모두 로컬 모의
공급자 기준이다. 외부 공급자의 번역 품질과 번역본 다운로드는 이번에 확인하지 못했다.

### 항목별 원인과 검증

| 번호 | 원인 | 수정 내용 | 통과한 회귀 검증 |
|---|---|---|---|
| 01 · P1 | 기동 시 복원한 작업을 신규 접수처럼 저장해 한 건의 쓰기 오류가 서버 조립을 중단했다. | 기존 제출 순서대로 메모리 큐만 복원한다. 실행 저장 실패는 해당 작업에서 처리한다. | `test_durable_jobs.py`에서 3건 중 가운데 작업의 메타 교체를 거부했다. 기동 전후 제출 기록이 같고 나머지 2건과 신규 작업이 완료됐다. |
| 02 · P1 | 교체 뒤 동기화가 실패하면 507 응답과 함께 유효한 삭제 표식이 남았다. | 교체 후 실패를 구별해 동기화를 한 번 재시도한다. 실패하면 제거와 동기화로 롤백하고, 불확실하면 작업과 원본을 격리한다. | `test_durable_jobs.py`에서 교체·동기화·롤백·격리 이동 실패를 주입했다. 재시작 후 삭제, 유지, 격리 결과가 응답과 일치했다. |
| 03 · P2 | HTML에 적힌 이미지 주소가 요청할 때마다 최신 번역을 선택했다. | 새 레이아웃 URL에 `run_id`를 넣는다. 현재 성공본을 교체하기 전에 해당 실행의 공개 기록을 보존한다. 조회 시 공개 이력과 파일 해시를 확인한다. | `test_publication.py`에서 재번역 두 번과 재시작 후 첫 이미지 바이트가 같았다. 미공개 실행과 취소 직전·직후 파일은 404였다. |
| 04 · P2 | 정상 HTTP 응답 안의 `content_filter`가 응답 형식 오류로 분류됐다. | Chat, 스트림, Responses의 정책 거절을 `TranslateContentRejected`로 처리한다. 기존 유닛 복구 후 원문 유지 사유를 남긴다. | `test_translate_client.py`와 `test_translate_engine.py`에서 부분 응답을 버리고 거절 문단 1건은 `content-policy`, 다음 문단은 번역 성공으로 확인했다. |
| 05 · P2 | 평가기가 평면 경로와 고정 구분자를 읽어 다른 실행의 결과를 채점했다. | 공개된 실행에서 본문·좌표·리포트를 함께 읽고 페이지 인덱스와 저장된 구분자, 캐시 설정을 적용한다. | `test_translate_eval.py`에서 평면·실행별 저장, 실패한 후속 시도, CRLF와 본문에 섞인 구분자를 검증했다. 재생한 5종 모두 구조 검사 7개씩 통과했다. |
| 06 · P2 | 평면 Markdown과 레이아웃의 존재만 확인해 불완전한 결과를 재사용했다. | 완료 상태와 집계, 페이지별 본문, 레이아웃 대응, 리포트를 검사한다. 유효한 기존 다운로드를 유지하며 복구 요청은 유닛 캐시를 사용한다. | `test_publication.py`에서 완전한 평면 결과는 200, 상태 누락·취소·빈 본문·쪽수·좌표·보고서 손상 등 8종은 202 뒤 신규 번역 0건으로 복구됐다. |
| 07 · P2 | SSE 오류·취소 뒤 브라우저에 남은 이전 성공 정보만 믿었다. | 서버가 이전 결과를 재검증한다. 브라우저도 해당 작업의 상태를 다시 읽어 손상이나 확인 실패 시 재시도 버튼을 표시하고 다운로드 링크를 지운다. | `sse-runtime.test.mjs`, `translate-runtime.test.mjs`, `resilience.e2e.mjs`에서 정상·손상·누락·조회 실패와 작업 전환을 확인했다. 손상본의 다운로드 활성화는 0건이었다. |
| 08 · P2 | 원본 파일 경로가 실패 기록을 거치지 않아 흰 대체 PNG를 전송했다. | 대체 PNG보다 실패 기록을 먼저 쓰고 파일 GET·HEAD와 원본을 대신 표시하는 번역 화면도 검사한다. | `test_api_derived.py`, `test_pdf_render.py`에서 실패한 쪽은 409, 정상 쪽과 복구 후 이미지는 200이었다. 렌더 도중 중단해도 기록이 남았다. |
| 09 · P2 | 격리된 쪽은 복구 요청도 PDF 워커 실행 전에 거부됐다. | 명시적으로 요청한 쪽에 한해 같은 제한으로 한 번 시도한다. 작업 잠금 안에서 상태를 다시 확인하고 성공 시 해당 쪽의 격리만 해제한다. | `test_api_derived.py`에서 원문·번역 이미지의 재실패와 복구를 확인했다. 동시 요청 두 건이 성공한 렌더 한 번을 공유했고 실제 export 프로세스의 시간 상한도 확인했다. |
| 10 · P2 | ZIP 전용 파서가 HTML 표 다음의 그림을 원시 HTML에 포함해 놓쳤다. | HTML과 동일한 파서, 수식 전처리, 페이지 경계를 사용한다. | `test_original_archive.py`에서 두 ZIP 모두 표 바로 다음과 다음 페이지의 누락 그림은 409, 코드와 수식 안의 예시는 200이었다. |
| 11 · P2 | 실패 기록의 읽기·JSON·형식 오류가 그대로 라우트 밖으로 전파됐다. | 사라진 기록은 빈 목록으로 읽는다. 손상 상태에서는 이미지·ZIP을 409로 막고 HTML은 경고와 본문, 뷰어는 준비된 원본 0쪽을 표시한다. | `test_api_derived.py`에서 잘린 JSON, 객체, 불리언, 0, 잘못된 인코딩과 읽기 도중 파일 소실을 검사했다. 처리되지 않은 500은 0건이었다. |
| 12 · P2 | XHR 중단을 작업 취소로 안내하고 전송 중인 파일까지 재시도 목록에 남겼다. | 접수 여부가 불명확한 파일을 선택에서 빼고 목록을 갱신한다. 미전송 파일만 전송 전 취소로 표시한다. | `upload-runtime.test.mjs`, `resilience.e2e.mjs`에서 서버 접수 후 응답 전 중단과 재시작을 재현했다. 중복 POST는 0건이었다. |
| 13 · P2 | 클라이언트가 떠난 뒤에도 Q&A가 공급자 응답을 기다리며 슬롯을 점유했다. | ASGI 연결 종료를 감시한다. 공급자 비동기 작업을 취소하고 정리를 기다린 뒤 슬롯을 반환한다. | `test_api_qa.py`에서 상한 1로 정리 중 429와 정리 후 200을 확인했다. 로컬 HTTP의 헤더·본문 대기 중 취소 6회 모두 연결이 닫히고 다음 질문이 성공했다. 브라우저 초안도 복원됐다. |
| 14 · P2 | 진행률 쓰기가 동기화 없이 이전 성공본을 포함한 `state.json`을 교체했다. | 성공본 정보가 있는 모든 상태 교체에서 파일과 상위 디렉터리를 동기화한다. | `test_translate_engine.py`에서 14개 유닛을 두 번 실행해 중간 진행률을 포함한 성공본 보유 상태의 모든 쓰기가 동기화 경로를 사용함을 확인했다. |
| 15 · P3 | 주소가 없는 이미지도 `complete=true`여서 지연 로드 이벤트를 놓쳤다. | 문서에 그림을 붙이기 전 리스너를 등록한다. 완료·오류 시 좌표 색인을 갱신하고 개별·연동 모드별 기준으로 위치를 맞춘다. | `reader-rail.test.mjs`와 Chromium에서 검증했다. 브라우저 자동 보정을 끄고 그림이 173px 늘어날 때 읽던 2쪽의 위치 차이는 0.33px였다. |
| 16 · P3 | PCI 순번을 그대로 NVIDIA 인덱스로 전달해 다른 카드의 메모리를 읽을 수 있었다. | 사전 점검과 벤치마크가 장치 목록 정렬·선택을 공유한다. `BENCH_GPU`가 우선하며 UUID로 표본을 요청하고 인덱스·PCI·UUID를 대조한다. | `test_ci_ops_contracts.py`에서 역순 장치, 명시적 지정, 식별 오류를 확인했다. 실제 두 카드의 선택과 교차 지정도 일치했다. 미확인 장치에 대체 측정값이 기록된 경우는 0건이었다. |

### 재생과 실기기 검증

[재생 결과](../benchmark_docs/unlimited2/validation/2026-12-15/replay.json)는 고정된 OCR 출력으로
수정 전후의 작업을 별도 저장소에 생성해 비교했다. 5종 37쪽 모두 원문·모의 번역 Markdown
SHA-256이 같았다. 원문 ZIP은 페이지 PNG 37개와 그림 36개를 포함했다. 두 ZIP의 CRC와
그림 참조, 독립 HTML의 이미지 수와 서버 링크 부재, 단일·대조 PDF 각 37쪽을 확인했다.
신규 번역 137개, 캐시 179개, 원문 유지 0개, 대상 제외 30개로 이전과 일치했다.

[RTX 5070 Ti 측정](../benchmark_docs/unlimited2/validation/2026-12-15/cuda.json)은
고정 리비전 `c14071b549f4fcab10909f3c4acc6a2edb366947`과 SGLang
`0.5.20.dev13+g75b9b06b02`, BF16, 200 DPI, 청크 8쪽, 동시 요청 1을 사용했다.
WSL2의 격리된 로컬 서버에서 각 문서의 준비 실행 1회와 측정 3회를 수행했다.
모델 입력 픽셀, 준비 실행을 포함한 20개 출력의 SHA-256, 문서별 품질 지표가
[12월 13일 측정](../benchmark_docs/unlimited2/validation/2026-12-13/cuda.json)과 일치했다.

| 문서 | 쪽 | OCR 중앙값(초) | 첫 텍스트 중앙값(초) | 측정 3회 중 최대 VRAM(MiB) |
|---|---:|---:|---:|---:|
| en-mixed | 2 | 1.416 | 0.305 | 10,609 |
| ko-report | 1 | 1.512 | 0.183 | 10,613 |
| scan | 1 | 1.658 | 0.442 | 10,609 |
| columns | 1 | 1.714 | 0.175 | 10,609 |
| long-32 | 32 | 23.261 | 1.029 | 11,543 |

위 5종에서 장치 확인을 통과한 표본은 총 710개다. 측정 파일은 전체 UUID를 기록한다. 이 보고서에는
사전 점검과의 일치 여부, 카드 이름, PCI 주소와 NVIDIA 인덱스를 남겼다. 표의 메모리는
카드 전체 사용량이고 같은 호스트에서 CPU 테스트도 진행했으므로 시간을 성능 개선의 근거로
사용하지 않는다. 표 구조 19/19, 셀 228/228, 수식 전사 18/19로 `ko-report`의 기존 수식 오류가 남았다.

같은 RTX 5070 Ti 서버에서 공개 샘플을 두 조건으로 추가 확인했다. 측정 쪽에
`GPU_DEVICE=1 BENCH_GPU=0`을 주면 NVIDIA 0번인 RTX 5070 Ti에서 표본 36개를 얻었다.
`GPU_DEVICE=9`만 지정한 경우에는 OCR이 완료돼도 네 번 모두 유효 표본 0개와
`peak_vram_mib=null`을 기록했다. 두 조건 모두 OCR 출력 해시는 유지됐다.

### 자동화 및 호환성

[검증 집계](../benchmark_docs/unlimited2/validation/2026-12-15/checks.json)에서 실행별 결과와
환경을 확인할 수 있다. 선택 확장 설치 전후에는 같은 Python 3.12 환경과 고정 토크나이저를
사용했다. C++ 모듈은 임시 경로에 빌드해 설치 상태를 전환했다. 중복 실행은 합산하지 않았다.

| 검증 | 결과 |
|---|---|
| 백엔드 전체, 선택 C++ 미설치 | 2,571개 통과, 34개 건너뜀, 실패 0개 |
| 백엔드 전체, 선택 C++ 설치 | 2,572개 통과, 33개 건너뜀, 실패 0개 |
| C++ 연산 비교 | 미설치 경로 42개 통과·1개 건너뜀, 설치 후 백엔드 연산과 C++ 패리티 66개 통과 |
| 프론트엔드 | 기존 404개와 회귀 18개를 합쳐 422개 통과 |
| Playwright Chromium | 모의 OCR 120개, CUDA OCR 119개 통과. 번역과 Q&A는 모의 공급자를 사용했다. 두 OCR 모드 모두 원문 ZIP의 데스크톱 SSE, 모바일 폴링, 서비스 전환·새로고침을 통과했다. |
| 장애 복구 | 12개 브라우저 시나리오를 3회 연속 통과하고 최종 저장 변경 뒤 다시 통과했다. |
| 대기열 조회 | 합성 작업 5,000건에서 500행을 조회하는 함수를 버전별 7회씩 8세트, 순서를 바꿔 실행했다. 세트별 중앙값의 중앙값은 수정 전 1.206ms, 수정 후 1.207ms였다. 모든 순번이 일치했다. 네트워크와 JSON 인코딩은 제외했다. |
| 추가 기능 검증 | 저장소 논문 앞 6쪽을 실제 CUDA로 읽고 모의 번역·PDF·뷰어·CropBox 등 46개를 통과했다. 공개 샘플의 모의 번역 장애 주입과 워커 복구도 33개 통과했다. |
| API 호환성 | 변경 전후 OpenAPI의 경로 27개와 동작 29개, 요청 본문과 응답 스키마가 같다. 파일 GET에 선택 쿼리 `run_id`만 추가했다. |
| 설치 및 릴리스 | Ruff, `uv lock --check --offline`, 격리된 `npm ci --offline`, 백엔드 60개와 해시로 설치한 CUDA 208개 패키지의 `uv pip check`, CPU·CUDA·Ollama Compose 구성, CI·릴리스의 로컬 버전 검사 `v0.1.0`을 통과했다. |
| 보호 범위 | [기존 SHA-256 목록](../benchmark_docs/unlimited2/validation/2026-12-13/protected.sha256) 30/30 일치. Linux에서 Apple Silicon 실기기 검증은 수행하지 않았다. |

[저장 장애 대조](../benchmark_docs/unlimited2/validation/2026-12-15/storage.json)에서는
실제 쓰기 권한을 제거한 작업 디렉터리로 기동했다. 대기 작업 3건 중 해당 작업만 오류로
끝났고 이어서 제출한 작업도 완료됐다. 별도로 ext4와 tmpfs에서 각각 16가지 파일·디렉터리
오류를 주입하고 매번 저장소를 두 번 다시 열었다. 응답과 재시작 결과의 불일치는 0건이었다.
보존 또는 격리된 PDF와 Markdown은 바이트까지 비교했다. 이 실험은 운영 디스크의 전원을
차단하지 않고 저장 함수 실패와 재시작을 재현한 것이다.

### 추가 발견과 운영상 주의

- 읽기 전용으로 바뀐 저장소에서는 롤백과 격리 이동이 동시에 실패할 수 있다. 별도 보호 표식
  `.delete-pending-{id}`를 먼저 동기화하고 삭제 기록이 확정된 뒤에만 제거한다. 두 단계 각각에서
  후속 쓰기를 거부하고 재시작해도 PDF가 보존됐다. 빈 기록, 잘린 기록, 다른 ID도 격리한다.
- 평가기가 한국어 원문 유지 사유 `preserved`를 좌표 변경으로 오인했다. 원문이 유지된 블록의
  사유만 허용하고 좌표 검사는 유지한다. 레이아웃에서 조립한 Markdown 5개를 별도로 구분한 뒤
  5종의 미확인 유닛은 0개다. 작업 메타가 없는 단독 실행도 저장된 구분자로 평가할 수 있다.
- 번역 SSE 헤더 전송과 첫 상태 조회 사이에 작업을 삭제하면 열려 있는 스트림에서
  취소 이벤트를 보내고 종료한다. 완료 응답에 `needs_repair`가 함께 오면 복구 표시가 우선한다.
- [서비스 구조와 복구 절차](SERVICE_ARCHITECTURE.md)와 [GPU 측정 방법](UNLIMITED_OCR_2.md)을
  갱신했다. 기존 작업과 `.env`를 유지했다. 일괄 재번역·강제 이식·원격 push·운영 배포는 하지 않았다.
  [당시의 DiskCache 감사 예외](https://github.com/Chedrian07/PDF-OCR-Translator/blob/eb55624ba129555a6a6be1ddb6c0b57ac76d10a2/services/unlimited_ocr2/audit-policy.json)는 2026년 11월 30일 만료된
  상태를 유지했다. 이후 [CI #181](https://github.com/Chedrian07/PDF-OCR-Translator/actions/runs/49482627879) 대응으로
  공용 잠금 파일의 filelock·opentelemetry-api를 갱신하고 CUDA의 만료된 예외를 제거했다.
  위 30개 파일의 해시는 해당 변경 전 기준이다. [현재 감사 정책](UNLIMITED_OCR_2.md#dependency-audit)을 참조한다.

---

## 2026년 12월 13일 · 이전 개발 기록

2026년 12월 13일 · 비교 기준 `0bc96d5e2f7f11f7e202a452ea4c53fc2e418d37`

**검토 항목 01–23을 구현했다.** RTX 5070 Ti에서 고정 모델로 5개 문서 37쪽을 읽었고,
수정 전후 모든 실행에서 OCR Markdown의 SHA-256이 일치했다. CPU와 CUDA를 교대로 띄워
기존 작업을 열었으며, MLX 보호 파일 30개의 해시는 전부 일치했다. 24번은 계획대로 보류했다.

**실제 번역 공급자 검증은 완료하지 못했다.** 공개 `en-mixed.pdf`의 실제 GPU OCR, 스트리밍,
원문 다운로드까지 성공했다. 설정된 공급자가 준비 확인과 모델 목록 조회에 HTTP 502를 반환해
실제 문서 번역을 시작하지 못했다. [실행 기록](../benchmark_docs/unlimited2/validation/2026-12-13/provider.json)에
중단 지점이 있다. 아래 번역과 Q&A 검증은 별도로 표시한 모의 공급자 결과다.

## 1. 변경 범위

- **작업 저장** — 검증 중인 PDF는 비공개 디렉터리에 둔다. 필수 정보까지 저장한 작업만
  공개하고 큐에 넣는다. 실행·종료 상태의 저장 오류를 사용자에게 알리고, 저장하지 못한
  완료 상태를 SSE로 내보내지 않는다. 삭제 요청은 실제 파일 정리 전에 디스크에 기록한다.
- **OCR** — 유일한 운영 모델은 `baidu/Unlimited-OCR-2`다. CUDA는 고정 SGLang,
  CPU·Metal은 torch, Apple Silicon의 기본 경로는 기존 MLX다. 토큰 상한을 만난 페이지와
  정상 종료를 구별하고, 완료가 확인된 앞 페이지를 살린다. 본문 문자 수에 좌표를 포함하지 않는다.
- **번역과 내보내기** — 실행별 파일을 검증한 뒤 `state.json`의 `last_success`를 교체한다.
  다운로드 요청은 처음 선택한 성공본에 고정된다. 실패한 시도의 부분 파일이 기존 PDF,
  좌표, HTML, Markdown, ZIP, 품질 리포트에 섞이지 않는다.
- **뷰어** — 문서 로딩, 좌표 요청, 본문 렌더, 스크롤, 메모, 다운로드를 별도 모듈로 분리했다.
  요청 중인 문서와 실제 표시 중인 문서를 구분하고 작업 ID·언어·화면 전환 순번을 확인한다.
  본문이 먼저 오면 즉시 읽을 수 있고, 좌표가 도착하면 같은 위치에 블록을 연결한다.
- **배포** — CPU와 CUDA 웹 서비스는 같은 작업 저장소를 교대로 사용한다. 기본 Docker
  이미지에서는 C++ 빌드를 뺐다. 소스와 `make setup-native`, Apple Silicon 설치 과정은 유지했다.

[서비스 구조와 복구 절차](SERVICE_ARCHITECTURE.md)에서 파일 배치와 API별 동작을,
[운영 문서](UNLIMITED_OCR_2.md)에서 설치·장치 선택·고정 버전을 확인할 수 있다.

## 2. 검토 항목별 처리 상태

검증 근거의 Python 파일은 [backend/tests](../backend/tests/), 브라우저 파일은
[frontend/tests/e2e](../frontend/tests/e2e/)에 있다.

| 번호 | 상태 | 수정과 검증 근거 |
|---|---|---|
| 01 | 완료 | 조회 중 문서별 동작을 잠그고 응답 ID·결과 링크를 검증한다. `resilience.e2e.mjs`에서 A→B→A, 잘린 200, 잘못된 ID, 404 모두 오삭제 0건이었다. |
| 02 | 완료 | `test_durable_jobs.py`에서 접수·실행·완료별 쓰기 실패를 주입했다. 접수 실패는 507, 이후 실패는 오류로 끝나고 다음 정상 작업이 처리됐다. 손상 작업의 PDF와 Markdown도 보존됐다. |
| 03 | 완료 | CI·릴리스가 `scripts/verify_release.py`를 공유한다. `v0.1.0`은 통과했고 잘못된 버전과 브랜치는 거절됐다. |
| 04 | 완료 | SGLang 종료 사유 뒤의 토큰 ID와 torch의 강제 마커·EOS를 확인한다. `test_sglang.py`, `test_unlimited_engine.py` 및 실제 CUDA·CPU 제한 실험으로 확인했다. |
| 05 | 완료 | 좌표를 뺀 20줄은 100자로 계산됐다. 두 OCR 모드 모두 내용이 있는 페이지의 빈 결과를 알린다. `test_sglang.py`, `test_original_archive.py`가 검증한다. |
| 06 | 완료 | 상자별로 그림 참조를 정렬했다. 잘못된 상자, 반복 태그, 여러 상자, 누락된 번역 그림과 두 ZIP 범위를 `test_original_archive.py`에서 검사했다. |
| 07 | 완료 | `test_api_derived.py`에서 두 번째 페이지만 실패시켰다. 실패 이미지를 정상 캐시에 넣지 않았고 재요청 시 2쪽만 렌더했다. 이미지가 없을 때 HTML 본문이 보인다. |
| 08 | 완료 | `test_publication.py`에서 본문·인덱스·좌표·보고서·최종 상태 쓰기 실패와 공개 직전 취소를 주입했다. 공개 직전과 직후 두 PDF·HTML·ZIP·본문·페이지 이미지·좌표·리포트의 버전도 대조했다. 손상본은 캐시로 복구됐다. |
| 09 | 완료 | `test_api_translate.py`의 잘못된 JSON·문자열 불리언·숫자·배열 등 10개 입력은 모두 422이고 번역 호출은 0건이다. |
| 10 | 완료 | `test_translate_client.py`에서 로컬 HTTP 서버의 첫 응답 헤더를 보류하고 취소했다. 상한 1에서 첫 전송 종료 전 두 번째 요청 도착은 0건이다. |
| 11 | 완료 | `test_durable_jobs.py`에서 검증 중 조회·삭제 불가, 실행 중 삭제 204 직후 목록 제외·404, 즉시 복사한 저장소의 재시작 미복원을 확인했다. |
| 12 | 완료 | 앱이 번역·HTTP 전송·폰트 보정·PDF 예열 스레드의 종료를 관리한다. `test_durable_jobs.py`와 `test_api_lifecycle.py`에서 취소·소유권 해제 순서를 확인했다. |
| 13 | 완료 | `resilience.e2e.mjs`에서 문서별 초안, 실패·취소 시 입력 복원과 2,000자 선택 설명 전송을 검증했다. `document.test.mjs`는 1,973·1,974·2,000자를 검사한다. |
| 14 | 완료 | `test_llm_providers.py`에서 빈 choices, null, length, incomplete, 잘못된 JSON 구조를 검사했다. 잘린 답을 정상 답변으로 표시하지 않는다. |
| 15 | 완료 | `test_translate_engine.py`의 축퇴 출력 사례에서 최종 집계가 7개에서 5개로 맞춰졌다. 번역 0개, 캐시 0개, 원문 유지 5개다. |
| 16 | 완료 | 1,187px와 1,280px 모두 가로 초과가 0px다. 390px에서는 목차를 닫고 원문부터 보여 주며 목차 선택 후 다시 접힌다. |
| 17 | 완료 | `result.pages.json`에 길이와 체크섬을 저장한다. 본문에 포함된 `[page]`, 한글과 이모지 구분자, Windows 줄바꿈과 이전 파일에서 페이지 대응을 `test_translate_engine.py`로 확인했다. |
| 18 | 완료 | 영어 문장이 없는 한·중·일 사례에서 공급자 호출이 없었다. `resilience.e2e.mjs`로 대상 0개 사유와 원문 유지 표시를 확인했다. |
| 19 | 완료 | `test_translate_segment.py`, `test_translate_masking.py` 및 번역 골든 테스트에서 Setext, 코드펜스, 표, 수식, 인용, 상대 링크를 확인했다. |
| 20 | 완료 | 모델 대기·영역 재처리 상태를 SSE 및 조회에 같이 반영한다. 원본 PNG 증감도 ETag에 반영한다. `test_durable_jobs.py`, `sse-runtime.test.mjs`와 502 주입 E2E로 확인했다. |
| 21 | 완료 | 목록마다 대기 순위를 한 번 계산한다. 5,000건에서 500행 반환 중앙값은 1.23ms다. 숨김 상태의 목록 조회는 측정 구간에 0건이었다. |
| 22 | 완료 | 업로드·상세·질문·내보내기에 기한과 취소·재시도 동작을 두었다. HTTP 200 헤더 뒤 JSON 일부만 수신한 브라우저가 시간 초과 후 재시도에 성공했다. 좌표 지연 중 본문 표시와 문서별 PDF 다운로드도 확인했다. |
| 23 | 완료 | 두 GPU의 사전 점검과 컨테이너 내부 이름이 일치했다. 실제 CUDA→CPU→CUDA 교대 기동 후 원문 체크섬과 작업별 런타임이 보존됐다. |
| 24 | 후속 | MLX 전용 코드·테스트는 변경하지 않았다. 플랫폼별 검증과 알려진 이전 문제는 8절에 구분했다. |

## 3. 화면과 응답성

Playwright Chromium에서 별도 데이터 디렉터리와 동일한 공개 2쪽 PDF, 100 DPI,
테스트 엔진을 사용했다. 가로 초과는 `.main.scrollWidth - .main.clientWidth`다.
사이드바와 패딩을 제외한 실제 가용 폭을 기준으로 열을 배치한다.

| 창 너비(px) | 768 | 1,024 | 1,050 | 1,051 | 1,100 | 1,187 | 1,280 | 1,366 | 1,600 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 이전 초과(px) | 0 | 0 | 0 | 277 | 228 | 141 | 48 | 0 | 0 |
| 변경 후 초과(px) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

| 화면 | 이전 | 변경 후 |
|---|---|---|
| 1,187px | ![이전 노트북 화면](../benchmark_docs/unlimited2/validation/2026-12-13/baseline-reader-1187.png) | ![수정한 노트북 화면](../benchmark_docs/unlimited2/validation/2026-12-13/after-reader-1187.png) |
| 1,280px | [오른쪽 잘림](../benchmark_docs/unlimited2/validation/2026-12-13/baseline-reader-1280.png) | [두 열 전체](../benchmark_docs/unlimited2/validation/2026-12-13/after-reader-1280.png) |
| 390px 전체화면 | ![목차가 원문을 가린 이전 화면](../benchmark_docs/unlimited2/validation/2026-12-13/baseline-viewer-390.png) | ![원문부터 보이는 모바일 화면](../benchmark_docs/unlimited2/validation/2026-12-13/after-viewer-390.png) |

[브라우저 측정 기록](../benchmark_docs/unlimited2/validation/2026-12-13/browser.json)에서
입력 후 본문 영역 생성까지의 1회 관측값은 1,187px에서 851→852ms, 390px에서
862→851ms였다. API 요청은 표시 구간에 각각 17→17건과 18→18건이었다.
`document.hidden`과 `visibilitychange`로 숨김을 모의한 11.1초 동안에는 각각 3→0건,
2→0건이었다. 절대 시간은 초기 PDF 워커 기동과 스케줄링의 영향을 받는다.

[목록 벤치마크](../benchmark_docs/unlimited2/validation/2026-12-13/queue.json)는 모든 작업이
대기 중인 합성 데이터로 목록 함수를 7회 실행한 중앙값이다. 네트워크와 응답 JSON 변환은 제외했다.

| 대기 작업 | 반환 행 | 이전(ms) | 변경 후(ms) |
|---:|---:|---:|---:|
| 500 | 50 | 2.94 | 0.11 |
| 500 | 500 | 37.85 | 0.48 |
| 2,000 | 500 | 136.80 | 0.72 |
| 5,000 | 500 | 428.84 | 1.23 |

기존 검토의 327.4ms와 별도로 이 환경에서 기준 커밋을 다시 측정했다. 같은 환경의
5,000건 비교는 **99.7% 단축**으로 목표 70%를 넘었다.

## 4. 실모델 OCR과 품질

평가 입력은 [동결된 PDF와 주석](../benchmark_docs/unlimited2/README.md)이다.
같은 Docker Compose의 SGLang 서버에 먼저 12쪽을 읽혀 메모리를 안정화하고, 기준 커밋과
현재 작업 트리에서 같은 순서로 문서별 예열 1회와 측정 3회를 실행했다.
[입력 해시, 개별 시간, VRAM, 품질 지표](../benchmark_docs/unlimited2/validation/2026-12-13/cuda.json)를 저장했다.

- RTX 5070 Ti 16GB, 200 DPI, BF16, 동시 요청 1, 청크 8쪽, multi 전역 뷰 1,024px.
- 모델 리비전 `c14071b549f4fcab10909f3c4acc6a2edb366947`, SGLang `0.5.20.dev13+g75b9b06b02`,
  torch `2.13.0+cu130`, torchvision `0.28.0+cu130`. 두 버전의 모델 입력 픽셀 해시가 일치했다.
- 표의 OCR 시간은 이미 렌더한 PNG부터 스트림 수신과 후처리·결과 저장까지의 중앙값이다.
  첫 텍스트는 클라이언트가 처음 받은 비어 있지 않은 델타다. GPU 전체 메모리를 100ms 간격으로
  표본 측정한 최대값은 두 버전 모두 문서마다 **11,414 MiB**였다.

| 문서 | 쪽 | OCR 초 이전 → 이후 | 첫 텍스트 초 이전 → 이후 | 정규화 CER 양쪽 | 그림 / 정답 | 일치한 표 셀 | 일치한 수식 |
|---|---:|---:|---:|---:|---:|---:|---:|
| en-mixed | 2 | 1.369 → 1.368 | 0.286 → 0.277 | 0% | 2/2 | 12/12 | 1/1 |
| ko-report | 1 | 1.486 → 1.479 | 0.171 → 0.172 | 6.67% | 1/1 | 12/12 | **0/1** |
| scan | 1 | 1.595 → 1.570 | 0.397 → 0.391 | 6.67% | 1/1 | 12/12 | 1/1 |
| columns | 1 | 1.723 → 1.703 | 0.186 → 0.167 | 0% | 0/0 | 해당 없음 | 해당 없음 |
| long-32 | 32 | 22.388 → 22.353 | 0.897 → 0.870 | 0% | 32/32 | 192/192 | 16/16 |

두 버전의 표 구조는 19/19, 셀은 228/228, 수식 전사는 18/19였다. 다단 문서의 읽기 순서
표식 16개를 모두 찾았고 순서 쌍 정확도는 1.0이었다. 그림 평균 IoU는 en-mixed·long-32에서
0.9982, ko-report에서 0.9822였다. scan에는 IoU 주석이 없다. CER은 공백·구두점과 일부
수식 표기를 정규화한 진단값이다. **ko-report의 수식 오류는 두 버전에 공통**이며, 작은
시간 차이를 전체 문서에 일반화하지 않는다.

### 제한, 취소와 실제 장치 전환

- CUDA에서 페이지 상한 15토큰과 강제 `stop`을 확인했다. 두 페이지 중 첫 페이지의
  잘림을 감지했다. 12쪽 요청은 첫 출력 후 약 25ms에 취소됐고 바로 이어진 두 페이지 OCR은
  독립 실행과 바이트가 같았다. 별도 12쪽 요청에서는 마커 12개와 그림 12개를 확인했다.
- CPU 호스트에서 torch FP32로 같은 샘플 첫 쪽을 읽었다. 14토큰에서는 상한 오류를
  감지했고 6,144토큰에서는 제목·본문을 읽었다. 정상 추론은 34.548초, 해당 프로세스의
  최대 RSS는 16,197,744 KiB였다. CPU의 수정 전 속도와 메모리는 측정하지 않았다.
- 격리한 Compose 프로젝트에서 CUDA 웹으로 두 쪽을 업로드하고 원문 ZIP까지 확인하는 데
  첫 실행 2.328초, 재검증 2.309초가 걸렸다. CPU 웹의 지연 로딩을 포함한 첫 한 페이지는
  87.51초였다. 쪽수와 초기화 조건이 달라
  두 값을 장치별 속도 비교에 쓰지 않았다. 양방향 전환 후 원문 SHA-256과 provider·runtime이
  처음 처리한 장치와 일치했다.

## 5. 번역 및 다운로드 재생 비교

[재생 결과](../benchmark_docs/unlimited2/validation/2026-12-13/replay.json)는 2026-10-31에
기록한 모델 출력을 주입해 같은 PDF를 100 DPI로 렌더하고 후처리·병합·모의 번역·내보내기를
실행한 값이다. `scripts/replay_unlimited2.py`는 외부 모델 요청을 보내지 않는다. 실제 추론
측정은 4절에 따로 기록했다.

| 측정 항목 | 이전 | 변경 후 |
|---|---:|---:|
| 업로드·렌더·후처리 합계 | 1.883초 | 1.835초 |
| 모의 번역 대기 합계 | 0.474초 | 0.504초 |
| 내려받기와 무결성 확인 합계 | 8.515초 | 8.431초 |
| 상위 프로세스 최대 RSS | 193,856 KiB | 185,880 KiB |
| 모의 공급자 호출 | 138회 | 138회 |
| 신규 번역 / 캐시 / 원문 유지 / 대상 제외 | 137 / 179 / 0 / 30 | 137 / 179 / 0 / 30 |
| 원문 ZIP 페이지 PNG / 그림 | 37 / 36 | 37 / 36 |
| 단일 PDF / 대조 PDF | 37 / 37쪽 | 37 / 37쪽 |
| 문서별 원문 / 번역 Markdown 해시 일치 | 비교 기준 | 5/5 · 5/5 |

문서별 1회 관측이며 API 폴링과 작업 중첩이 포함된다. RSS는 자식 PDF 워커와 GPU 메모리를
제외한다. 양쪽에서 HTML 내부 페이지 이미지 수와 서버 참조 부재, 두 ZIP의 CRC·Markdown
그림 참조, PDF 페이지 수를 검사했다. scan과 ko-report는 번역 대상이 0개여서 모의 공급자
호출도 0회였다. 화면에서는 대상이 없는 이유를 표시한다.

추가로 저장소의 연구 논문 샘플 앞 6쪽을 150 DPI로 렌더해 실제 CUDA와 로컬 모의 번역으로 읽었다.
`verify_e2e.py`의 OCR·번역·PDF·뷰어·CropBox 기능 검사 46개를 통과했다. 원문과 번역
레이아웃의 페이지·블록 수가 같고, 단일·대조 PDF는 각각 6쪽이었다. CropBox 검사에서
페이지 바깥으로 나간 줄은 0개였다. 일부 조밀한 블록에는 6.3pt까지 축소한 조판 경고가 남았다.
기계적인 구조 검사는 실제 번역의 의미 정확도나 작은 글자의 가독성을 보장하지 않는다.

## 6. 자동화와 배포 검증

[테스트 집계와 장치별 실행 기록](../benchmark_docs/unlimited2/validation/2026-12-13/checks.json)에
각 실행의 결과를 남겼다. 선택 모듈 실행과 개별 테스트는 전체 검증과 중복되므로 합산하지 않는다.

| 검증 | 결과 |
|---|---|
| 기준 커밋 | 프론트엔드 392개 통과. 백엔드는 2,418개 통과·35개 건너뜀 후, 격리 복사본에 Git 인덱스를 복원하고 Docker 입력 목록 검사 1개를 재실행해 통과했다. |
| 백엔드 전체, C++ 미설치 | 2,504개 통과, 35개 건너뜀, 실패 0개 |
| 백엔드 전체, C++ 설치와 고정 토크나이저 캐시 | 2,506개 통과, 33개 건너뜀, 실패 0개 |
| 네이티브 단독 비교 | 미설치 경로 42개 통과·1개 건너뜀. 확장 설치 후 백엔드 연산과 C++ 패리티 66개 통과 |
| 프론트엔드 | 기존 392개와 추가 12개를 합해 404개 통과 |
| Playwright Chromium | 모의 전체 흐름 120개, 실제 CUDA와 모의 번역·Q&A 119개 통과. 장애 복구 10개 시나리오는 3회 연속 통과 |
| Markdown ZIP | 모의 OCR과 실제 CUDA에서 각각 데스크톱 SSE, 모바일 폴링, 서비스 전환·새로고침 복원 통과 |
| 린트·잠금 | Ruff, `uv lock --check --offline`, CUDA 208개 패키지 해시 동기화와 `uv pip check` 통과 |
| 컨테이너 | Linux amd64 웹 및 SGLang 이미지 빌드, 웹 이미지 스모크, CUDA·Ollama Compose 구성 검증 통과 |
| 릴리스 | CI와 릴리스 YAML의 버전 검사 명령을 로컬에서 추출해 통과했다. GitHub 원격 워크플로·레지스트리 업로드·운영 배포는 실행하지 않았다. |
| 외부 번역 공급자 | 준비 확인 HTTP 502로 실제 번역과 해당 성공본의 내보내기 미검증. 실제 외부 Q&A도 실행하지 않았다. |

추가로 발견한 CUDA 의존성 문제를 해결했다. 기존 torchvision 0.29.2가 torch 2.14 이상을
요구해 공식 휠의 torch 2.13.0과 맞지 않았다. CUDA 서비스의 torchvision만 호환 버전으로
고정하고 이미지 빌드에 패키지 호환성 검사를 추가했다. CPU·Metal·MLX 의존성은 유지했다.

최종 검증 중 두 가지 예외도 고쳤다. 공급자가 표나 목록을 한 줄로 합치거나 링크의
괄호를 없애면 내보낸 문서는 원문을 유지하면서 리포트는 번역으로 셌다. 해당 블록은
`markdown-structure`로 집계하고 잘못된 응답은 유닛 캐시에서 뺀다. 또한 CRLF가 있는
사용자 지정 구분자는 읽을 때 줄바꿈이 변환돼 체크섬과 어긋났다. 새 파일은 저장된
문자열 그대로 검사하고 인덱스가 없는 이전 파일은 줄바꿈을 통일한 뒤 분리한다.

**별도 릴리스 주의점** — [당시 감사 정책](https://github.com/Chedrian07/PDF-OCR-Translator/blob/eb55624ba129555a6a6be1ddb6c0b57ac76d10a2/services/unlimited_ocr2/audit-policy.json)의
DiskCache 예외는 2026-11-30에 만료됐다. 감사 예외를 연장하지 않았다. 버전 검증은 통과했지만
원격 CI 전체와 의존성 감사 통과 여부는 별도 확인이 필요하다.

## 7. 설치, 운영과 기존 데이터

GPU를 바꾸려면 `.env`의 `GPU_DEVICE` 또는 셸에서 PCI 순번 하나를 지정한다. 이 환경에서
0은 RTX 5070 Ti, 1은 RTX 5060 Ti였다. 사전 점검과 실제 컨테이너 내부에서 두 선택을 모두
확인했고 잘못된 순번 9는 거절됐다. 실험에는 별도 Compose 프로젝트와 루프백 포트,
격리된 모델 캐시와 작업 볼륨을 사용했다. 사용자 `.env`와 기존 작업은 그대로 유지했다.

```bash
python3 scripts/check_cuda_environment.py
docker compose stop ocr-cpu
docker compose --profile cuda up -d --build ocr-cuda
docker compose --profile cuda exec -T unlimited-ocr2 python -c 'import torch; print(torch.cuda.get_device_name(0))'
curl -fsS http://127.0.0.1:8001/api/health
```

CPU로 전환할 때는 `docker compose --profile cuda stop ocr-cuda unlimited-ocr2` 이후
`docker compose up -d --build ocr-cpu`를 실행한다. 기존 프로젝트와 볼륨을 유지한다.

이전 모델의 독립 서비스와 v1 벤더 소스는 기준 커밋에서 이미 제거돼 있었다. 이번에는
삭제된 서비스의 릴리스 참조, 사용하지 않는 텍스트 레이어 블록·그림 추출 함수,
이전 모델 선택 분기·메모리 설정·빌드 예외·실행 예시를 정리했다. 이전 문서의 경고·그림
전용 레이아웃을 읽는 호환 경로와 과거 측정 기록은 보존했다. v2의 DeepSeek 구성 요소,
DASH 연산, SGLang 실행 코드, PDF 정합·충실도·폰트 측정도 유지했다.

기존 `result.ko.md`·`layout.ko.json`과 다운로드 URL은 계속 읽을 수 있다.
메타 손상 시 `jobs/.recovery/`에서 원본과 결과를 확인하고 같은 시점의 백업으로 복구한다.
미완료 실행이 있어도 이전 성공본은 유지된다. `force=false` 복구는 기존 캐시를 사용하지만
누락된 문장에는 공급자 비용이 발생할 수 있다. 실행별 파일이 남으므로 디스크 사용량을
점검해야 한다. [상세 복구 순서](SERVICE_ARCHITECTURE.md#복구-절차)를 참조한다.

## 8. MLX 보호와 후속 작업

[보호 파일 SHA-256](../benchmark_docs/unlimited2/validation/2026-12-13/protected.sha256)으로
MLX 어댑터, 벤더 전체 18개, 전용 테스트 8개, Makefile, 백엔드 의존성 선언과 잠금을 대조했다.
30/30 일치했다. 자동 장치 우선순위, 프롬프트 상수, `setup-mlx`, `setup-metal`,
`test-mlx-real` 명령과 기존 Apple Silicon 자료를 보존했다.

별도 Linux CPU 환경에 MLX 0.32.3과 고정 토크나이저를 준비해 공통 프롬프트·이미지,
토크나이저 스트리밍, 희소 어텐션 수치 비교와 관련 테스트를 실행했다. 84개 통과,
29개 건너뜀이다. Apple GPU 실기기 결과는 없다.

다음은 기존 검토에서 확인한 24번의 후속 범위다. 이전 진단에서 플랫폼 조건을 임시로
변경해 관측한 실패 3개와 준비 오류 2개는 이번 정상 실행의 실패 건수에 포함하지 않았다.

1. `test_mlx_generate.py`에서 프롬프트를 포함하는 이전 n-gram 기대값 두 건을 다시 검토한다.
2. `test_mlx_runtime.py`와 `test_mlx_engine.py`의 축소 설정에 필요한 DASH/page2d 필드와 실제 마커 ID를 확인한다.
3. 단일 페이지·예열 프롬프트를 실제 어댑터 경로로 비교하고, Apple GPU에서 양자화·캐시·생성 결과를 검증한다.
4. MLX 벤더 내부의 이전 어텐션과 캐시, n-gram 보조 코드 정리는 독립 변경으로 진행한다.

**2026-12-25 갱신:** 네 가지를 모두 처리했다. Apple M4 Max에서 v2 가중치로 검증했고, 결과는
[운영 문서](UNLIMITED_OCR_2.md#mlx-설정과-측정)에 있다. 위 보호 파일 해시는 2026-12-13 트리의 기록이다.
MLX 파일이 바뀌었으므로 지금 트리와는 일치하지 않는다.

## 9. 재현 명령

저장소 루트에서 실행한다. `backend/.venv`와 Chromium은 설치된 상태를 전제로 한다.
`test:e2e-live`는 설정된 공급자로 요청을 보내므로 비용이 발생할 수 있다.

```bash
(cd backend && uv lock --check && .venv/bin/python -m pytest -rs && .venv/bin/ruff check . ../services)
npm --prefix frontend test
npm --prefix frontend run test:e2e-mock
npm --prefix frontend run test:e2e-resilience
npm --prefix frontend run test:e2e-markdown
PYTHONPATH=backend DISABLE_DOTENV=1 backend/.venv/bin/python scripts/benchmark_job_list.py
backend/.venv/bin/python scripts/replay_unlimited2.py --out /tmp/ocr-replay.json
REF_TYPE=tag RELEASE_TAG=v0.1.0 python3 scripts/verify_release.py
sha256sum -c benchmark_docs/unlimited2/validation/2026-12-13/protected.sha256  # 2026-12-13 트리에서만 일치
docker compose --env-file /dev/null --profile cuda config -q
```

로컬에서 접근 가능한 고정 SGLang 서버를 준비하면 다음도 실행할 수 있다.
Compose의 모델 포트는 기본적으로 내부 전용이다.

```bash
export OCR_SIDECAR_URL=http://127.0.0.1:10000
E2E_OCR_ENGINE=unlimited2 E2E_OCR_DEVICE=cuda npm --prefix frontend run test:e2e-mock
E2E_OCR_ENGINE=unlimited2 E2E_OCR_DEVICE=cuda npm --prefix frontend run test:e2e-markdown
PYTHONPATH=backend DISABLE_DOTENV=1 BENCH_GPU=0 backend/.venv/bin/python scripts/benchmark_unlimited2.py \
  --runtime-url "$OCR_SIDECAR_URL" --pdf benchmark_docs/unlimited2/en-mixed.pdf --out /tmp/en-mixed-ocr
E2E_OCR_DEVICE=cuda npm --prefix frontend run test:e2e-live
```
