# PDF OCR Translator — Unlimited-OCR-2

PDF 업로드 → OCR 스트리밍 → 읽기 뷰·한국어 번역 → HTML/Markdown/ZIP/PDF 내보내기.
모든 제품 OCR 경로는 **baidu/Unlimited-OCR-2**를 사용합니다. CUDA는 공식 SGLang 휠을 기반으로 만든 [OCR 전용 빌드](docs/UNLIMITED_OCR_2.md#dependency-audit),
CPU·Metal은 torch, Apple Silicon 기본 경로는 MLX입니다.

## 연구 라이브러리와 전체 화면 리더

1. PDF를 올리고 **읽기 · 번역**을 선택합니다. 변환이 끝나면 전체 화면에서 원문과 OCR 본문을 함께 읽을 수 있습니다. **배치**에서 순서를 바꾸고 경계선을 끌거나 방향키로 크기를 조절합니다. 좁은 화면에서는 OCR 본문과 PDF를 전환하고 **AI**로 질문창을 엽니다.
2. 문장을 선택하면 설명·번역·질문·강조·주석·인용 도구가 열립니다. **영역 선택**은 원본 이미지의 일부를 첨부합니다. 이미지 지원을 확인한 모델만 `RESEARCH_MODELS`에 등록하세요. 예시는 [.env.example](.env.example)에 있습니다.
3. AI 패널에서 자동 검색, 논문 전체 또는 **쪽 지정**을 고릅니다. 예를 들어 `1, 5-7`은 네 쪽만 사용하며 이전 문답은 제외합니다. 긴 문서는 사용한 구간과 누락된 쪽을 표시합니다. 근거를 누른 뒤 **읽던 곳**을 선택하면 양쪽 읽기 위치와 근거를 열었던 버튼으로 돌아갑니다. 그래프 표의 축·범례·수치는 첨부한 원본과 대조하세요.
   **심층 검증**은 원답과 다른 모델을 고르고 전송 범위를 확인한 뒤 별도로 요청합니다. 원본 이미지가 있는 답변은 이미지 지원이 확인된 모델만 선택할 수 있습니다. 최초 답변은 그대로 남습니다.
4. **분석**에서 요약·용어·자동 강조를 만듭니다. **퀴즈**에서 답을 제출하면 해당 문항의 해설이 공개됩니다. **공용 풀이 기록**에서 다른 브라우저의 회차를 이어 풀거나 오답만 볼 수 있습니다. **다시 풀기**는 점수를 별도 회차에 기록합니다. **노트**에서는 Markdown 편집, 기존 브라우저 기록의 선택적 복사, Markdown·CSV 내보내기를 지원합니다. **인용**에서 서지를 확인한 뒤 인용 형식을 선택하세요.
5. **라이브러리**에서 폴더·태그와 즐겨찾기를 관리하고 제목·서지, 원문, 번역, 요약, 용어 사전, 노트·강조, 태그·폴더로 검색 범위를 좁힙니다. 결과 제목을 누르면 해당 쪽이나 기록이 열립니다. 휴지통에서 문서와 연구 기록을 30일간 복원할 수 있습니다.

**외부 전송은 기본으로 허용됩니다.** 외부 번역·AI와 학술 정보 조회를 차단하려면 **변환 시작** 전에 **외부 전송 허용**을 해제하세요. 한 번에 선택한 PDF 전체에 적용됩니다. 업로드한 뒤에는 문서별 전송 버튼으로 변경할 수 있습니다. 업그레이드하면 휴지통을 포함해 이전 기본값을 쓰던 문서도 허용으로 바뀝니다. 직접 차단한 문서는 차단을 유지합니다.

외부 전송을 허용해도 번역 키가 질문·연구 AI에 자동으로 연결되지는 않습니다. [질문용 공급자 설정](#페이지-qa-ai에게-묻기)에서 모델을 지정하고 `GET /api/health`의 `qa_available`로 기본 공급자 설정을 확인하세요.

**모든 접속자가 같은 문서·진도·연구 기록·전송 정책을 공유합니다.** 개인화와 화면 배치는 브라우저별로 저장되고 미전송 초안은 탭 메모리에 남습니다.

**Semantic Scholar 키는 필요하지 않습니다.** 외부 전송을 허용한 문서에서는 DOI·arXiv 식별자로 서지 정보를 자동 조회할 수 있습니다. 제목만 있는 경우 전송 전에 확인합니다. 내부 인용 연결, 중복 후보와 관련 논문, 수동 서지 편집 및 인용 복사는 외부 학술 조회 없이 사용할 수 있습니다. 라이브러리 또는 인용 탭에서 **허용된 논문의 DOI·arXiv ID 자동 조회**를 해제하면 이 브라우저의 자동 조회가 꺼집니다. 외부에서 요청을 제한하면 재시도 가능 시점과 이전 결과를 표시합니다.

### 업그레이드 전 확인

웹 서비스를 멈추고 `jobs` 전체를 백업하세요. 새 버전은 첫 시작에 기존 작업을 등록하고 `jobs/.library/library.sqlite3`을 만듭니다. SQLite FTS5와 단일 소유권 잠금을 지원하는 로컬 저장소가 필요합니다. 구버전은 휴지통과 전송 차단을 알지 못하므로 새 볼륨에 연결하면 안 됩니다. 자세한 절차는 [서비스 복구 문서](docs/SERVICE_ARCHITECTURE.md)를 참조하세요.

## 빠른 시작 (Docker)

**CPU와 CUDA 중 하나만 실행하세요.** 두 웹 백엔드는 `ocr-data`의 같은 작업을 읽습니다.
동시에 실행하면 두 번째 백엔드가 저장소 소유권을 얻지 못합니다. `.env`가 없을 때만
`cp -n .env.example .env`로 예시를 복사하세요. 로컬 전용 설정은 아래 보안 절에 있습니다.
**v0.1.0을 쓰고 있었다면 시작하기 전에 [0.1.0에서 업그레이드](#010에서-업그레이드)를 따르세요.**

### CPU를 쓰려면

웹 주소는 http://localhost:8000 입니다. CUDA에서 전환할 때는 첫 줄부터 실행합니다.

```bash
docker compose --profile cuda stop ocr-cuda unlimited-ocr2
docker compose up -d --build ocr-cpu
```

### CUDA를 쓰려면

웹 주소는 http://localhost:8001 입니다. `.env`에 `GPU_DEVICE=0`처럼 원하는 PCI 순번을
지정하고 사전 점검 결과에서 장치 이름을 확인하세요. 셸 환경변수가 `.env`보다 우선합니다.

```bash
python3 scripts/check_cuda_environment.py
docker compose stop ocr-cpu
docker compose --profile cuda up -d --build ocr-cuda
docker compose --profile cuda logs -f unlimited-ocr2
```

`ocr-cuda`가 모델 서비스 `unlimited-ocr2`를 함께 시작합니다. 전환 시 작업을 보관하려면
같은 Compose 프로젝트를 사용하고 볼륨을 지우는 `down -v`는 피하세요.

### 작업이 저장되는 곳

작업(원본 PDF·결과·번역)은 Docker 볼륨 `<프로젝트 이름>_ocr-data`에 있습니다. 프로젝트 이름은
기본적으로 폴더 이름이라, 폴더를 옮기거나 이름을 바꾸거나 `-p`를 다르게 주면 **작업 목록이 비어
보입니다**. 작업은 예전 볼륨에 그대로 있습니다. `.env`에 `COMPOSE_PROJECT_NAME=<예전 이름>`
(`docker volume ls`에서 `_ocr-data` 앞부분)을 적으세요.

```bash
docker compose --profile cuda stop ocr-cpu ocr-cuda
make backup BACKUP_DIR=/백업/폴더                       # 이미 있는 폴더
make restore ARCHIVE=/백업/폴더/<파일>.tar.gz           # 볼륨에 작업이 있으면 REPLACE=1 추가
```

백업에는 업로드한 원본 PDF가 들어 있고(소유자만 읽기) 모델 캐시는 들어 있지 않습니다. 웹
이미지가 로컬에 있어야 합니다. `REPLACE=1`은 기존 작업을 지우지 않고 볼륨 안
`before-restore-<시각>` 폴더로 옮깁니다.

### Apple Silicon에서 로컬 실행

```bash
# Apple Silicon
make setup-mlx
make dev
```

화면 위 배지가 `MLX · <칩 이름>`인지 확인하세요. `Metal`이나 `CPU`로 나오면 MLX가 아니라 훨씬 느린
torch로 돌고 있는 것입니다. `.env`에 `OCR_DEVICE`를 적었다면 그 줄을 지우세요. 적지 않았다면 mlx를 쓸 수
없는 것이니 `make setup-mlx`를 다시 실행하세요. 자세한 이유는 로컬 서버의 시작 로그에 나옵니다.

호스트 `.env`의 오타는 키 이름만 검사합니다. 실행 중인 웹 서비스에 맞게 아래의 `ocr-cpu`를 `ocr-cuda`로 바꿀 수 있습니다.

```bash
docker compose exec -T ocr-cpu python -c 'import sys; from dotenv import dotenv_values; from app.config import unknown_dotenv_key_warnings; print("\n".join(unknown_dotenv_key_warnings(dotenv_values(stream=sys.stdin))))' < .env
```

모델 revision은 `c14071b549f4fcab10909f3c4acc6a2edb366947`로 고정합니다.
다른 OCR 모델이나 구형 디코더 설정은 기동 시 거부합니다. PDF 텍스트 레이어는 페이지 정합, 품질 검사, 글꼴 실측과 인식 불가 줄 검증에 사용합니다.
설치·환경변수 이전·VRAM 설정·플랫폼 검증은 [운영 문서](docs/UNLIMITED_OCR_2.md)를 보세요.
과거 릴리스 이미지에는 v1 모델이 들어 있으므로 이번 전환은 소스에서 새로 빌드합니다.
이 버전 이후의 릴리스가 게시하는 CPU 웹 이미지를 쓰려면 `.env`의 `OCR_WEB_IMAGE`에 그 이름을 적고
`docker compose pull ocr-cpu && docker compose up -d --no-build ocr-cpu`로 띄웁니다. 모델 서비스
이미지는 게시하지 않습니다.

PDF → Markdown ZIP 작업도 지원합니다. 업로드에서 해당 워크플로를 선택하면 페이지별
Markdown과 그림을 ZIP으로 내려받습니다. 기존 작업 API와 결과 다운로드 경로는 유지됩니다.

## 0.1.0에서 업그레이드

OCR 모델, CUDA 실행 방식, 서비스 구성이 바뀌었습니다(전체 목록은
[CHANGELOG](CHANGELOG.md#breaking-changes)). 아래는 Compose로 설치한 경우의 순서입니다.

1. **새 코드를 받기 전에 예전 체크아웃에서 모두 멈춥니다.** `-v`는 붙이지 마세요. 작업 볼륨이
   지워집니다.

   ```bash
   docker compose --profile ovis --profile paddle --profile cuda down
   ```

   0.1.0 백엔드는 저장소 잠금을 모르므로, 같은 `ocr-data`를 쓰는 예전 백엔드가 남아 있으면 새
   서버가 그대로 시작해 예전 서버가 처리 중인 작업을 '중단'으로 기록합니다. 이미 새 코드를
   받았다면 `docker compose --profile cuda down --remove-orphans`로 멈춥니다(새 compose에 없는
   `ocr-ovis`·`ocr-paddle` 등의 컨테이너까지 지웁니다).

2. **같은 폴더에 새 코드를 받습니다**(`git switch main && git pull`). 다른 폴더에 받으면
   [작업 목록이 비어 보입니다](#작업이-저장되는-곳).

3. **작업 볼륨을 백업합니다.** `make backup`은 새 코드에 있고, 서버가 멈춘 상태에서 실행합니다.

   ```bash
   mkdir -p "$HOME/ocr-backup"
   make backup BACKUP_DIR="$HOME/ocr-backup"
   ```

4. **`.env`를 확인합니다.** 예전 모델 설정 가운데 Docker에서 시작을 막는 것은 아래 세 키뿐입니다.
   나오는 줄은 지우거나 주석 처리하세요.

   ```bash
   grep -nE '^[[:space:]]*(export[[:space:]]+)?(OCR_ENGINE|MODEL_ID|MODEL_REVISION)[[:space:]]*=' .env
   ```

   0.1.0이 받아 주던 허용 범위 밖 숫자(예: `JOB_TTL_DAYS=-1`, `MAX_PAGES=0`, `RENDER_DPI=600`)도
   이제 시작을 막습니다. 컨테이너가 계속 재시작하면 `docker compose logs ocr-cpu`(CUDA는
   `docker compose --profile cuda logs ocr-cuda`)의 오류에 키 이름과 허용 범위가 나옵니다.

   네이티브 실행은 `OCR_FAST_DECODE`·`OVIS_*`·`PADDLEOCR_*` 같은 다른 은퇴 설정도 기동을
   막습니다(CHANGELOG의 목록). 리버스 프록시를 쓰면 [Host 전달](#리버스-프록시-뒤에-둘-때)도
   확인하세요.

5. **시작합니다.** 새 모델을 `hf-cache-v2` 볼륨에 내려받고 CUDA는 모델 서비스 이미지를 새로
   빌드하므로 첫 기동이 오래 걸립니다. 둘 중 하나만 실행합니다.

   ```bash
   docker compose up -d --build ocr-cpu                    # CPU → :8000
   docker compose --profile cuda up -d --build ocr-cuda    # CUDA → :8001
   ```

6. **브라우저에서 화면을 한 번 새로고침합니다.** 0.1.0을 쓰던 브라우저는 저장해 둔 예전 화면을
   그대로 보여 줄 수 있습니다. 보통 새로고침(F5) 한 번이면 새 화면으로 바뀝니다.

7. **기존 작업과 번역은 그대로 열립니다.** 번역 PDF는 처음 받을 때 한 번 다시 만듭니다. 제목
   표시 같은 변환 개선은 새로 변환한 문서에만 적용되고, 예전에 끝난 작업에는 실패한 쪽 기록이
   없어 그 쪽만 다시 읽을 수 없습니다. 8002·8003 포트의 서비스는 없어졌습니다. 예전 모델 캐시
   `hf-cache`·`ovis-hf-cache`·`paddle-hf-cache`·`paddle-x-cache` 볼륨은 남아 있습니다. 되돌릴 일이
   없으면 `docker volume ls`에서 이름을 확인해 `docker volume rm <프로젝트 이름>_hf-cache`처럼
   지웁니다.

### 0.1.0으로 되돌리기

업그레이드한 뒤에 만든 번역은 0.1.0에서 보이지 않습니다. 그때 처음 번역한 문서는 '완료'로
표시되는데 본문이 없고 화면에서 다시 번역할 수도 없으므로, 백업을 복원하세요. **복원은 새
코드에서, 예전 코드로 옮기기 전에** 실행합니다. 업그레이드 뒤에 만든 작업·번역은 목록에서 빠지고
볼륨 안 `before-restore-<시각>` 폴더에 남습니다. 4번에서 지운 `.env` 줄(예: `OCR_ENGINE`)은
되돌린 뒤 다시 적으세요.

```bash
docker compose --profile cuda down
make restore ARCHIVE="$HOME/ocr-backup/<백업파일>.tar.gz" REPLACE=1
git switch --detach v0.1.0
docker compose up -d --build ocr-cpu    # CUDA였다면 ocr-cuda
```

### 릴리스 이미지나 네이티브로 쓰던 경우

- **`docker run` 릴리스 이미지**: 작업이 compose 볼륨이 아니라 `pdf-ocr-translator-data`에
  있습니다. 새 코드 폴더에서 아카이브로 꺼내 compose 볼륨에 복원합니다. 0.1.0 README의
  `docker run`은 루프백에만 열었지만 compose 기본값은 외부 노출이므로, 로컬에서만 쓰려면 먼저
  `.env`에 [로컬 전용 두 값](#보안)을 적으세요.

  ```bash
  docker stop pdf-ocr-translator
  mkdir -p "$HOME/ocr-backup"
  (umask 077; docker run --rm -v pdf-ocr-translator-data:/data:ro --entrypoint tar \
    ghcr.io/chedrian07/pdf-ocr-translator:0.1.0-cpu -C /data -czf - ./jobs \
    > "$HOME/ocr-backup/v0.1.0-jobs.tar.gz")
  docker compose build ocr-cpu
  make restore ARCHIVE="$HOME/ocr-backup/v0.1.0-jobs.tar.gz"
  docker compose up -d ocr-cpu
  ```

- **네이티브(uv)**: 작업은 `backend/data/`(또는 `DATA_DIR`)에 있습니다. 서버를 끄고 폴더를
  복사해 둔 뒤 `make setup-mlx`(Apple Silicon) 또는 `make setup`을 다시 실행합니다.

## 보안

이 서비스는 **인증이 없습니다** — 접근 가능한 사람은 누구나 문서 열람·삭제·변환·(설정 시)
유료 번역 트리거가 가능합니다. 다른 사이트가 사용자의 브라우저를 시켜 보내는 업로드·번역·삭제
같은 요청은 403으로 거절하지만(`Sec-Fetch-Site`, 없으면 `Origin`과 `Host` 비교), 인증을 대신하지는
않습니다. 아래 신뢰 네트워크·인증 프록시 전제가 그대로 적용됩니다.

compose 기본값은 **외부 노출**입니다: 포트를 `0.0.0.0`에 바인딩하고
`ALLOWED_HOSTS` 기본이 `*`(모든 Host 허용)입니다. 이 기본값은 **신뢰
네트워크**(VPN/Tailscale, 방화벽 뒤 홈랩)를 전제로 합니다 — 공개 인터넷에
노출한다면 **반드시 인증을 제공하는 리버스 프록시**(예: nginx + basic auth)
뒤에 두세요.

로컬 전용으로 되돌리려면 `.env`에:

1. `BIND_HOST=127.0.0.1` — 포트를 루프백에만 바인딩
2. `ALLOWED_HOSTS=localhost,127.0.0.1` — Host 헤더 화이트리스트 복원
   (DNS rebinding 방어 — 도메인/IP로 접속한다면 그 값을 목록에 추가.
   포트는 비교 시 무시됨). compose가 컨테이너로 전달합니다.

⚠ **둘 다** 설정하세요. `BIND_HOST`만 바꾸면 compose 기본 `ALLOWED_HOSTS=*`가 그대로
남아 DNS rebinding 경로가 열려 있습니다.

⚠ **Docker가 게시한 포트는 `ufw`·`firewalld` 같은 호스트 방화벽 규칙을 거치지 않습니다**
(Docker가 자체 포워딩 규칙을 그 앞에 넣는다). "방화벽 뒤"는 네트워크 방화벽, `DOCKER-USER`
체인 규칙, 또는 밖에서 닿지 않는 `BIND_HOST`(루프백·VPN 인터페이스 주소)를 뜻합니다 —
호스트에서 `ufw deny 8000`만 해 두고 공인 IP 서버에서 기본값으로 띄우면 그대로 노출됩니다.

### 리버스 프록시 뒤에 둘 때

`make dev`로 띄운 서버를 같은 호스트의 프록시 뒤에 두면 `TRUSTED_PROXY_HOPS=1`을 넣으세요. 0이면 모든
사용자가 요청 상한 하나를 함께 씁니다.

`TRUSTED_PROXY_HOPS`에 앞단 프록시 수를, `TRUSTED_PROXY_IPS`에 그 프록시의 IP·CIDR을
넣습니다(비우면 루프백만). `X-Forwarded-For`는 직접 연결한 피어가 이 목록에 있을 때만
믿고, 목록 밖 피어(백엔드 포트에 바로 붙은 LAN 클라이언트)의 헤더는 위조로 보고 그 피어
IP로 레이트리밋합니다. 호스트의 프록시가 Docker 게시 포트로 붙으면 피어가 브리지
게이트웨이(예: `172.17.0.1`)로 보이므로 그 주소를 넣고, `BIND_HOST=127.0.0.1`로 백엔드
포트도 닫으세요.

프록시는 브라우저가 보낸 `Host`를 **포트까지** 넘겨야 합니다. 평문 HTTP 프록시가 `Host`를 바꾸거나
포트를 빼면 업로드·번역·삭제가 403이 됩니다(nginx는 `proxy_set_header Host` 줄이 없으면 upstream
주소를 보내고, `$host`는 포트를 뺍니다).

```nginx
proxy_set_header Host $http_host;
```

프록시를 고칠 수 없으면 `.env`의 `TRUSTED_ORIGINS`에 브라우저 주소창의 출처를 적습니다
(콤마로 여러 개, 예: `http://ocr.lan:8080,https://ocr.example.com`). 잘못된 항목은 기동 실패입니다.

### 남용 방어 (레이트리밋) — 인증의 대체가 아님

Q&A·번역 엔드포인트에는 잡·클라이언트 IP 단위 슬라이딩 윈도우(60초) 레이트리밋과
동시 실행 상한이, 새 작업(업로드·다시 시도)에는 접수 상한이 있습니다.

| 환경변수 | 기본 | 적용 대상 | 초과 시 |
|---|---|---|---|
| `QA_RATE_LIMIT_PER_MIN` | 30 | `POST /api/jobs/{id}/qa` 분당 요청 | 429 + `Retry-After`(남은 창 초) |
| `QA_MAX_CONCURRENT` | 4 | 동시에 처리 중인 질문 수 | 429 + `Retry-After: 5` |
| `TRANSLATE_RATE_LIMIT_PER_MIN` | 12 | `POST /api/jobs/{id}/translate` 분당 요청 | 429 + `Retry-After`(남은 창 초) |
| `TRANSLATE_MAX_ACTIVE` | 4 | 동시에 실행 중인 번역 잡 수 | 429 + `Retry-After: 30` |
| `UPLOAD_RATE_LIMIT_PER_MIN` | 60 | 클라이언트 IP마다 접수하는 새 작업/분 | 429 + `Retry-After` |
| `MAX_QUEUED_JOBS` | 100 | 시작을 기다리는 잡 수 | 503 + `Retry-After: 30` |
| `MIN_FREE_DISK_MB` | 1024 | 데이터 디스크에 남겨야 하는 빈 공간 | 507 |

0 이하로 두면 해당 상한이 비활성화되고, 정수가 아닌 값은 경고 로그와 함께 기본값으로
강등됩니다. 기본값은 1인 로컬 사용을 방해하지 않는 수준입니다. 이 밖에 라이브 미리보기
렌더(`POST /render-preview`, 본문 96 KiB 상한·분당 상한·동시 4건)와 SSE 구독(잡당 8개·
전체 64개, 넘으면 503 + `Retry-After: 5`)에도 고정 상한이 있습니다.

이 상한은 **실수와 경미한 남용**(운영자의 유료 LLM 키 소진, 200페이지 번역 반복
트리거)의 비용 상한일 뿐 **인증의 대체가 아닙니다** — 여전히 누구나 문서를 열람·삭제할
수 있습니다. 신뢰 네트워크 밖에 두려면 인증 리버스 프록시가 필요합니다.

표의 변수는 `docker-compose.yml`의 두 웹 서비스에 전달되므로 `.env`에서 조정할 수 있습니다.

### 브라우저·업로드 방어

- **CSP**: 모든 HTML 응답에 CSP 헤더(외부 스크립트·이미지·폰트·연결 차단,
  `frame-ancestors 'none'`으로 다른 사이트의 iframe 삽입 금지)와 `Referrer-Policy: same-origin`이
  붙고, `index.html`의 meta CSP도 같은 정책입니다. 내려받은 `document.html`은 파일 하나로
  열리되 자체 meta CSP(`default-src 'none'`)로 어떤 외부 요청도 내지 않습니다.
- **외부 이미지 차단**: OCR 텍스트 속 `![](https://…)`·LAN 주소 이미지는 자동으로 불러오지
  않고 클릭해야 열리는 링크로 바뀝니다 — 문서를 연 사실·IP가 제3자에게 새지 않습니다.
- **수식**: 로컬 KaTeX 0.18.10(GHSA-238p-pmpm-9mq7 수정판)을 크기·매크로 확장 상한과 함께 씁니다.
- **악성 PDF 격리**: PDF 렌더·분석·번역 PDF 빌드는 서버 밖 워커 프로세스에서 페이지·빌드별
  시간 상한(`PDF_PAGE_TIMEOUT_S` 60초·`PDF_EXPORT_BUILD_TIMEOUT_S` 900초)을 두고 돌며, 넘기거나
  죽은 워커만 정리됩니다 — 페이지 하나가 서버·다른 잡을 멈추지 못합니다. 업로드 때는
  렌더 없이 페이지 작업량을 재서 중첩 XObject 폭탄·압축 폭탄을 400으로 거부합니다
  (`PDF_MAX_PAGE_CONTENT_MB` 64·`PDF_MAX_PAGE_XOBJECT_CALLS` 2,000,000 — 정상 논문 표본은
  페이지당 최대 0.3 MB·129회).
  워커는 API 키·토큰 같은 환경변수를 지우고 시작합니다.

자세한 정책: [SECURITY.md](SECURITY.md) · [docs/ARCHITECTURE.md §14·§18](docs/ARCHITECTURE.md).

### 컨테이너 하드닝

`docker-compose.yml`의 모든 서비스는 비루트(uid 1000)·`no-new-privileges`·`cap_drop: [ALL]`로
돌고, 두 웹 백엔드에는 프로세스 수 상한(1024)이 있습니다. `ocr-cpu`와 `ocr-cuda`는
루트 파일시스템이 읽기 전용이라 쓰기는 `/data` 볼륨과 `/tmp` tmpfs(2 GB — `MAX_UPLOAD_MB`를
크게 올리면 함께 올린다)뿐입니다. 모델 서비스 `unlimited-ocr2`는 아직 읽기 전용이 아닙니다(GPU
호스트 검증 필요). 이미지 안 앱 코드는 root 소유·읽기 전용이고 바이트코드를 미리 컴파일하며,
uvicorn은 종료 시 열린 SSE를 5초 안에 정리합니다(`--timeout-graceful-shutdown 5`). 예외: 선택
overlay `compose.ollama.yaml`의 `ollama`는 `no-new-privileges`만 걸려 있고 공식 이미지 그대로
root·Docker 기본 캡으로 돕니다(포트는 Docker 내부 네트워크에만 열립니다).

### 원격 접속 (Tailscale) — HTTPS 권장

`http://<tailscale IP>:8001` 직접 접속도 동작하지만, 비보안(http) origin에서는
최신 브라우저가 **파일 다운로드를 "안전하지 않음"으로 차단**하고(다운로드
트레이에서 수동 "보관" 필요) 클립보드 복사도 제한됩니다. Tailscale 내장
HTTPS를 쓰면 전부 해결됩니다 (tailnet 전용 — 인터넷에 노출되지 않음):

```bash
# 1회: 관리자 콘솔(https://login.tailscale.com/admin/dns)에서
#      MagicDNS + "HTTPS Certificates" 활성화
sudo tailscale serve --bg --https=443 http://127.0.0.1:8001
# → https://<노드명>.<tailnet>.ts.net 로 접속 (정식 인증서, 재부팅에도 유지)
```

**트러블슈팅 — 작은 응답(health)은 되는데 페이지/다운로드가 멈출 때**: 터널
경로 MTU 블랙홀 가능성이 높습니다. `tailscale ping --size 1250 <peer>` 는
되는데 `--size 1280` 이 실패하면, tailscaled에 `TS_DEBUG_MTU=1200` 환경변수를
주고(systemd drop-in) 재시작 + tailscale0에 TCP MSS 클램핑(iptables mangle
FORWARD, `--clamp-mss-to-pmtu` 양방향)을 적용하세요. `tailscale serve` 경로는
tun이 아닌 tailscaled 내부 netstack을 타므로 **tailscaled 재시작까지 해야**
적용됩니다 (2026-08 WSL2 호스트 실측).

## 한국어 번역

변환이 끝난 문서(`result.md` + 레이아웃)를 OpenAI 호환 API로 한국어 번역해
번역본 미리보기/레이아웃/다운로드를 제공합니다 (수식·이미지·표는 마스킹으로 보존).

```bash
cp -n .env.example .env   # 기존 설정이 있으면 그대로 둡니다
```

로컬(uv — `make dev`·`make dev-metal`)로 띄웠다면 `.env`를 고친 뒤 서버를 Ctrl+C로 끄고 다시
실행하세요 — `.env`는 기동할 때 한 번만 읽고, `--reload`는 `backend/`의 파이썬 파일만 지켜봐
`.env` 변경으로는 재시작하지 않습니다. 예시 블록을 `.env.example`을 복사한 `.env`에 붙여 넣을 때는
같은 키의 빈 줄이 뒤에 남지 않게 하세요(뒤쪽 줄이 이깁니다 — 남아 있으면 화면 업로드
패널의 '서버 안내'와 `/api/health`의 `config_warnings`가 그 키를 알려 줍니다).

`.env`에 아래 값을 설정하면 활성화됩니다:

- `OPENAI_BASE_URL` — OpenAI 호환 base URL. `https://host`처럼 origin만 쓰면
  `/v1`을 자동 보완하며, 명시한 버전/게이트웨이 경로는 그대로 사용합니다.
- `OPENAI_API_KEY` — 로컬 서버는 생략 가능
- `OPENAI_MODEL` — 번역에 쓸 모델 ID (서버 `/v1/models`가 보고하는 id 그대로)

미설정이어도 나머지 기능은 그대로 동작합니다 — 번역 요청 시에만 503과 함께
"번역 프로바이더가 설정되지 않았습니다" 안내가 표시됩니다.
세부 옵션은 [환경변수 예시](.env.example)에서, 실행 상태와 결과물 저장 방식은
[서비스 구조](docs/SERVICE_ARCHITECTURE.md#원문과-번역-성공본)에서 확인할 수 있습니다.
잡 하나의 번역 요청 동시성은 기본 8이며 `TRANSLATE_CONCURRENCY`를 1–8 범위에서
조정할 수 있습니다. 여러 잡을 합친 실제 upstream HTTP 요청 상한은
`TRANSLATE_GLOBAL_CONCURRENCY`이며, 생략하면 잡당 값과 같은 수를 사용합니다.
로컬 vLLM/Ollama 같은 작은 서버는 두 값을 4 이하로 낮추는 편이 안전합니다.

공급자가 요청 한도(429)로 답하면 그 잡의 요청이 함께 멈췄다가 차례로 재개합니다. `Retry-After`를
3분까지 따르고, 성공 없이 약 3분이 지나면 잡을 끝냅니다. 더 긴 대기를 요구하거나 크레딧이 소진된
계정(`insufficient_quota` 등)은 기다리지 않고 바로 알립니다. 이미 번역한 부분은 다시 번역할 때
이어서 씁니다. 동시성을 낮추는 것은 거절되는 요청을 줄일 뿐 분당 한도를 넘기는 해결책은 아닙니다.

- **스트리밍 기본**: chat 모드 요청은 SSE로 스트리밍합니다(`TRANSLATE_STREAM=auto`). 그래서
  `TRANSLATE_TIMEOUT_S`는 '토큰 사이 정지 시간' 상한이 되어 느린 로컬 생성도 끊지 않고, 번역을
  취소하면 수신 중인 연결을 닫습니다. 응답 헤더를 기다리는 연결도 바로 끊고 전역 슬롯을
  반납합니다(아직 연결 중인 요청만 최대 10초). 서버가 스트리밍을 거부하면(400/415/422)
  자동으로 비스트리밍으로 바꾸고, `TRANSLATE_STREAM=0`이면 예전 방식입니다.
  `TRANSLATE_API_MODE=auto`(기본)는 로컬 주소면 chat을 먼저 쓰고, chat이 실패하면 responses를 시도합니다.
  공개 호스트는 responses가 먼저이고, 그 API가 없으면 chat으로 갑니다.
- **reasoning 제어**: `TRANSLATE_REASONING`(`off`|`low`|`medium`|`high`|`xhigh`)을 어떤 필드로
  보낼지는 `TRANSLATE_REASONING_STYLE`(기본 `auto`)이 base URL로 고릅니다 — 루프백·사설 IP·
  단일 라벨·`localhost`·`*.localhost`·`*.local`·`*.lan`·`*.home.arpa`·`*.internal`
  (`host.docker.internal`·Podman `host.containers.internal` 포함) → `chat_template_kwargs`
  (`enable_thinking`), `openrouter.ai` → `reasoning`, `api.openai.com`·`*.api.openai.com`
  (eu./us. 데이터 레지던시) → `reasoning_effort`. 서버 전용 파라미터는
  `TRANSLATE_EXTRA_BODY`(JSON 객체)로 덧붙입니다. `TRANSLATE_REASONING`을 비우면 공개 호스트에는 아무것도 보내지
  않고, 로컬 주소에는 thinking 끄기를 보냅니다(아래 로컬 MLX 서버 절).
- **잘린 출력은 쓰지 않습니다**: 응답이 출력 상한에서 잘리거나 비었거나 시간 초과면 그 문단은
  분할 재시도를 거쳐 끝내 원문으로 남고(캐시하지 않음), 사유가 `report.json`에 남습니다.
  번역 품질 경고는 결과 화면의 흐린 접이식 '번역 참고 사항 N건' 목록에 보입니다.
- **숫자·언어 검사**: 표의 숫자가 원문과 다르면 다시 시도하고 끝내 다르면 원문 표를 둡니다. 본문
  문단은 숫자가 다를 수 있는 쪽을 경고로 알립니다. 모델이 한국어를 쓰지 못하면 초반에 멈추고 모델
  이름을 담은 오류를 보이며, 이전 번역은 그대로 남습니다. 한 자리 정수 변경과 K·M 접미사가 빠진
  것은 잡지 않고, 단위를 환산해 옮긴 표(18 months → 1년 6개월)는 원문으로 남습니다.
- **프록시**: 루프백·사설 IP·단일 라벨·`*.local`·`*.lan`·`*.internal`·`*.home.arpa` 같은 로컬
  서버로 보내는 번역 요청은 `HTTP_PROXY`·`HTTPS_PROXY`·`ALL_PROXY`를 거치지 않습니다
  (`REQUESTS_CA_BUNDLE`은 적용). 원격 서버는 환경의 프록시를 씁니다.

번역 대상은 영어 문장입니다. 대상이 없으면 원문을 유지하고 이유와 대상 수를 표시합니다.
`POST /api/jobs/{id}/translate`의 본문을 생략하거나 `{"lang":"ko","force":false}`로 보내면
사용할 수 있는 성공본을 재사용합니다. `force`는 JSON 불리언만 받습니다. `true`는 전체 재번역을
요청하므로 추가 비용이 들 수 있습니다. 현재 시도는 `run_id`, 마지막으로 공개된 버전은
`last_success.run_id`로 확인합니다. 재번역 실패·취소 후에도 이전 성공본을 다운로드할 수 있습니다.

화면에서는 번역이 끝난 문서에 **'미번역 N곳 다시 번역'**(원문으로 남은 문단만 보냅니다 —
API의 `retry_failed: true`)과 **'전체 다시 번역'**(비용 확인 뒤 전부 다시 — `force: true`)
버튼이 있습니다. 모델·프롬프트·샘플링 설정이 그 번역 때와 다르면 `retry_failed`는 409이고, 그때는
전체를 다시 번역합니다.

### 로컬 MLX 서버로 번역 (oMLX · LM Studio · mlx_lm.server)

Apple Silicon에서는 번역 모델도 로컬로 돌릴 수 있습니다. 세 서버 모두 OpenAI 호환
`/v1/chat/completions`를 냅니다:

| 서버 | base URL (네이티브 실행) | `OPENAI_MODEL` |
|---|---|---|
| oMLX | `http://127.0.0.1:1235/v1` | 서버 `/v1/models`가 보고하는 id |
| LM Studio | `http://127.0.0.1:1234/v1` | 서버 `/v1/models`가 보고하는 id |
| mlx_lm.server | `http://127.0.0.1:8080/v1` | `default_model` (= `--model`로 띄운 모델) |

mlx_lm.server는 이 리포에 들어 있지 않습니다 — 별도 도구 환경에 설치해 띄웁니다:

```bash
uv tool install mlx-lm      # 별도 환경(~/.local/bin/mlx_lm.server). backend/.venv에 넣지 마세요
mlx_lm.server --model mlx-community/Qwen3.5-4B-MLX-8bit --port 8080   # 첫 실행에 약 4.8GB 다운로드
curl http://127.0.0.1:8080/v1/models                                  # 떠 있는지 확인
```

`backend/.venv`에 `uv pip install mlx-lm`을 하면 mlx-lm이 transformers 5.x를 끌어와 고정한
4.57.1을 바꿉니다 — torch MPS 폴백과 `.venv/bin/python`으로 부르는 테스트가 import 단계에서
깨지고, 다음 `make setup-mlx`(uv sync)는 mlx-lm을 다시 지웁니다.

- Docker 컨테이너의 backend에서 호스트 서버로 갈 때는 `127.0.0.1` 대신 `host.docker.internal`.
- 모델 id가 틀리면 서버가 404를 내고, 오류 문구가 모델 id를 확인하라고 알려 줍니다.
- **thinking은 기본으로 꺼집니다**: `TRANSLATE_REASONING`을 비워 두면 루프백·
  사설 IP·단일 라벨·`localhost`·`*.localhost`·`*.local`·`*.lan`·`*.home.arpa`·`*.internal`
  (`host.docker.internal`·Podman `host.containers.internal` 포함) 주소에
  `chat_template_kwargs: {"enable_thinking": false}`를 보냅니다. 서버가 이 인자를 거부하면 빼고 다시
  보내고, `TRANSLATE_EXTRA_BODY`에서 thinking을 직접 정했거나 `TRANSLATE_REASONING_STYLE=none`이면
  보내지 않습니다. 공개 호스트 이름으로 띄웠다면 `TRANSLATE_REASONING=off`와
  `TRANSLATE_REASONING_STYLE=chat_template_kwargs`를 함께 적으세요.
- `TRANSLATE_REASONING=off`를 직접 적었는데 서버가 따르지 않고 계속 생각하면 결과 화면과 `report.json`에
  경고가 남습니다. 번역은 그대로 진행하지만 시간과 토큰이 더 듭니다.
- 실측(mlx_lm.server + Qwen3.5-0.8B): 유닛당 0.18초·reasoning 0자 — 예전 방식은
  5.8초 동안 4,075자를 생각하다 잘렸습니다. 서버가 이 인자를 받고도 무시하면
  서버 쪽에서 끕니다: `mlx_lm.server --chat-template-args '{"enable_thinking":false}'`,
  oMLX·LM Studio는 모델별 thinking 설정 또는 비-thinking(Instruct) 모델.
- `TRANSLATE_API_MODE`는 비워 두면 됩니다 — 로컬 주소에는 스트리밍이 되는 chat을 먼저 씁니다.
  `TRANSLATE_EXTRA_BODY`에 `reasoning` 같은 Responses 전용 필드를 적었다면 `TRANSLATE_API_MODE=responses`로
  고정하거나 chat용 필드(`reasoning_effort`)로 바꾸세요.
- `TRANSLATE_MAX_TOKENS_PARAM=none`은 쓰지 마세요 — mlx_lm은 `max_tokens`가 없으면 512토큰에서
  자릅니다.
- 동시성: 요청을 모아 처리하는(연속 배칭) 서버는 8이 맞습니다(실측 mlx_lm 0.32: 동시 1/4/8/16
  요청에 합계 208/503/808/878 tok/s). 요청을 하나씩 처리하는 서버는
  `TRANSLATE_CONCURRENCY`·`TRANSLATE_GLOBAL_CONCURRENCY`를 1–2로 낮추세요.
- 모델: 0.8B급은 출력 게이트를 자주 통과하지 못해(프롬프트 echo·반복) 원문이 많이 남습니다 —
  4B 이상의 비-thinking Instruct 모델을 권장합니다. 번역이 하나도 통과하지 못하면 모델 이름을
  담은 오류로 끝납니다.
- OCR(MLX)과 로컬 번역 모델은 같은 GPU를 씁니다. 함께 돌리면 OCR이 2배 넘게 느려집니다. 전체는 조금
  일찍 끝나지만(합성 부하 실측 약 18%), OCR 결과를 먼저 보려면 OCR이 끝난 뒤 번역하세요.

`.env` 예시 (mlx_lm.server 기준 — 다른 서버는 base URL과 모델 id만 바꾼다):

```dotenv
# 로컬 mlx_lm.server — 네이티브(uv) 실행 기준.
# Docker 컨테이너의 backend에서는 127.0.0.1 대신 host.docker.internal을 쓴다.
OPENAI_BASE_URL=http://127.0.0.1:8080/v1
# 서버에 키를 걸지 않았으면 비워 둔다
OPENAI_API_KEY=
# mlx_lm.server는 default_model(= --model로 띄운 모델).
# oMLX·LM Studio는 서버 /v1/models가 보고하는 id를 그대로 쓴다.
OPENAI_MODEL=default_model
# auto는 로컬 주소에 chat부터 시도한다
TRANSLATE_API_MODE=auto
# 비워 두면 로컬 주소에는 thinking 끄기(chat_template_kwargs enable_thinking=false)를 보내고,
# 서버가 거부하면 뺀다. off로 적으면 서버가 따르지 않을 때 경고가 남는다
TRANSLATE_REASONING=
# reasoning 전달 방식 — auto는 루프백·사설 IP·단일 라벨·localhost·*.localhost·*.local·*.lan·
# *.home.arpa·*.internal(host.docker.internal·host.containers.internal 포함)이면 chat_template_kwargs
TRANSLATE_REASONING_STYLE=auto
# max_tokens를 꼭 보낸다 (none이면 mlx_lm이 512토큰에서 자른다)
TRANSLATE_MAX_TOKENS_PARAM=max_tokens
# 요청을 모아 처리하는(연속 배칭) 서버는 8, 하나씩 처리하는 서버는 1–2
TRANSLATE_CONCURRENCY=8
TRANSLATE_GLOBAL_CONCURRENCY=8
# chat은 기본 스트리밍이라 이 값은 '토큰 사이 정지 시간' 상한(초)이다
TRANSLATE_TIMEOUT_S=180
# 페이지 Q&A도 같은 서버로 (루프백·host.docker.internal 주소만 허용)
LLM_LOCAL_OPENAI_BASE_URL=http://127.0.0.1:8080/v1
LLM_LOCAL_OPENAI_MODEL=default_model
# '질문' 탭의 기본 공급자로 쓰려면
LLM_PROVIDER=local-openai
```

## 읽기 뷰 (기본 화면)

변환이 완료된 논문은 **'읽기' 탭**이 기본으로 열립니다. 왼쪽은 언어 전환과
무관하게 원본 PDF 전 페이지를 하나의 연속 스크롤 면으로 유지하고, 오른쪽도 같은
페이지 순서의 원문 또는 한국어 번역 블록을 연속 읽기 레일로 보여 줍니다.

- 마우스/트랙패드 스크롤만으로 다음 페이지를 계속 읽을 수 있습니다. ◀/▶, 페이지
  번호, 썸네일, 문서 개요, 키보드 ←/→는 해당 페이지로 즉시 이동하는 보조 탐색입니다.
- **연동/개별** 토글로 원문과 번역문을 같은 OCR 문단에 맞춰 양방향 스크롤하거나
  서로 따로 볼 수 있습니다. 마지막 읽던 페이지는 잡별로 저장되어 다음 열기에 복원됩니다.
- 긴 논문은 전체 페이지 자리를 먼저 잡되 현재 주변 이미지만 지연 로드해 메모리와
  네트워크 사용량을 제한합니다. 완료 잡 목록의 책 아이콘으로 뷰어를 바로 열 수 있습니다.
- 확대/축소와 너비 맞춤: 60–220%, 브라우저에 저장
- 번역 전이면 **'한국어로 읽기'** 버튼으로 곧바로 전체 번역을 시작할 수 있고,
  완료되면 자동으로 한국어 레일로 전환됩니다 ([원문|한국어] 토글로 언제든 대조)
- 한국어 보기는 번역본이 정말 없을 때(404/409)만 원문으로 돌아갑니다. 서버가 번역 PDF를
  만드는 중이면(503 + `Retry-After`) '… 준비 중… N초 뒤 다시 시도합니다 (k/4)'를 보이며 최대
  4번 기다리고, 네트워크 오류·그 밖의 5xx는 한국어 보기를 유지한 채 [다시 시도]·[원문 보기]를
  띄웁니다.
- 오른쪽 문단을 가리키거나 누르면 같은 OCR 블록의 원문 bbox가 왼쪽에서 강조되고,
  왼쪽 bbox를 누르면 대응 번역문으로 자동 이동합니다
- OCR `title` 블록으로 만든 문서 개요에서 섹션을 눌러 페이지로 이동
- 페이지 요약, 선택 문장 설명, 하이라이트, 인용 저장을 연구 레일에서 실행
- **하이라이트·인용 저장**: 이 브라우저(localStorage)에 잡별로 남고, [선택 문장 도구] 아래
  목록에서 페이지로 이동·삭제·Markdown 복사/내보내기(`<파일명>.notes.md`)를 할 수 있습니다.
  휴지통으로 이동해도 이 브라우저의 기록은 유지됩니다. 잡마다 200개까지 보관하며(넘으면 그
  잡의 가장 오래된 메모부터 지우고 알립니다) 메모를 두는 문서 수에는 제한이 없습니다. 수식을
  가로지른 하이라이트는 새로고침 뒤 목록에만 남을 수 있습니다.
  같은 논문을 여러 탭에서 열어도 서로의 메모를 덮어쓰지 않고 다른 탭의 변경이 바로 목록에
  반영됩니다. 저장 공간이 차면 가장 오래 손대지 않은 다른 문서의 메모부터 지우고 저장 안내에
  알립니다.
- **지원 브라우저**: 최신 Chrome·Edge·Firefox, Safari 16 이상.
- **본문에서 찾기**: 리더 도구 막대에서 현재 언어의 본문 전체를 찾습니다(수식 제외).
  대소문자와 자모가 풀린 한글은 구별하지 않습니다. Enter·Shift+Enter로 다음·이전 결과로 이동합니다. 좌표 카드에 실리지 않은 글자는 결과 수에는
  들지만 '카드에 없음'으로 표시되며 미리보기 탭에서 읽을 수 있습니다.
- **좁은 화면(900px 이하)**: 목록에서 열었거나 업로드를 마친 작업으로 화면이 이동하고, [목록으로]를 누르면 연 줄로 돌아갑니다.
- 전체 화면에서는 질문 폼이 AI 패널 안에 열립니다. 기본 결과 화면에서는 같은 폼을 질문 탭에서 사용합니다. 질문 초안이 있으면 선택한 구절을 따로 첨부합니다.

## 결과 화면 — 품질 경고와 참고

- **주의/참고**: 변환 결과 헤더의 '주의 N건' 칩을 누르면 실제 품질 저하(내용이 있는데 비어 있는 페이지, 잘못된 그림 좌표, 렌더 실패 등) 목록이
  펼쳐집니다. 내용에 문제가 없는 처리 경위(페이지별 재처리로 복구됨, 충실도 재처리 채택,
  페이지 단위 엔진 안내 등)는 흐린 '참고 N건'으로 따로 보입니다 — 경고 없이 참고만 있으면 칩도
  '참고 N건'입니다. 'N페이지' 언급은 읽기 뷰의 그 페이지로 가는 링크이고, 잡 목록에는
  '주의 N' 배지가 붙습니다. API: 잡의 `warnings`(품질 저하)와 `notices`(정보성)·
  `started_at`·`finished_at`.
- **번역 참고 사항 N건**: 마지막 번역의 경고(캐시 전량 무효화·용어집 판정 실패 등)를 결과
  툴바 아래 흐린 접이식 목록으로 보여 줍니다.
- **다시 시도**: 실패하거나 취소한 변환은 **'이어서 다시 시도'**로 끝낸 앞부분 다음부터 이어서
  변환합니다. 모델이나 저장된 결과가 바뀌었거나 0.1.0에서 멈춘 작업은 1쪽부터 다시 합니다. 완료된
  변환에 읽지 못한 쪽이 있으면 **'실패한 N쪽 다시 읽기'**가 그 쪽만 다시 읽으며, 끝날 때까지 기존
  결과를 읽을 수 있습니다. 원문이 바뀌면 기존 번역은 내려가므로 다시 번역합니다(바뀌지 않은 문단은
  캐시에서 가져옵니다). 번역 중인 잡은 번역이 끝난 뒤 다시 시도할 수 있습니다.
- **부분 결과와 원본 이미지**: 실패·취소한 작업도 변환을 마친 쪽은 Markdown 탭에서 보고
  `.partial.md`·`.partial.html`로 받을 수 있습니다. 반복 생성 페이지를 영역으로 나눠 읽고도
  끝내 읽지 못한 줄이나 영역은 원본 이미지와 안내로 결과에 들어갑니다(MLX는 아직 영역 읽기가
  없어 그 쪽이 실패로 남습니다).
- **업로드 제한**: 여러 파일을 올릴 때 서버가 잠시 받지 못하면(429·503) 기다렸다 이어서 보내고,
  저장 공간이 부족하면(507) 멈추고 이유를 알립니다.
- **잡 목록**: 파일 이름으로 검색할 수 있고, 오늘이 아닌 작업에는 날짜가 표시됩니다. 탭이 보일
  때 최신 50건을 5초마다 갱신하고, 더 오래된 잡은 사이드바 아래 '더 보기 (50/132)'로
  50건씩 이어 받습니다. 다른 탭에서 지운 잡은 다음 갱신 때 닫히며 '열려 있던 작업이
  휴지통으로 이동했습니다.'를 알립니다. 대기 중인 잡을 취소하면 즉시 '취소됨'으로 마감됩니다.
- **상태 배지**: health를 30초마다(로딩·실패 중에는 10초, 숨긴 탭에서는 멈춤) 확인해 디바이스
  (`MLX · M4 Max`처럼 칩 이름 포함)·'모델 로드 실패'(사유는 툴팁)·'작업 처리기 중지됨'을
  표시합니다. 저장 공간이 부족하거나 읽지 못한 작업이 있으면 배지로 알립니다. 바뀐 배지만
  갱신하므로 스크린리더가 같은 배지를 폴링마다 다시 읽지 않습니다.

## 내보내기

완역본을 두 형식으로 내려받을 수 있습니다 (결과 화면의 다운로드 줄):

| 형식 | 버튼 | 내용 |
| --- | --- | --- |
| HTML | `원본 HTML` / `한국어 HTML` | **PDF facsimile 단일 파일** — 완성 페이지 PNG를 인라인하고 OCR 블록을 검색·복사용 투명 텍스트 레이어로 보존 |
| PDF | `원문·한국어 PDF` | **원문·번역 대조 PDF** — 한 장의 가로 스프레드에 원본 페이지(왼쪽)와 레이아웃 보존 한국어판(오른쪽)을 나란히 배치. 일반 텍스트와 구조가 안정적인 표 셀을 교체하며, 독립 수식·그림·참고문헌·세로쓰기는 원본 유지 |

기존 `/layout.html` 주소는 같은 파일을 중복 생성하지 않고 정식
`/document.html` 내보내기로 리다이렉트합니다. 내려받은 HTML은 모든 자원(KaTeX·폰트·페이지
이미지)을 품은 파일 하나라 디스크에서 그대로 열리고, 자체 CSP로 외부 요청을 하나도 내지
않습니다. 쪽 이미지 합계가 64 MB를 넘는 긴 문서는 큰 쪽을 JPEG로 줄여 넣고, 그래도 빠지는 것이
있으면 파일 첫머리에 알립니다(`X-Html-Fallback: 1`).

PDF 내보내기 UI는 `GET /api/jobs/{id}/pdf?lang=ko&view=dual`로 원문·한국어
대조본을 만듭니다. 대조본의 양쪽 면에는 원본의 주석·양식 값·웹 링크·문서 안 링크가 나오고 책갈피도
옮깁니다(양식은 값만 보이고 입력할 수는 없습니다). 기존 단일 한국어판 API(`view=single`, 기본값)도 호환성을 위해
유지합니다. 한국어 번역이 완료된 잡에서 활성화되며, 좌표 텍스트 레이아웃이 없는 잡
(그림 전용으로 저장한 이전 문서 등)은 PDF 대신 HTML
내보내기(의미 기반 문서)를 안내합니다. 원본 PDF span의 serif/sans 계열과 실측 글자 크기를 블록마다
추출해 대응시킵니다. 배포 기준인 Docker 이미지는 `fonts-noto-cjk`와 `fontconfig`를
기본 설치하므로 별도 설정 없이 본문·절 제목에는 Noto Serif CJK, sans 대표 제목에는
Noto Sans CJK를 임베드합니다. macOS의 Apple 계열 폰트는 네이티브 로컬 실행에서만
쓰는 조건부 후보이며 컨테이너 런타임 의존성이 아닙니다. 한 줄 제목·목록은 원본 baseline과
크기를 직접 보존하고, 여러 줄 본문만 충돌 없는 범위에서 행간·줄바꿈을 맞춥니다.
글꼴이 없으면 PyMuPDF 내장 CJK로 폴백하며 `PDF_EXPORT_FONT`로
원하는 폰트 파일을 지정할 수 있습니다. 원문과 번역 레이아웃의 블록 대응을 먼저
검증하고, 번역문이 최소 크기에도 들어가지 않는 블록은 원문을 지우지 않고 보존합니다.
텍스트 리댁션은 이미지·벡터 그래픽을 건드리지 않고 글자 줄마다 기준선 띠만 지워 이웃 줄을
보존하며, 원본 PDF 텍스트 레이어의 실측 폰트 크기를 자동으로 사용합니다. 스캔·이미지
페이지는 원문 픽셀 위에 한국어를 겹쳐 찍지 않고, 블록 영역을 그 페이지의 바탕색으로 덮은 뒤
번역을 넣습니다(이미지 자체는 다시 인코딩하지 않는다). 스캔 표는 픽셀에서 열·행 경계를 찾아
바뀐 셀의 글자만 덮고, 경계를 확정하지 못하거나 글자가 옆 그림·괘선과 겹쳐 지울 수 없으면 원문 표를 보존합니다. 회전된 페이지도 화면
방향 그대로 조판합니다. 공간이 부족하면 이웃 블록 전의 빈 영역까지만 확장하고, 다운로드 뒤
번역·표 셀·재배치·원문 보존·스캔 원문 지움 개수를 토스트로 알려주며, 결과 화면 아래 흐린 접이식
'PDF 생성 리포트 · 주의 N건' 목록에 원문 보존 사유(예: '원문 줄 위치 정렬 실패(그 줄만
원문)')와 'N페이지: …' 주의 문장을 보여 줍니다(`GET /api/jobs/{id}/pdf/report`).
참고문헌은 저자·학술지·URL의 서지 형식과 원문 조판을 그대로 보존합니다. 참고문헌·감사의 글 제목 아래라도
서지 목록이 아닌 본문은 번역합니다.

번역문은 색 배경·테두리 상자·진한 표 머리 안의 제자리에 원문 글자색으로 놓입니다(그 색으로
읽을 수 없으면 검정·흰색). 스캔한 괘선 표(약 ±3도까지 기운 것 포함)도 셀 단위로 번역하며, 괘선을 판정할
수 없으면 원문을 둡니다.

- **입력 양식**: 필드에 채운 값은 번역하지 않고 옆의 라벨만 번역하며, 내보낸 파일에서도 필드에
  입력할 수 있습니다. 한 줄의 필드·체크 상자 사이를 나눌 수 없으면 원문을 둡니다.
- **원문으로 남는 것**: 윤곽선·그림으로 된 글자와 `UserUnit` 배율 쪽은 원문 그대로 두고 리포트에
  알립니다. 번역 글꼴에 없는 글자도 리포트가 알려 줍니다(`PDF_EXPORT_FONT`로 글꼴 지정).
- **첨부와 실행 내용**: 번역 PDF에서는 첨부 파일, 문서 JavaScript, 자동 실행 동작, XFA 양식,
  스크립트·외부 파일·프로그램을 여는 링크를 지웁니다(원본 PDF에는 남습니다). 내부 링크·URL 링크·
  개요는 유지합니다. 대조본은 웹(`http`·`https`)·메일·전화 링크와 문서 안 링크만 옮깁니다.
- **메모리 부족**: 큰 PDF를 만들다 메모리가 모자라면 그 사실과 확인할 설정
  (`PDF_WORKER_MEM_LIMIT_MB`)을 알려 줍니다.

한국어 HTML은 이 번역 PDF를 같은 DPI로 렌더한 페이지를 기준면으로 사용하므로
HTML과 PDF의 제목·단·그림·수식 위치가 서로 달라지지 않습니다.
읽기 패널의 흐름형 Markdown도 원문 줄과 레이아웃 블록이 대응하면 같은 블록
번역을 재사용하므로, PDF·문서 개요·오른쪽 텍스트의 제목과 용어가 서로 달라지지
않습니다.

번역 PDF 빌드는 서버 밖 워커 프로세스에서 돌아(`PDF_EXPORT_MAX_CONCURRENT`개가 실제로
병렬) OCR을 느리게 하지 않습니다. 빌드가 몰리면 다운로드가 503 + `Retry-After`를 받는데,
UI는 최대 4번까지 기다렸다가 다시 받고, 처음 만드는 데
오래 걸리는 PDF는 15분까지 다시 확인합니다. 빌드가 `PDF_EXPORT_BUILD_TIMEOUT_S`(900초)를
넘거나 입력이 손상되면 409와 사유가 돌아옵니다.

Compose에서 사용자 폰트를 쓸 때 `PDF_EXPORT_FONT`는 호스트 경로가 아니라
**컨테이너 내부 절대경로**여야 합니다. 사용하는 backend 서비스에 읽기 전용으로
마운트한 뒤 같은 경로를 `.env`에 지정합니다(기본 Noto를 쓸 때는 모두 생략).

```yaml
# compose.font.yaml — 실제로 기동할 backend 서비스에 동일하게 적용
services:
  ocr-cpu:
    volumes:
      - /absolute/host/path/custom.otf:/fonts/custom.otf:ro
```

```dotenv
PDF_EXPORT_FONT=/fonts/custom.otf
```

```bash
docker compose -f docker-compose.yml -f compose.font.yaml up -d --build ocr-cpu
```

## 페이지 Q&A (AI에게 묻기)

변환된 문서를 보면서 결과 화면의 **'질문' 탭**으로 현재 페이지 내용에 대해
AI에게 물을 수 있습니다. `LLM_PROVIDER`로 기본 공급자를 선택합니다. 초기값은 `openai-responses`입니다.

| 공급자 | 엔드포인트 | Reasoning/Thinking |
| --- | --- | --- |
| `openai-responses` | `/v1/responses` | `reasoning.effort`, 선택적 `reasoning.summary` |
| `openai-chat` | `/v1/chat/completions` | `reasoning_effort` |
| `openrouter` | [OpenRouter Chat Completions](https://openrouter.ai/docs/api/api-reference/chat/create-a-chat-completion) | 모델이 지원하는 `reasoning_effort` |
| `ollama` | `/api/chat` | `think: false/true/low/medium/high` |
| `local-openai` | 로컬 OpenAI 호환 서버의 `/v1/chat/completions` | `chat_template_kwargs.enable_thinking` |

- API: `GET /api/providers`(공급자·모델 목록) · `POST /api/jobs/{id}/qa`(페이지 질의).
  활성 여부는 `GET /api/health`의 `qa_available`·`llm_default_provider`로 확인합니다.
- **OpenRouter**를 사용하려면 `.env`에 `LLM_OPENROUTER_API_KEY`와 `LLM_OPENROUTER_MODEL`을 함께 지정합니다. 모델 ID는 한 개만 허용합니다. 기본 공급자로 선택하려면 `LLM_PROVIDER=openrouter`를 지정합니다. [전용 인증 키](https://openrouter.ai/docs/api_reference/authentication)는 `https://openrouter.ai/api/v1/chat/completions`로만 전달합니다. 번역용 `OPENAI_*`나 공식 OpenAI의 `LLM_OPENAI_*` 설정이 이 주소와 키를 바꾸지 않습니다.
- OpenAI 인증은 **Q&A 전용 `LLM_OPENAI_API_KEY`**를 씁니다 — 번역용 `OPENAI_API_KEY`는
  폴백으로도 재사용하지 않습니다. `LLM_OPENAI_BASE_URL`이 공식 `https://api.openai.com`
  호스트로 고정돼 있어, OpenRouter·로컬 게이트웨이용 번역 키를 공유하면 그 키가 무관한
  제3자(OpenAI)로 전송되기 때문입니다. `.env`에 `LLM_OPENAI_API_KEY=`를 채우고
  `docker compose up -d`로 재기동하면 됩니다(compose가 두 웹 서비스에 전달 — 로컬
  `make dev`는 Ctrl+C 뒤 다시 실행).
  미설정이면 `openai-*` 공급자는 `/api/providers`에서 `available:false`,
  기본 공급자가 공식 OpenAI일 때 `/api/health`의 `qa_available`도 false가 됩니다. Ollama는 이 키 없이 동작합니다.
- **`local-openai`**: oMLX·LM Studio·mlx_lm.server 같은 로컬 OpenAI 호환 서버로 묻습니다.
  `LLM_LOCAL_OPENAI_BASE_URL`(루프백 `127.0.0.1`·`localhost`·`::1` 또는
  `host.docker.internal`만 허용 — 그 밖은 기동 실패)과 `LLM_LOCAL_OPENAI_MODEL`(서버
  `/v1/models`의 id, 주소를 두면 필수 — mlx_lm.server는 `default_model`. 그 서버의 `/v1/models`는
  `--model`로 띄운 모델 대신 HF 캐시의 모델 전부를 보이는데, 그중 다른 id를 고르면 서버가 지금
  모델을 내리고 그 모델로 갈아 끼워 번역과 번갈아 쓰일 때마다 다시 올린다)을 설정하면 목록에
  나타나고, 서버가 떠 있는지는 `/models`로 확인합니다. `LLM_LOCAL_OPENAI_MODELS`는 추가 선택지, 키는 전용
  `LLM_LOCAL_OPENAI_API_KEY`만 씁니다(다른 키로 폴백하지 않음). 서버가 꺼져 있으면 UI가
  서버를 켜고 두 설정을 확인하라고 안내합니다. 위 §로컬 MLX 서버의 `.env` 예시 참조.
- 지원 effort는 모델마다 다르므로 API가 거부하는 조합은 UI 오류로 그대로 안내합니다.
- 결과 화면의 단일 쪽 문답은 서버에 저장하지 않습니다. 전체 화면 AI 패널에서 보낸 질문과 답변은 공용 연구 기록에 저장됩니다. 이 브라우저 탭을 닫을 때까지 작업별로 최근 30개(최근 20개
  작업)를 기억하며(새로고침 뒤에는 답변이 Markdown 원문으로 보입니다), 답변마다 [복사]·[메모에 저장]을
  할 수 있습니다. 메모는 2,000자까지 담아 리더 메모처럼 이 브라우저에 남습니다.

**프라이버시 약속** (Localight에서 승계):

- 단일 쪽 질문 탭은 질문과 해당 쪽 텍스트를 사용합니다. 전체 화면 연구 요청은 선택한 범위의 본문·문답과 첨부한 이미지 영역을 사용합니다.
- OpenAI 요청은 `store: false`로 생성합니다(번역의 Responses 요청도 같다).
- Ollama의 `:cloud`/`remote_host` 모델은 목록에서 제외하고 호출도 차단합니다.
  Ollama 주소는 루프백·`host.docker.internal`·`ollama`(overlay 컨테이너)만 허용됩니다.
- 원시 chain-of-thought는 표시하거나 저장하지 않습니다 — Responses의 reasoning
  summary만 선택적으로 표시합니다.

### Ollama로 완전 로컬 Q&A (Docker)

```bash
make docker-up-ollama    # ocr-cpu + ollama 컨테이너 (overlay: compose.ollama.yaml)
make docker-pull-model   # 기본 qwen3:8b — `MODEL=… make docker-pull-model`로 변경
make docker-down-ollama  # overlay 스택 정리
```

호스트에서 직접 Ollama를 돌리는 경우(macOS는 Metal 가속 때문에 보통 더 빠름)
overlay 없이 기본 compose로 충분합니다 — 컨테이너는 `OLLAMA_BASE_URL` 기본값
`http://host.docker.internal:11434`로 호스트 Ollama에 접근합니다.
컨테이너 Ollama의 포트(11434)는 호스트에 공개되지 않습니다.
Ollama 0.40부터는 예전 버전으로 받은 모델을 처음 쓸 때 새 형식으로 바꾸고 원본을 백업으로 남기므로,
이전 overlay를 쓰던 볼륨(`ollama_models`)에는 모델 크기만큼 디스크 여유가 더 필요합니다.

## 개발 및 검증

```bash
make setup      # Apple Silicon에서 C++ 모듈까지 쓰려면 make setup-mlx
make dev
make test
npm --prefix frontend run test:e2e-mock
npm --prefix frontend run test:e2e-resilience
npm --prefix frontend run test:e2e-markdown
npm --prefix frontend run test:e2e-research
E2E_BASE_URL=http://127.0.0.1:8001 npm --prefix frontend run test:e2e
```

연구 E2E의 기본 브라우저는 Chromium입니다. Playwright에서 Firefox와 WebKit을 사용할 수 있는 환경이라면 같은 시나리오를 아래 명령으로 검사할 수 있습니다.

```bash
npm --prefix frontend run test:e2e-research -- --browser=firefox
npm --prefix frontend run test:e2e-research -- --browser=webkit
```

실제 Unlimited-OCR-2와 모의 번역을 연결하려면 `E2E_OCR_ENGINE=unlimited2 E2E_OCR_DEVICE=cpu npm --prefix frontend run test:e2e-mock`을 사용합니다. 기본 합성 PDF 두 쪽을 처리합니다. 모델을 처음 불러올 때의 대기 한도는 900초이며 `E2E_TIMEOUT_S`로 조정할 수 있습니다.
실제 설정된 번역 공급자까지 검증하려면 `E2E_OCR_DEVICE=cpu npm --prefix frontend run test:e2e-live`를 사용합니다. 인증 오류는 별도 실패로 기록합니다.

연구 리더의 두 브라우저 시험은 임시 저장소와 합성 PDF를 사용합니다. 기본 연구 시험은 모의 모델을 사용합니다.
실제 모델 시험은 명시적으로 실행할 때만 요청이 발생하며 외부 공급자 요금이 부과될 수 있습니다.
운영 서버에서 번역용 자격증명을 질문용으로 자동 전환하는 기능은 없습니다. `--configured-provider`를 지정한 격리 시험만 `.env`의 `OPENAI_BASE_URL`·`OPENAI_MODEL`·`OPENAI_API_KEY`로 공개 자료를 전송합니다. 목적지는 공식 OpenAI 또는 OpenRouter의 지정된 주소로 제한합니다. 다른 모델을 쓰는 심층 검증은 모의 공급자 시험에 포함됩니다.

```bash
# Local inference requires an already running server and an explicitly selected model.
LLM_LOCAL_OPENAI_BASE_URL=http://127.0.0.1:8001/v1 LLM_LOCAL_OPENAI_MODEL=example npm --prefix frontend run test:e2e-research-live

# Opt in to one remote request using the configured .env endpoint and a fixed synthetic PDF.
npm --prefix frontend run test:e2e-research-live -- --configured-provider

# The public paper must be at tmp/reader-rollout/evidence/P0-work/2604.02230v1.pdf.
# The harness verifies its digest before sending any data to the configured provider.
(cd backend && DISABLE_DOTENV=1 .venv/bin/python -m tools.verify_research --configured-provider --case compare --case matrix --case graph)
```

실모델 측정은 `scripts/benchmark_unlimited2.py`를 사용합니다. 모델 없는 테스트는
실모델 품질·성능 검증을 대신하지 않습니다. Apple Silicon에서는 `make test-mlx`와 `make test-mlx-real`로
확인하고 `scripts/benchmark_mlx.py`로 속도와 메모리를 잽니다. 측정값은
[운영 문서](docs/UNLIMITED_OCR_2.md#mlx-설정과-측정)에 있습니다.

기본 Docker 이미지에는 C++ 확장이 들어가지 않습니다. 선택 설치는 `make setup-native`입니다.
기록된 37쪽을 외부 요청 없이 재생하려면 저장소 루트에서 아래 명령을 사용하세요.

```bash
make replay   # 결과를 커밋한 기준과 비교한다(CI도 실행, 한글 글꼴 필요)
backend/.venv/bin/python scripts/replay_unlimited2.py --out /tmp/ocr-replay.json
REF_TYPE=tag RELEASE_TAG=v0.1.0 python3 scripts/verify_release.py
```

## 문서

- [아키텍처·API·환경 변수 기준 문서](docs/ARCHITECTURE.md)
- [서비스 구조와 데이터 복구](docs/SERVICE_ARCHITECTURE.md)
- [Unlimited-OCR-2 설치·운영·검증](docs/UNLIMITED_OCR_2.md)
- [개발 보고서와 실측 결과](docs/DEVELOPMENT_REPORT.md)
- [전환 검증 기록](docs/UNLIMITED_OCR_2_VALIDATION.md)
- [네이티브 모듈](native/README.md)

## 라이선스

MIT. 벤더 코드의 라이선스와 출처는 각 `backend/app/vendor` 디렉터리를 확인하세요.
