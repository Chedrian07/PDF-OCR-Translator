# 연구 리더 구현 및 검증 기록

기준은 main 4b414f0이다. 승인 문서 PLAN.md와 docs/READER_DESIGN.md는 사용자 원본을 유지한다.
실행 증거는 `tmp/reader-rollout/evidence/implementation/`에서 단계별로 분리한다.
실제 서비스 데이터와 운영 볼륨은 시험에 쓰지 않는다.

## P0 공통 계약과 기준선

- `/api/jobs`의 job_id는 작업 폴더 이름이다. document_id는 독립된 공용 기록의 키다. 중복 업로드는 합치지 않는다.
- revision_id는 게시 원문에 대응한다. translation_run_id는 해당 번역 성공본에만 대응한다. 재시도 중에는 이전 성공본을 읽는다.
- page는 1부터 시작한다. 6쪽의 첫 레이아웃 블록은 p6-b0이고 Markdown 단위는 md:5:0이다. 두 번호만으로 같은 발췌라고 판단하지 않는다.
- evidence_id는 버전과 발췌 또는 영역을 묶는다. run_id는 요청별 실행 번호다. 요청 중복 방지 키와 계산 캐시는 구별한다.
- jobs.js의 목록·삭제·404 처리, sse.js의 재구독, viewer.js의 전체 화면, reader-notes.js의 선택, qa.js의 단일 쪽 요청을 유지하며 연결한다.
- api.py의 job_qa와 _start_translation, translate/client.py의 재시도 및 용어집, llm/providers.py의 실제 전송 직전에 정책을 대조한다.
- 기존 승인 기록상 백엔드 4,880 통과, 53 건너뜀. 이 세션의 `npm test --prefix frontend`는 615개 통과. 통합 검증과 구별한다.
- 표본은 sample/sample.pdf, P0-work/2604.02230v1.pdf, 누락·반복·수식 오류를 포함한 합성 자료다.

## 구현과 확인 범위

| 단계 | 적용 내용 | 주요 커밋 |
|---|---|---|
| P0 | 작업·문서·버전 계약, 4b414f0의 독립 복사본에서 검증 | 2987cb9 |
| P1 | 업로드, 최근 자료, 목차 서랍, 원문·본문·AI 재배치, 하나의 질문 폼 | ffd38fd, c8b8beb, 2ba9dde, ccbeff3 |
| P2 | 공용 SQLite 스키마 3, 정책, 휴지통, 30일 만료 저널, 기존 API 호환 | 75bcf0b, a314823, be1a866, adbf595, e50a0c0 |
| P3 | 여러 쪽의 문장 선택, 답변별 출처, 발췌·이미지 노트, 공용 대화 및 재접속 | 55124fa, c887cef, c833579 |
| P4 | 요약, 용어, 모델별 입력 예산, 범위 제한, 공유 호출과 체크포인트 | 3713dce, 1f4f942, 5a0a351 |
| P5 | 실제 PNG 크롭, 선택 검증, 수치·단위·기호 대조 및 다른 모델 검증 경로 | 7be5d98, 0542847, 81783e5 |
| P6 | 강조 필터, 퀴즈 회차·정답 잠금, Markdown 편집·미리보기·내보내기 | a1d1d67, 9ce7685, 97af4d2 |
| P7 | 인용 형식, 논문과 참고문헌 분리, 서지 후보 조회, 폴더·태그·검색 | 4034bc3, 7be8588, f2b9697 |
| P8 | CI, 브라우저·실모델, 백업·복구 리허설 실행, 최신 판정은 아래 후보 검증 참조 | 4dc91ba, 32104f6, efb6969 |

## 검증 기록

증거 디렉터리는 위 경로 기준이다. 모델 정보와 쪽 번호 등 검증에 필요한 수치만 기록한다.

- G0은 `E2E_OCR_DEVICE=cpu npm run test:e2e-live --prefix frontend`로 검증했다. 기존 설정의 401은 사용자가 설정을 교체한 뒤 해소됐다. 실제 Unlimited-OCR-2와 설정한 번역 공급자가 10구간을 처리했고 브라우저와 다운로드 9개 검사를 통과했다. `live/updated-translation-report.json`에 기록했다.
- G1·G2는 `ui/audit/`에서 Chromium·Firefox·WebKit의 13개 폭과 두 테마를 측정했다. 원문 3쪽, 번역 7쪽에서 높이가 달라지면 번역 위치가 밀렸다. 페이지별 상대 위치를 복원하고 직접 이동 시 예전 예약을 해제했다. 수정 뒤 3개 엔진의 위치 오차가 0.005 미만이었다. 키보드 높이는 축소한 뷰포트로 시험했다.
- G3·G4·G5는 공용 기록과 독립 화면 설정, 이전 버전 편집 409, 동시 취소, 로컬 사전 분석의 원격 차단, 삭제 후 HEAD·Range·SSE·검색, 서버 재시작과 기한을 검사했다. 실서비스 공급자에 차단 문서를 보내는 시험은 하지 않는다. 모의 전송 횟수로 판정한다.
- G6·G7은 공개 논문 2604.02230v1의 텍스트 층과 원본 이미지로 검증했다. `cd backend` 후 `.venv/bin/python -m tools.verify_research --configured-provider`를 실행한다. `--case auto`, `--case full`, `--case split`으로 범위를 선택할 수 있다. 18쪽을 한 번에 처리한 경우와 4구간 통합이 모두 성공했다. 100쪽 중 2쪽 누락, 취소·재개는 모의 모델에서 확인했다.
- G8은 6쪽 혼동행렬, TN / (TN + FN), 그래프 축과 범례, 0.807·0.708·0.687을 실제 이미지와 대조했다. 단순히 응답이 반환됐을 때 인용이 없던 문제를 문장 ID와 원문 대조로 수정했다. `live/paper/grounded.log`, `matrix-graph.log`에서 결과를 확인한다.
- G9는 모의 브라우저에서 5문항 4정답, 정답 잠금, 노트 공유와 삭제한 첨부 제외를 확인했다. 실제 공급자는 용어 6개, 강조 7개와 유효 문항 5개를 생성했다. `live/paper/passages.log`, `practice.log`에 기록했다.
- G10은 식별자·제목 확인, 429, 권한 철회, 중복과 사용자 수정 보존을 격리 시험에서 확인했다. 서지 추출은 패턴 기반으로 모호한 항목은 수동 확인이 필요하다.
- G11은 `deploy/rehearsal-v2-final.log`에서 구버전·빈 저장소 각각 두 번, 저장 실패 507, 강제 종료, 29일 복원과 30일 만료, 별도 복원 및 롤백을 확인했다. 운영 서비스는 변경하지 않았다.

## 쪽 경계 추가 확인

f147ef5~80d79ba에서 여러 쪽에 걸친 선택을 물리 쪽별로 분리했다. 각 쪽의 발췌와 게시 버전을 확인하고 하나의 트랜잭션에 저장한다. 지정 범위 밖의 구절이나 중복 입력 형식은 422로 거절하며 외부 호출이 발생하지 않는다. `ui/cross-page.log`에서 두 쪽에 걸친 인용을 브라우저로 확인했다. 이 보완은 모의 추론으로 검증했다.

## 사고와 보류 항목

1월 1일 로컬 27B 모델의 두 GPU 동시 검증 중 Windows에 그래픽 시간 초과 및 0x133 블루스크린이 기록됐다.
원인 드라이버는 확인하지 못했다. 손상된 Git 객체 19개와 테스트 원문을 별도 복사본에서 재구성했다.
마지막 네 커밋과 파일 ID가 모두 동일함을 확인하고 원래 경로에 복원했다. `git fsck --full --no-dangling`이 통과했다.
후속 검증은 로컬 CPU OCR과 명시적으로 선택한 외부 공급자를 사용했다. 두 GPU의 동시 추론은 재개하지 않았다.

연구 API의 실제 검증은 별도 하네스가 지정한 공개 논문과 합성 PDF로 제한했다. 운영 서버의 번역·QA 인증 설정은 여전히 분리된다.
사용자가 실제 호출을 현재 모델 하나로 한정하고 심층 검증은 모의 모델로 시험하도록 확정했다. 실기기 가상 키보드와 IME는 브라우저 모의 입력과 구분한다. 실제 공급자의 응답 변동이나 모든 장애 조합을 보장하지 않는다.

## 기능별 확인 결과

| 기능 | 확인한 동작 | 확인 범위와 제한 |
|---|---|---|
| F01 요약 | 전체 18쪽과 4구간 통합 결과에 각각 근거 3건 | 모든 요약 스타일의 품질을 개별 채점하지 않음 |
| F02 용어 | 한영 용어와 약어, 문맥, 인용 6건 | 첫 출현 위치는 선택 범위의 영향을 받음 |
| F03 선택 | 7쪽 선택, 초안 유지, 노트·인용·설명 | OCR 텍스트 층은 블록 단위다. 본문 두 쪽에 걸친 발췌는 쪽별 근거 두 건으로 저장했다 |
| F04 이미지 | 원본 페이지에서 정규화 좌표로 자르고 범위 수정 | 6쪽의 혼동행렬과 그래프는 별도 이미지로 검증 |
| F05 대화 | 대화별 기록과 근거, 실행 이벤트, 독립 취소, 재개 | 심층 검증은 사용자 지정대로 모의 모델로 확인 |
| F06 강조 | 목적·방법·결과·한계별 분류와 필터 및 해제 | 출처가 모호하면 위치 재확인 |
| F07 퀴즈 | 실제 5문항 생성, 별도 모의 회차에서 4/5, 중복 채점 방지 | 정답 잠금은 해당 회차에 한정 |
| F08 노트 | 충돌 후 초안 별도 저장, Markdown·CSV, 그림 및 발췌 | 일반 요청의 64 KiB 상한 적용 |
| F09 서지 | 숫자형 묶음과 저자·연도형 인용, BibTeX·APA·IEEE | 저자·연도가 같은 후보는 자동 연결 보류 |
| F10 탐색 | 내부 후보, 외부 식별자와 제목 확인, 요청 제한 상태 | 실제 공개 식별자 조회는 HTTP 429. 정상 응답과 0건은 모의 응답으로 확인 |
| F11 라이브러리 | 원문·번역·노트·태그 검색, 즐겨찾기, 폴더, 휴지통 | 등록 문서의 첫 조회 시 색인. 전체 자료량에 따른 부하 시험은 별도 |
| F12 개인화 | 브라우저별 레이아웃, 본문 크기, 모델과 요청 방식 | 인증된 사용자별 계정은 제공하지 않음 |

## 이전 통합 검증과 재실행 명령

- 독립 기준선은 백엔드 4,880개 통과와 53개 건너뜀, 프론트엔드 615개 통과다. 검증 중 발견한 변경 이력 문서의 순서 회귀는 9ba6aba에서 고쳤고 문서 계약 21개를 다시 확인했다.
- 첫 통합 백엔드 전체 시험은 4,901개 통과, 53개 건너뜀, 실패 0개, 경고 103건으로 202.33초가 걸렸다. Apple 전용·선택 네이티브 모듈·글꼴 조건은 `backend/release.log`에 구분했다. Ruff와 37쪽 OCR 재생은 통과했다. 프론트엔드 단위 시험은 619개 통과했다.
- 브라우저 모의 전체 129개, 복구 13개, Markdown 3개를 확인했다. 연구 전용 시나리오 7개에는 쪽 경계 발췌, 다른 브라우저에서의 편집 충돌과 초안 복사, 4/5 채점, 영역 수정 후 첨부 제거, 통합 검색이 포함된다.
- `ui/audit/9ba6aba/summary.json`은 3개 엔진의 13개 폭, 2개 테마를 집계한다. 가로 넘침과 질문창 잘림은 최대 0px다. 패널 전환·조절 시 원문 위치 오차는 최대 0.003798, 본문 오차는 최대 0.000720이었다. `ime.log`는 Chromium 조합 입력, 키보드 순환과 터치 모의 시험이다.
- `backend/performance.json`의 100쪽 합성 표본은 최초 색인 68.89ms, 열 번 검색의 중앙값 3.41ms를 기록했다. 5구간과 통합에 모의 호출 6회가 필요했고 반복 분석은 0회였다. 실제 모델 응답 시간과 구별한다.
- `live/research-configured.log`는 로컬 임시 서버와 고정 표본, 모의 OCR, 실제 공급자로 검증한 브라우저 결과다. `live/updated-translation-report.json`은 실제 OCR과 실제 번역을 모두 사용했다. 논문 자료는 공개 표본의 텍스트 층을 사용했다.
- `deploy/docker/smoke-release.log`에서 80d79ba의 격리 CPU 이미지와 38개 정적 파일, 작업 4개와 두 개의 독립 볼륨을 확인했다. 검증 후 임시 서비스와 볼륨을 제거했다. 운영 배포와 운영 볼륨 이전은 수행하지 않았다.
- 전체 커밋별 파일과 목적은 증거 디렉터리의 `commits.txt`로 관리한다. 기준 커밋 뒤의 각 커밋은 작성자·커미터, 메시지 형식과 파일 수를 대조한다.

```sh
# Run offline checks from the repository root in the prepared environment.
(cd backend && DISABLE_DOTENV=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --offline --no-sync --with pytest-xdist python -m pytest -n 6 --dist load -ra --tb=short)
(cd backend && .venv/bin/python -m ruff check . ../services && .venv/bin/python ../scripts/replay_unlimited2.py --check)
npm test --prefix frontend
for suite in mock resilience markdown research; do npm --prefix frontend run "test:e2e-$suite" || exit 1; done
git fsck --full --no-dangling
git diff --check 4b414f0 HEAD
```

## 추가 개발과 재검증 · 2027-01-02

- P7·F09~F11에서 라이브러리 안의 같은 논문, 인용·피인용 문서와 관련 자료를 연결했다(451e3f1, 784765f). 외부 검색을 끌 수 있고, 별도 학술 API 키 없이도 내부 결과와 서지 편집·인용 복사가 동작한다(8c57505, 7991077, 62baac4). 429 이후에는 같은 서버에서 연속 재요청을 막고 이전 결과와 시점을 보존한다(5ec964a). 공개 식별자 1건의 외부 조회가 제한된 결과는 `followup/live/metadata.json`에 기록했다.
- P4·P5에서 첫 등장 위치, 추천 질문, 숫자·단위·수식의 불일치 이유를 연결했다(71e527c, 1289bf3, c3b7527). 심층 검증은 원답과 다른 모델을 직접 선택해 확인한 뒤 실행한다. 같은 문서의 원답, 해당 쪽과 저장한 이미지의 바이트를 사용하고 최초 응답은 보존한다(9c7c760, 908c71a, be0c3dd).
- G1~G3에서 읽던 곳으로 복귀할 때 주소창과 저장 진도를 유지하도록 수정했다(834f469, 18d3677, 16ca2c7). 모바일에서 동작 직후 화면 전체 텍스트를 검사하던 시험을 실제 발신 버튼의 초점을 기다리도록 바꿨다. 2쪽에서 1쪽으로 이동 후 복귀하고 다른 브라우저가 2쪽부터 이어 읽는 것을 확인했다(ce56193).
- `cd backend && .venv/bin/python -m pytest tests/test_research*.py` 49개 통과. `node --test frontend/tests/research-reader.test.mjs` 5개와 `npm --prefix frontend run test:e2e-research` 11개 시나리오 통과. `followup/backend/review-crop.log`, `followup/ui/review2.log`, `followup/ui/research-review.png`에 증거가 있다.
- 등록된 현재 모델만 실제 호출했다. 새 로컬 모델을 설치하거나 다중 GPU 추론을 실행하지 않았다.

## 장문·그림·공유 기록 검증

| 항목 | 구현과 재검증 | 근거 |
| --- | --- | --- |
| P2·G4 | 권한 변경, 휴지통 이동, 재OCR 확정 뒤 응답 대기와 공유 계산을 취소한다. 동시 요청 세 건의 모의 원격 호출은 변경 전 한 번이고 이후 추가 호출은 없었다. 다음 로컬 요청이 성공했다. | 5cd556d, 1903c2c, 5db5ba1, b2e8bc7, 100edcc, `followup/backend/activity-checked.log` |
| P3·G1~G3 | 직접 이동만 저장한다. 지연 저장, 편집 충돌, 쪽 이동 직후 닫기와 근거 열람 후 복귀를 확인했다. 3개 엔진에서 각각 화면 상태 46개·조작 12개를 기록했다. 원문 오차 최대 0.003798, 본문 오차 0.005109, 가로 넘침 0px였다. | a8fff19, c4d848f, `ui/audit/523d813/summary.json`, `ime.log` |
| P4·G6~G7 | 일반 텍스트 분모가 구간 경계에서 빠져 OCR 수식도 보호했다. 표 머리·단위·주석을 반복하고 해당 입력에 없던 출처를 통합 단계에서 거절한다. 3쪽 중 한 쪽을 갱신하면 그 구간과 통합을 한 번씩 다시 호출했고 다음 실행은 0회였다. | 27d5308, c9a3909, 675b0b4, 9255a85, 1f174f2, `followup/backend/segments-merge.log` |
| P4·P7·F02·F05·F11 | 한영 용어 대응, 수치·단위와 수식, 한글 짧은 단어, 절별 후보와 대화별 범위를 검사했다. 통합 검색에서 일치한 노트와 용어 결과를 직접 연다. | 3fc2d24, 52fe8a8, 4d916bb, 7105ee8, `followup/backend/retrieval-queries.log` |
| P5·G8 | 144dpi에서 그래프의 세 막대값은 맞았지만 축·범례 검사가 실패했다. 구조화 필드 추가 후 가로축 불일치를 검출했다. 고정 PDF를 270dpi로 다시 렌더링한 뒤 원문 그대로 가로축 세 범주, 세로축, 범례 여섯 개 순서, 세 막대값이 맞았다. 임의 그림의 값을 일치로 확정하지 않는다. | f1b81a0, f441af3, d991f92, 242caf0, 523d813, `live/paper/{openrouter-vision,chart-fields,chart-resolution}.log` |
| P6·G9·G11 | 별도 브라우저에서 4/5점과 오답 한 건을 확인하고 새 회차를 이어 풀었다. 로컬 인용·메모·문답 중 선택한 두 건만 복사해 재시도 시 중복 두 건을 확인했다. MD·CSV에는 필터 대상만 포함했다. | b204cee, 03a574d, 2dca133, 4e98e92, ffa30f9, 221fe8c, `followup/ui/legacy-browser.log` |

### 공급자와 실제 입력

- 979a4e6, 98688bb, 6cf208c, 9aefd44에서 OpenRouter 질문용 키와 모델을 선택 설정으로 추가했다. 운영용 `.env`를 변경하지 않았다. `followup/backend/adapter-guard.log`에서 다른 키 사용 방지, 미설정 및 리디렉션과 오류 노출 방지 등 10건이 통과했다.
- `npm --prefix frontend run test:e2e-research-live -- --configured-provider`로 임시 CPU 서버와 고정 합성 문서에서 실제 OpenRouter 응답을 확인했다. `followup/live/provider-browser.log`에 모델 선택·쪽 지정·기록 공유·내보내기 결과를 남겼다.
- 공개 논문 시험의 `--case auto --case restricted --case split`은 33/36과 8.7% 동시 확인, 1쪽 근거 부족, 18쪽 4구간·근거 3건을 통과했다(`live/paper/scope-segments.log`). 6쪽 혼동행렬에서 양성의 의미와 네 칸의 위치, `TN / (TN + FN)`을 확인했다. 원본 그림을 담은 `followup/live/chart-reference.png`와 비교했다.
- `followup/deploy/migration.log`는 빈 저장소와 구형 작업의 이전을 각각 두 번, 507 오류, 비정상 종료, 백업 복원, 29일·30일 경계와 별도 구버전 복귀를 검증했다.
- 최초 전체 회귀에서 설정표에 새 환경변수 두 개가 없어 문서 계약 1건이 실패했다. 1665580에서 설정표를 고치고 문서·환경변수 검사 14건을 통과했다. 다음 전체 실행은 45%에서 종료 신호로 중단되어 워커 4개로 재시작했다.

## 최종 배포 후보 검증 · 1a34d10

P0~P8과 F01~F12의 구현 및 G0~G11의 지정된 인수 시나리오를 검증했다. 심층 검증은 사용자 요청에 따라 모의 모델 두 개를 썼다. 실행 코드 기준은 1a34d10이며 리더는 화면 검사를 마친 9e108a7과 동일하다. 다음 수치는 같은 실행을 거듭한 횟수를 합산하지 않는다. 실행 결과와 캡처의 기준 경로는 `tmp/reader-rollout/evidence/implementation/`이다.

| 범위 | 최신 결과 | 증거 |
| --- | --- | --- |
| 백엔드 | 수집된 155개 파일의 테스트 5,025개를 6개 묶음으로 실행해 4,973개 통과, 52개 건너뜀, 실패·오류 0건. 수집한 ID와 실행한 ID의 출현 횟수를 대조해 중복·누락 0건을 확인했다. | `followup/backend/collected-release.log`, `group-*.txt`, `part-*-release.xml`, `suite-release.json` |
| 수집 조건 | Apple 전용 MLX 모듈 6개는 Linux에서 모듈 단위로 수집을 생략한다. 위 52개는 수집된 테스트 중 건너뛴 수다. 전체 실행 두 번은 45%, 96%에서 종료 신호를 받았다. 원인은 확정되지 않았고, 부분 실행 결과를 합산하지 않았다. | `followup/backend/collection-mlx.log`, `integrated-final.log`, `full-cpu4.log` |
| 정적 검사 | CI와 같은 `cd backend && .venv/bin/python -m ruff check . ../services` 통과. 저장소 루트의 기본 설정에서만 기존 `services/unlimited_ocr2/check_install.py`의 import 정렬 I001이 표시됐다. 이 파일은 기준점과 동일하다. | `backend/pyproject.toml`, `.github/workflows/ci.yml` |
| 프론트엔드 | 단위 625개, Chromium 전체 129개, 장애 복구 13개, Markdown 3개, 연구 16개 통과. Firefox·WebKit에서도 같은 연구 시험 16개씩 통과했다. | `followup/ui/final-*.log`, `reader-{firefox,webkit}-integrated.log` |
| G1·G2 | 세 엔진마다 13개 폭·두 테마, 배치 전환, 조절, 접기·복귀와 초점 점검. 원문 3쪽과 번역 7쪽의 상대 위치 오차는 각각 최대 0.003798과 0.000988, 외부 가로 넘침 0px다. Chromium의 조합 입력, 터치, 키보드 순환과 축소한 화면도 통과했다. | `ui/audit/9e108a7/summary.json`, `controls.log`, `ime.log` |
| G0 | OCR 37쪽 재생이 기준과 일치했다. CPU Unlimited-OCR-2와 모의 번역·질문은 127개 통과. CPU OCR과 실제 번역은 9개 검사 통과, 10구간 전부 새로 번역하고 원문·번역문 및 대조 PDF를 포함한 파일 8개를 확인했다. | `followup/backend/replay-pdf.log`, `followup/live/ocr-release.log`, `ocr-browser-live.log`, `translation-report.json` |
| G6·G7 | 합성 문서 100쪽 첫 색인 54.07ms, 검색 10회 중앙값 2.80ms. 8·84쪽을 제외한 98쪽을 5구간으로 처리했다. 최초 분석 모의 호출 6회, 재실행 0회이며 실행 시간은 각각 45.02ms와 31.53ms다. | `followup/backend/metrics.py`, `metrics.json` |
| G10 | 공개 arXiv 식별자만 보내는 실제 조회는 속도 제한을 다시 받았다. 별도 키를 쓰지 않는 조회의 정상 응답·0건·제한·차단·이전 결과 표시는 모의 통신으로 확인했다. | `followup/live/metadata-recheck.json`, `followup/ui/final-research.log` |
| G11 | 구형과 빈 저장소의 두 차례 이전, 507·강제 중단, 29일 복원·30일 만료·롤백 통과. 격리 CPU 이미지에서 합성 작업 4개를 검증했다. 두 Compose 프로젝트에서 백업 전후 정적 파일 41개와 소스의 해시가 일치했다. 실행 중 백업 거부, 복원 DB 무결성·외래 키·FTS 대조와 임시 컨테이너·네트워크·볼륨 정리도 통과했다. | `followup/deploy/migration-pdf.log`, `deploy/docker/{candidate,smoke-candidate}-1a34d10.log` |

### 실문서 장애 주입과 최종 확인

- `scripts/verify_e2e.py`의 실문서 검사에서 공개 표본 `sample/2504.19874v1.pdf` 첫 쪽을 CPU로 인식하고 격리된 모의 서버로 번역했다. 92건 통과, 실패 0건이다. 영문·한국어 거부문, 원문 반복, 한 줄 요약, 보호 표시 유실, 태그 변형, 400·429 응답과 손상 PDF 거부 뒤 정상 작업 처리를 확인했다. `followup/live/offline-real.log`에 결과가 있다.
- PDF 내보내기 경고를 별도로 조사했다. 선택된 글꼴에서는 `≈`가 빠져 fdbda92로 재현한 뒤 1a34d10에서 지원 여부에 따라 `≈` 또는 `~=`를 사용하도록 수정했다. 같은 OCR·모의 번역 결과로 일반판과 잘린 페이지를 다시 생성했다. 두 PDF 모두 근사 기호를 검색할 수 있었고 새로 영역을 벗어난 글자는 없었다. 잘린 자료의 경계 단어 5개는 원본과 좌표까지 같았다. 영역이 좁아 원문을 보존하거나 작은 글씨로 조판한 구간은 내보내기 보고서에 남는다. `followup/pdf-approximation.json`에서 전후 수치를 비교할 수 있다.
- 운영 데이터·설정·서비스는 변경하지 않았다. 격리 환경의 전체 결과 요약은 `followup/summary.json`, 파일별 변경 내역은 `commits.txt`에 있다. 실기기 키보드, Apple 전용 실행과 운영 배포는 검증에 포함하지 않았다. CUDA 실추론은 아래 별도 시험에서 확인했다.

```sh
# Run CPU OCR with the public paper and a local translation mock in a fresh workspace.
work=$(mktemp -d)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 \
  backend/.venv/bin/python scripts/verify_e2e.py --device cpu --pages 1 --work "$work"
```

### 통합 단계에서 수정한 회귀

- 브라우저 전용 임시 홈에서 설치 글꼴을 찾지 못한 캡처는 최종 판정에서 제외했다. 호스트 한글 글꼴을 사용할 수 있는 새 Playwright 프로필과 소프트웨어 렌더링으로 다시 촬영했다. WebKit 선택 상자의 글자 잘림, Firefox의 검증 제목 가림과 390px 쪽 이동 버튼 줄바꿈은 각각 c1f9bad, 41cc309, ac55888에서 수정했다.
- 선택 직후 레이아웃이 다시 계산되면 도구가 닫히던 문제를 833c012에서 수정했다. 사용자가 선택한 문장이 화면에 남아 있는 동안 메뉴가 위치를 추적한다. ea8880e에서 두 쪽 발췌 시험도 실제로 보이는 두 구절에 범위를 만든다.
- 다시 연 리더에 이전 서버 진도가 적용돼 상대 위치가 0.48068에서 0.29974로 이동했다. df024c1, 5754123, 8d67d6e에서 새 버전 또는 명시적 이어 읽기만 반영한다. 재검사에서 0.48068을 그대로 유지했다.

```sh
# Run the same backend partitions after collecting IDs in the prepared environment.
cd backend
export CUDA_VISIBLE_DEVICES="" DISABLE_DOTENV=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
evidence="../tmp/reader-rollout/evidence/implementation/followup/backend"
uv run --offline --no-sync --with pytest-xdist python -m pytest -o addopts= -q --collect-only
for i in 1 2 3 4 5 6; do
  uv run --offline --no-sync --with pytest-xdist python -m pytest -o addopts= -v -n 4 --dist load "@$evidence/group-$i.txt" || exit 1
done
```

## CUDA 실추론 검증 · 2027-01-02

- WSL2의 RTX 5060 Ti 16GB 한 장에서 `baidu/Unlimited-OCR-2`를 BF16으로 실행했다. PCI 버스 순서의 1번 카드만 추론 프로세스에 노출했다. CUDA 장치 수 1, 모델과 PCI 주소, SGLang 버전 및 단일 요청 설정을 각각 확인했다. 5070 Ti에 추론을 배정하지 않았다. 기동 중 관측한 최대 사용량은 12,560MiB, 추론 측정 중에는 11,612MiB였다. 종료 후 5060 Ti의 전체 메모리 사용량은 시작 전과 같은 299MiB였다.
- 고정 리비전이 캐시에 있는데도 Hugging Face Hub에서 파일 목록을 요청해 오프라인 기동이 실패했다. f574545와 07247e0에서 회귀 시험을 추가하고 `HF_HUB_OFFLINE`을 로더에 전달했다. CUDA 서비스와 관련 계약 검사 202개가 통과했다.
- 실제 CUDA OCR을 연결한 Chromium 전체 흐름 127개와 Markdown ZIP 3개가 통과했다. 461e8fe에서 추가한 `--cuda-ocr` 경로는 실제 장치 확인 및 연구 시나리오 17개를 통과했다. 질문·심층 검증은 모의 모델을 사용했다. 별도 실제 번역 E2E에서는 `.env`의 현재 공급자 한 개로 합성 자료 10구간을 모두 번역하고 다운로드 8개를 포함한 검사 9개를 통과했다.
- 200dpi에서 고정 합성 표본 6종을 각각 한 번 예열한 뒤 세 번 측정했다. 2쪽 영문은 중앙값 1.983초, 32쪽 장문은 33.721초였다. 공백 정규화 후 표 셀은 278/278개, 숫자 내부 공백까지 보존한 셀은 100/112개, 수식 전사는 18/19개가 일치했다. 한글 보고서의 숫자 간격과 수식 한 건은 이전 평가에도 남아 있던 한계다.
- 외부 전송을 차단한 공개 논문 2604.02230v1은 18쪽을 114.92초에 처리했다. 누락·빈 쪽·반복 생성은 없었다. PDF 텍스트층 기준 쪽별 단어 재현율은 평균 93.65%였다. 외부 전송 없이 `8.7%`를 검색해 2·6쪽을 확인했다. 공개 논문 2504.19874v1의 앞 두 쪽으로 모의 번역 장애와 워커 복구를 포함한 통합 검사 92개가 통과했다.
- [고정 표본별 측정값](../benchmark_docs/unlimited2/validation/2027-01-02/cuda.json)과 [CUDA 재현 절차](UNLIMITED_OCR_2.md#검증-명령)를 참고한다. 상세 시험 기록은 `cuda-SKGFFqGI/proof/`에 보관했다. 로컬 실행기와 임시 저장소를 사용했고 운영 서버나 드라이버 설정은 변경하지 않았다.

## 외부 전송 기본값 변경과 웹 교체 · 2027-01-02

이전 검증 이후 사용자가 기존 문서와 새 업로드에 외부 전송을 기본 허용하도록 요청했다. 이 변경은 P2의 이전 기본 차단 조건을 대체한다. 서버는 전송 직전에 문서 정책을 확인하고 차단된 요청을 거부한다. 번역 키는 질문용으로 명시적으로 지정한 경우에만 사용한다.

- e50a0c0과 aad8fce에서 이전 기본값을 쓰던 활성·휴지통 문서를 스키마 3으로 한 번만 이전하고 업로드에서 `external_allowed=false`를 받도록 했다. 직접 차단한 문서는 유지한다. 3c7810d와 d61c89a에서 파일을 보내기 전에 묶음 전체의 전송 여부를 선택하게 했다.
- 2121774에서 파일 저장과 문서 등록 사이에 종료되면 차단 선택이 사라지는 사례를 재현했다. 525f431에서 미제출 작업의 초기 차단 값을 보존했다. 문서 등록 직전 시험 프로세스를 종료하고 두 번 복구해 차단 유지와 자동 재제출 방지를 확인했다.
- G2에서 320px 화면에 긴 저장 공간 경고를 띄우니 가로 폭이 415px로 늘어났다. 1dc4385로 재현하고 567ce2d에서 상태와 버튼을 줄바꿈했다. 격리된 이미지에서 세 브라우저, 두 테마, 16개 폭, 네 가지 상태의 총 384개 조합을 확인했다. 최대 가로 넘침은 0px였다.
- G4·G11에서 이전 웹 이미지로 만든 시험 문서 4건을 올리고 새 문서 2건을 추가했다. 기본 허용과 명시적 차단, 휴지통 복원, 반복 재시작, 스키마별 백업을 별도 볼륨에 복원한 뒤의 정책과 문서·작업 ID, 원본 해시, 무결성 및 외래 키를 검증했다. 이전 이미지 복귀와 시험 볼륨 정리도 통과했다.
- 사용자 승인 범위에서 기존 문서의 정책을 변경했다. 웹을 정지해 작업 볼륨을 백업하고 원본과 대조한 뒤 웹만 교체했다. GPU 서버의 컨테이너 ID·시작 시각·재시작 횟수, 기존 작업 파일과 DB 기록을 교체 전후 대조했다. 운영 웹에는 525f431을 적용했다. 별도 화면 수정 567ce2d는 다음 배포에 포함한다. 운영 문서로 외부 호출을 시험하지 않았다.
- pytest에서 155개 모듈의 5,037건을 수집했다. 4,985건이 통과했다. Apple 전용 실행 환경, 네이티브 확장 또는 폰트가 필요한 52건은 건너뛰었다. 실패와 수집 ID 누락은 0건이다. Ruff와 37쪽 OCR 재생 검사가 통과했다. 프런트엔드 단위 627건, Chromium 모의 전체 129건·복구 14건·Markdown 3건·연구 17건이 통과했다. Firefox와 WebKit에서도 연구 17건씩을 확인했다.
- 질문 공급자 설정은 문서 정책과 별개다. 번역과 동일한 OpenRouter 키와 모델을 참조하도록 설정했다. 새 설정으로 두 웹 이미지를 네트워크 없이 각각 실행해 `qa_available=true`, `translate_available=true`와 전송 차단 시 403을 확인했다. 브라우저에서는 기본 모델 선택과 모의 응답을 확인했다. 이 설정을 바꾼 뒤 운영 웹은 재시작하지 않았다.
- 공개 표본 `2504.19874v1.pdf` 첫 쪽을 실제 CPU OCR과 로컬 모의 번역 서버로 검사했다. 첫 실행은 74건 통과 뒤 종료 신호로 중단됐다. 새 작업 폴더에서 전체를 다시 실행해 93건 통과, 실패 0건이었다. 차단 후 원격 질문 403, 번역 키 분리, 플레이스홀더 보존, HTTP 400·429와 손상 PDF 거부 뒤 후속 작업 완료를 포함한다. 이 변경을 확인할 때 추가 유료 모델 호출은 없었다.
- 증거는 `policy-3qvHcfLi/` 아래 `backend/suite-summary.json`, `backend/release-e2e.log`, `ui/release-*.log`, `ui/release-*/permission-layout.json`, `deploy/qa-settings.log`, `ui/qa-default-browser.log`, `deploy/cold-restore-verified.log`와 `deploy/rehearsal-v3.log`에 있다.

```sh
# Run with the cached OCR checkpoint, a new workspace and local mock providers.
work=$(mktemp -d)
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 DISABLE_DOTENV=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 \
  backend/.venv/bin/python scripts/verify_e2e.py --device cpu --pages 1 --work "$work"
for engine in chromium firefox webkit; do
  npm --prefix frontend run test:e2e-research -- --browser="$engine" || exit 1
done
```

## 원본과 레이아웃의 실시간 갱신 · 2027-01-02

- 줄이 끝나야 수식을 정리할 수 있어 그 앞에서 확정된 박스까지 대기했다. 9904fbd와 fca4208에서 좌표를 먼저 보내고 닫는 태그가 완성되는 즉시 SSE로 전달했다. 기존 OCR 기록 37쪽과 수식·코드·긴 줄을 섞은 1,100개 사례에서 출력 순서와 최종 문자열이 이전 버전과 일치했다.
- 280e72f에서 화면에 표시된 페이지와 다음에 그릴 페이지를 분리했다. 수신한 박스는 각 페이지에 모으고 디코딩한 원본과 함께 교체한다. 1dbf4ac와 8914f65에서 탭·패널·작업 전환 시 요청을 정리했다. c2e19ed에서 박스의 크기 변화를 없앴다.
- `en-mixed.pdf` 2쪽의 기록을 같은 간격으로 재생하고 2쪽 PNG 응답에 350ms 지연을 추가했다. 좌표가 완성된 시각부터 브라우저가 올바른 원본 위의 박스를 처음 관측한 프레임까지 각 브라우저에서 한 번씩 측정했다. 2ed4f43에서는 13개 중 12개, 수정 후에는 13개 모두 해당 원본에 표시됐다.

| 브라우저 | 변경 전 중앙값 | 변경 후 중앙값 | 원본과 박스가 어긋난 프레임 수 |
|---|---:|---:|---:|
| Chromium | 223ms | 29ms | 8 → 0 |
| Firefox | 228ms | 22ms | 9 → 0 |
| WebKit | 256ms | 51ms | 0 → 0 |

- 같은 표본을 실제 CPU OCR로 실행한 Chromium 시험에서는 13개 박스가 모두 나타났다. 중앙값 25ms, 최댓값 32ms였고 4,075프레임에서 페이지 불일치가 없었다. 위 수치는 좌표가 나온 뒤의 표시 지연이다. 실제 추론에 걸리는 시간은 문서와 장치에 따라 달라진다.
- 세 브라우저에서 응답 지연, 첫 이미지 요청 503, 수동 이동, 스트림 재연결과 되감기를 확인했다. `npm --prefix frontend run test:e2e-resilience`가 페이지 전환 검사를 포함한다. `node --test frontend/tests/live-layout.test.mjs`로 늦게 끝난 디코딩과 재시도를 따로 검사할 수 있다.
- 백엔드 5,044건 중 4,992건이 통과했고 환경 의존 52건을 건너뛰었다. 프런트엔드 단위 632건과 Chromium E2E 164건이 통과했다. 운영 컨테이너와 GPU 설정은 유지했다. 기록은 `live-layout-SXujeZoZ/report.json`과 `measure/`, `real/`, `ui/`, `backend/`에 보관했다.
