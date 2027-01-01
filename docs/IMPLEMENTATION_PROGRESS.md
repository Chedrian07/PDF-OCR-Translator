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

## 진행 상태

P1~P8 및 F01~F12 구현 진행 중. G0~G11 최종 판정 대기. 다음 단계는 문서 수명과 공용 저장소 연결이다.
