"""비언어 토큰 마스킹 — 번역 전 치환, 번역 후 복원·검증.

수식·코드·이미지·URL·인용·참조·HTML 태그는 번역해서는 안 되는 불변 토큰이다.
이들을 `<m1 v="…"/>` 형태의 플레이스홀더로 바꿔 LLM에 넘기고(v는 조사 선택용
미리보기), 번역문에서 원문으로 복원한다. 복원 실패(누락·중복)는 검증에서 보고되며
엔진이 해당 유닛을 원문 유지로 처리한다.

설계 핵심:
  * **단일 패스 결합 정규식** — 우선순위 순서의 alternation 하나로 스캔한다.
    re.sub는 치환 결과를 재스캔하지 않으므로 플레이스홀더가 자기 자신을
    다시 매칭하는 문제가 원천적으로 없다.
  * 플레이스홀더 번호는 종류를 가로질러 전역 1-based로 증가한다 (예: m1 c2 f3).
  * 복원은 관용적 — 슬래시 누락·속성 변형·공백 삽입을 모두 허용한다.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from .numbers import TOKEN, numbers_differ

# ── 결합 토큰 정규식 (우선순위 = alternation 순서) ────────────────────────
# 그룹명 첫 글자가 종류 코드다: m=수식 k=코드 g=이미지 t=태그 u=URL/DOI/이메일
# c=인용 f=참조. DOTALL은 `.`에만 영향 → 펜스/디스플레이 수식만 개행을 넘는다.
_TOKEN_RE = re.compile(
    r"(?P<k1>```.*?```)"                                    # 1 펜스 코드
    r"|(?P<m1>\$\$.*?\$\$)"                                 # 2 디스플레이 수식
    # 3 인라인 수식(개행 1개 허용, 비어있지 않음). 통화 표기 오인 방지 3규칙:
    #   여는 $ 뒤 공백 금지 / 닫는 $ 앞 공백 금지 / 닫는 $ 뒤 숫자 금지.
    #   "costs $5 and $7 total"은 종전에 "$5 and $"를 수식으로 잡아 그 사이 산문을
    #   통째로 마스킹했다(영어 그대로 잔존). 세 규칙 모두 실 LaTeX(`$x_i$`)엔 무해하다.
    r"|(?P<m2>\$(?![\s$])[^$\n]*(?:\n[^$\n]*)?(?<![\s$])\$(?!\d))"
    # 3b LaTeX 델리미터 — render.py 포터빌리티 계약상 result.md는 \(..\)/\[..\]를
    #    원본 그대로 유지하므로 $-정규화 여부와 무관하게 수식으로 보호한다.
    r"|(?P<m3>\\\[.*?\\\])"                                 # 디스플레이 \[..\]
    r"|(?P<m4>\\\(.*?\\\))"                                 # 인라인 \(..\)
    r"|(?P<k2>`[^`\n]+`)"                                   # 4 인라인 코드
    r"|(?P<g1>!\[[^\]]*\]\([^)\s]*\))"                      # 5 이미지
    # Markdown inline links and reference labels, including relative paths
    # and a single level of parentheses in the destination. Keep prose translatable.
    r"|(?P<u2>(?<=\])(?:\((?:[^()\n]|\([^()\n]*\))*\)|\[[^\]\n]*\]))"
    # 6 HTML 태그 — 속성은 `이름=값` 꼴만, 개행 없이. 종전 `</?[a-zA-Z][^>]*>`는
    #   'If x<y then … A ->'·'a<b holds … c>d'처럼 부등호 사이 산문을 통째로 태그로
    #   삼켜 번역에서 빼 버렸다(보고서에도 안 보임, translate-llm-14).
    r"|(?P<t1></?[a-zA-Z][a-zA-Z0-9:-]*"
    r"(?:[ \t]+[a-zA-Z_:][\w:.-]*[ \t]*=[ \t]*"
    r"(?:\"[^\"\n<>]*\"|'[^'\n<>]*'|[^\s\"'=<>`]+))*[ \t]*/?>)"
    # 7 URL/DOI/이메일 — `<url>`은 통째로, 나머지는 공백·꺾쇠·따옴표·표 구분선에서 끝난다.
    #   끝에 붙은 문장 부호는 _repl이 문장에 돌려준다(_url_end).
    r"|(?P<u1><https?://[^\s<>]+>|(?:https?://|\b10\.\d{4,}/)(?:[^\s<>\"'“”‘’|]|['’](?!s?(?:\W|$)))+"
    r"|[\w.+%-]+@[\w-]+\.[\w.-]+)"
    r"|(?P<c1>\[\d+(?:\s*[,–-]\s*\d+)*\])"             # 8 인용 [1] [1, 2] [3-5]
    r"|(?P<f1>\b(?:Figure|Fig\.?|Table|Tab\.?|Equation|Eqs?\.?|Section|Sec\.?"
    # 9 Fig/Table/Eq/Sec 참조 — 닫는 괄호는 여는 괄호가 있을 때만(`(see Figure 2)`)
    r"|Appendix|Algorithm|Alg\.?)\s*(?:\(\d+(?:\.\d+)*\)?|\d+(?:\.\d+)*))"
    # 10 셸 프롬프트 줄 · 11 단계 마커 · 12 `ls -l` 타임스탬프.
    # 부록의 에이전트 트랜스크립트는 명령과 산문이 한 유닛에 섞여 있어 블록 단위
    # skip(should_skip)이 (오탐을 피하려고 올바르게) 거부한다. 그러면 명령까지
    # 번역돼 재현 불가능한 산출물이 된다 — 실측 result.ko.md:
    #   `$ condensation` → `$ 응축`,  `May 6 10:26` → `5월 6일 10:26`,
    #   `[Step 85/100]` → `[단계 85/100]`.
    # 줄 단위로 불변 토큰으로 묶으면 산문은 번역되고 명령은 그대로 지나간다.
    r"|(?P<k3>^[ \t]*[$%>][ \t]+[^\n]*)"
    r"|(?P<k4>^[ \t]*\[?[ \t]*Step[ \t]*:?[ \t]*\d+[ \t]*/[ \t]*\d+[ \t]*\]?[ \t]*(?=\n|$))"
    # 크기 + 월 + 일 + 시각 + 파일명이 이어지는 `ls -l` 행의 타임스탬프만. 산문 속
    # 날짜(`in May 2024 we …`)는 크기·파일명이 없어 걸리지 않는다.
    r"|(?P<k5>(?<=\s)\d+[ \t]+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
    r"[ \t]+\d{1,2}[ \t]+(?:\d{1,2}:\d{2}|\d{4})(?=[ \t]+\S))",
    re.DOTALL | re.MULTILINE,
)

# 복원·잔여 검사에 쓰는 플레이스홀더 인식 패턴 (id 접두 = 종류 코드)
_PLACEHOLDER_RE = re.compile(r"<[mkgucft]\d+\b[^>]*>")
_RESIDUAL_RE = re.compile(r"<[mkgucft]\d+")
# 관용 복원 — 한 번의 스캔으로 모든 id를 찾는다. `<m1>`, `< m1 />`, 속성 변형(값 바뀜·
# 작은따옴표·따옴표 없음) 허용. 단 속성은 `이름=값` 꼴만 받는다 — 원문 산문의 `i<k1; i++)`
# 이나 `<k1 and x>`가 다음 플레이스홀더의 '>'까지 삼키거나 플레이스홀더로 오인되지 않게.
_PH_ATTRS = r"(?:\s+[A-Za-z_-]+\s*=\s*(?:\"[^\"<>]*\"|'[^'<>]*'|[^\s\"'<>/]+))*"
_ANY_PLACEHOLDER_RE = re.compile(r"<\s*([mkgucft]\d+)\b(" + _PH_ATTRS + r")\s*/?\s*>")
# 모델이 XML 습관으로 만든 쌍 태그 — 빈 쌍(`<m2 v="L"></m2>`)은 자기 닫힘과 같다.
_EMPTY_PAIR_RE = re.compile(
    r"<\s*([mkgucft]\d+)\b(" + _PH_ATTRS + r")\s*/?\s*>\s*<\s*/\s*\1\s*>"
)
_CLOSE_TAG_RE = re.compile(r"<\s*/\s*[mkgucft]\d+\s*>")


def _preview(s: str) -> str:
    """원문 앞 12자 미리보기 — 따옴표·개행·꺾쇠 제거(플레이스홀더 문법 보호)."""
    s = re.sub(r"[\"'\n\r<>]", "", s)
    return s.strip()[:12]


# 프롬프트 줄을 "프롬프트+명령 이름" / "나머지 인자"로 가르는 패턴.
# `$ think "There is no evidence that …"`처럼 인자가 자연어인 명령이 실제로 있고,
# 줄 전체를 불변으로 묶으면 그 문장이 번역면에 영어로 남는다(사용자 규칙 3 위반).
# 반대로 줄 전체를 번역하면 명령 이름까지 번역된다(`$ condense` → `$ 응축`).
# 그래서 명령 이름까지만 불변으로 묶고 자연어 인자는 번역 대상으로 남긴다.
_K3_HEAD = re.compile(r"^([ \t]*[$%][ \t]+\S+)([ \t]+.*)?$")
# `>`는 셸 연속 프롬프트이기도 하고 마크다운 인용 기호이기도 하다. 뒤따르는 명령
# 이름이 없으므로 기호만 보호하고 나머지는 전부 번역 대상으로 넘긴다 — 그래야
# `> The rest of the paper is organized as follows…` 같은 인용문이 번역된다.
_K3_MARK = re.compile(r"^([ \t]*>)([ \t]+.*)?$")


_CLOSING_BRACKETS = {")": "(", "]": "[", "}": "{"}


def _url_end(url: str) -> int:
    """URL·DOI·이메일 토큰에서 끝에 붙은 문장 부호를 뺀 길이.

    닫는 괄호는 URL 안에 짝이 있으면(`…/Foo_(bar)`) URL의 일부다. 부호까지 토큰에 넣으면
    번역문에서 토큰이 문장 가운데로 옮겨질 때 마침표·괄호도 따라갔다.
    """
    end = len(url)
    # 짝 없이 남은 닫는 괄호 수 — 한 글자 뺄 때마다 다시 세면 `)`가 반복된 OCR 출력에서 멈춘다
    unpaired = {close: url.count(close) - url.count(opener) for close, opener in _CLOSING_BRACKETS.items()}
    while end and url[end - 1] in ".,;:!?*)]}":
        last = url[end - 1]
        if last in unpaired:
            if unpaired[last] <= 0:
                break
            unpaired[last] -= 1
        end -= 1
    return end


def protected_spans(text: str) -> Iterator[tuple[int, int]]:
    """Yield math, code and image ranges that must stay intact in model input."""
    for token in _TOKEN_RE.finditer(text):
        if token.lastgroup in {"m1", "m2", "m3", "m4", "k1", "k2", "g1"}:
            yield token.span()


def mask(text: str) -> tuple[str, dict[str, str]]:
    """비언어 토큰을 플레이스홀더로 치환. (masked, {placeholder_id → 원문}) 반환."""
    mapping: dict[str, str] = {}
    counter = [0]
    depth = [0]

    def _place(kind: str, original: str) -> str:
        counter[0] += 1
        pid = f"{kind}{counter[0]}"
        mapping[pid] = original
        return f'<{pid} v="{_preview(original)}"/>'

    def _repl(m: re.Match) -> str:
        kind = m.lastgroup[0]  # 그룹명 첫 글자 = 종류 코드
        original = m.group()
        # 프롬프트 줄의 인자가 자연어면 명령 이름까지만 보호하고 인자는 번역시킨다.
        # depth 가드: 잘라낸 꼬리를 재스캔할 때 이 분기를 다시 타지 않게 한다.
        if m.lastgroup == "k3" and depth[0] == 0:
            pat = _K3_MARK if original.lstrip()[:1] == ">" else _K3_HEAD
            head = pat.match(original)
            tail = (head.group(2) or "") if head else ""
            if tail.strip() and _prose_line(tail):
                out = _place("k", head.group(1))
                depth[0] += 1
                try:
                    return out + _TOKEN_RE.sub(_repl, tail)
                finally:
                    depth[0] -= 1
        if m.lastgroup == "u1":
            end = _url_end(original)
            return _place(kind, original[:end]) + original[end:]
        return _place(kind, original)

    # 여러 줄 JSON·채팅 요청 리스팅은 통째로 코드 토큰 하나 — 그 사이 산문만 스캔한다.
    # 번호는 텍스트 순서대로 이어진다(_place가 카운터를 공유).
    parts: list[str] = []
    last = 0
    for start, end in _json_listing_spans(text):
        parts.append(_TOKEN_RE.sub(_repl, text[last:start]))
        parts.append(_place("k", text[start:end]))
        last = end
    parts.append(_TOKEN_RE.sub(_repl, text[last:]))
    return "".join(parts), mapping


# JSON 멤버 줄(`"role": "user",`)과 괄호만 있는 구조 줄(`},`). 문자열 값이 자연어여도 멤버
# 줄은 산문이 아니다 — 논문이 실은 채팅 요청 템플릿(`"content": "I will attach a thought…"`)이
# 산문으로 세어져 리스팅이 번역 대상이 됐다. 번역하면 실험에 쓴 프롬프트가 원문과 달라지고,
# 116쪽 논문의 추론 추출 템플릿(Figure 35~37)은 번역 모델의 콘텐츠 정책 필터에 매번 걸렸다.
_JSON_MEMBER = re.compile(r"""^\s*"[A-Za-z_][\w-]*"\s*:\s*(?:["\[{]|-?\d|true\b|false\b|null\b)""")
_STRUCTURAL = re.compile(r"^[\s{}\[\](),;]+$")
_FENCE_SPAN = re.compile(r"```.*?```", re.DOTALL)
# 리스팅을 이루는 줄 — 괄호로 시작, `"키":`, 템플릿 자리표시(`@thought`), `//` 주석. 이런 줄이
# 아니면(산문·캡션) 리스팅은 거기서 끝난다 — 캡션을 코드로 삼켜 번역에서 빼지 않게.
_LISTING_LINE = re.compile(r"""^\s*(?:[{}\[\]]|"[^"\n]*"\s*:|@\w|//)""")
_LISTING_MAX_LINES = 400


def _bracket_delta(line: str) -> int:
    """줄 안 `{[`·`]}`의 순증감 — 큰따옴표 문자열 안 괄호(`"{first 40 tokens}"`)는 세지 않는다."""
    delta = 0
    in_string = escaped = False
    for ch in line:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            delta += 1
        elif ch in "}]":
            delta -= 1
    return delta


def _json_listing_spans(text: str) -> list[tuple[int, int]]:
    """여러 줄 JSON·채팅 요청 리스팅의 (시작, 끝) 오프셋 — 산문 문단 안에 섞인 것까지.

    OCR은 리스팅의 코드 펜스를 잃고 앞뒤 산문·캡션과 한 문단으로 합친다. 괄호가 열린 채
    끝나는 `{`/`[` 줄에서 시작해 리스팅 줄(_LISTING_LINE)이 이어지는 동안 묶고, 문자열 밖
    괄호 깊이가 0으로 돌아오거나 산문 줄을 만나면 끝낸다. OCR이 닫는 괄호를 잃어도
    (실측 Gemini 템플릿) 산문 앞에서 끊기므로 캡션을 삼키지 않는다. 멤버 줄이 둘 이상이어야
    하고(수식·참조 오탐 방지), 펜스 코드 안이면 묶지 않는다(k1 토큰이 통째로 보호한다).
    """
    if "{" not in text and "[" not in text:
        return []
    fences = [m.span() for m in _FENCE_SPAN.finditer(text)]
    lines = text.splitlines(keepends=True)
    starts = []
    pos = 0
    for line in lines:
        starts.append(pos)
        pos += len(line)
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(lines):
        head = lines[i].lstrip()
        if head[:1] not in ("{", "[") or _bracket_delta(lines[i]) <= 0 or any(
            a <= starts[i] < b for a, b in fences
        ):
            i += 1
            continue
        depth = members = 0
        last = i
        for j in range(i, min(len(lines), i + _LISTING_MAX_LINES)):
            line = lines[j]
            if not line.strip():
                if depth > 0:
                    continue  # 리스팅 안의 빈 줄
                break
            if not _LISTING_LINE.match(line):
                break  # 산문·캡션 — 리스팅은 여기서 끝난다
            depth += _bracket_delta(line)
            members += bool(_JSON_MEMBER.match(line))
            last = j
            if depth <= 0:
                break
        if members < 2:
            i += 1
            continue
        stop = starts[last] + len(lines[last].rstrip("\r\n"))
        spans.append((starts[i], stop))
        i = last + 1
    return spans


def _lenient_re(pid: str) -> re.Pattern:
    """관용 복원 패턴 — `<m1>`, `< m1 />`, 속성 변형·슬래시 누락 모두 허용."""
    return re.compile(r"<\s*" + re.escape(pid) + r"\b[^>]*?/?\s*>")


def unmask(
    translated: str, mapping: dict[str, str], masked_src: str = "",
) -> tuple[str, list[str], list[str]]:
    """플레이스홀더를 원문으로 복원. (복원문, missing_ids, dup_ids) 반환.

    각 id는 정확히 1회 등장이 정상 — 0회는 missing, 2회 이상은 dup(전부 복원하되
    실패로 보고). 모델 출력에 남은 `<m1`류 잔여물·닫는 태그(`</m2>`)·모르는 id도
    dup에 넣는다.

    **모델 출력을 한 번만 스캔한다**(translate-llm-9). 종전에는 id마다 복원된 텍스트를
    다시 훑어서, 원문 코드·수식에 `i<k1`·`$0<t1$` 같은 문자열이 있으면 완벽한 번역도
    dup으로 영구 실패했고, 원문의 `x<c2>y`가 뒤 id 자리를 차지해 빠진 인용을 놓쳤다.
    masked_src를 주면 원문 산문에 원래 있던 `<t1`류 문자열은 잔여로 세지 않는다.
    """
    counts = dict.fromkeys(mapping, 0)
    unknown: list[str] = []
    # 빈 쌍 태그는 자기 닫힘 하나로 접는다. 내용이 든 쌍은 닫는 태그가 남아 dup이 된다
    # — 종전에는 '</f1>'·'Figure 2그림 2'가 그대로 산출물에 박혔다(translate-llm-10).
    text = _EMPTY_PAIR_RE.sub(r"<\1\2/>", translated)

    def _restore(m: re.Match) -> str:
        pid = m.group(1)
        if pid not in counts:
            unknown.append(m.group(0))
            return m.group(0)
        counts[pid] += 1
        return mapping[pid]  # 함수 치환 — 원문의 백슬래시·그룹참조를 리터럴로 둔다

    out = _ANY_PLACEHOLDER_RE.sub(_restore, text)
    missing = [pid for pid, n in counts.items() if n == 0]
    dup = [pid for pid, n in counts.items() if n >= 2]
    dup.extend(unknown)
    leftover = _ANY_PLACEHOLDER_RE.sub(" ", text)
    expected = _ANY_PLACEHOLDER_RE.sub(" ", masked_src)
    for pattern in (_RESIDUAL_RE, _CLOSE_TAG_RE):
        allowed = pattern.findall(expected)
        for found in pattern.findall(leftover):
            if found in allowed:
                allowed.remove(found)  # 원문 산문에 원래 있던 문자열
            else:
                dup.append(found)
    return out, missing, dup


_TAG_WITH_GAP_RE = re.compile(
    _ANY_PLACEHOLDER_RE.pattern + r"(?:\s*<\s*/\s*\1\s*>)?[ \t]*"
)
_LINE_HEAD_RE = re.compile(r"[ \t]*(?:(?:>|[-+*]|\d{1,9}[.)])[ \t]+)*")


def drop_joined_quote_marks(out: str, mapping: dict[str, str]) -> str:
    """인용문의 줄을 합친 번역에서 문장 가운데로 들어온 인용 기호 토큰을 뺀다(unmask 이전 출력).

    줄마다 있는 `>`는 저마다 토큰이라 줄을 합쳐도 모두 남는다. 복원한 뒤에는 본문의
    부등호(`p > 0.05`)와 구별할 수 없으므로 토큰일 때 뺀다.
    """
    def _drop(m: re.Match) -> str:
        if mapping.get(m[1], "").strip() != ">":
            return m[0]
        head = out[out.rfind("\n", 0, m.start()) + 1:m.start()]
        if _LINE_HEAD_RE.fullmatch(head):
            return m[0]
        return "" if head[-1] in " \t" else " "

    return _TAG_WITH_GAP_RE.sub(_drop, out)


# ── 모델 발명 딜리미터·페이지 마커 새니타이즈 (unmask 이전 원출력에 적용) ─────
# 마스킹된 원문에는 수식 딜리미터가 전혀 없다(전부 플레이스홀더). 따라서 모델
# 출력에 나타나는 `\(` `\[` `$$` 등은 전부 모델이 만들어낸 것이며, 남겨두면
# 수식 카운트 불일치·원문 오염을 일으킨다. 리터럴 <PAGE>도 모델 발명품이다.
# 플레이스홀더 태그의 v 속성 내부에서 치환돼도 무해하다 — unmask는 id로 매칭하고
# 이 치환들은 `<` `>` `/` `=` `"`를 건드리지 않아 태그 구조를 깨지 않는다.
_SANITIZE_SUBS: tuple[tuple[str, str], ...] = (
    ("\\(", "("),
    ("\\)", ")"),
    ("\\[", "["),
    ("\\]", "]"),
    ("$$", ""),      # 이중 달러 제거 (실 수식은 마스킹으로 보호됨)
    ("<PAGE>", ""),  # 리터럴 페이지 마커 제거
)


_LEADING_SOURCE_HEADER_RE = re.compile(r"\A\s*\[번역할 원문\][ \t]*\n")
# 수식 플레이스홀더를 `$…$`로 다시 감싼 출력 — 소형 모델이 LaTeX 습관으로 붙인다(실앱 0.8B·4B:
# 번역 PDF에 '$〈 y, x̃ 〉$를'). 원문의 `$x$`는 달러까지 한 플레이스홀더로 마스킹되고(통화 `$5`는
# 수식이 아니라 산문으로 남는다) 플레이스홀더 양옆에 달러가 붙을 일이 없으니 모델이 지어낸 것이다.
_DOLLAR_WRAPPED_MATH_RE = re.compile(r"\$[ \t]*(<\s*m\d+\b" + _PH_ATTRS + r"\s*/?\s*>)[ \t]*\$")
# 한쪽에만 붙은 달러('$<m3/>에'·'<m3/>$의') — 원문(마스킹본)의 같은 플레이스홀더 옆에 '$'가 없을
# 때만 지운다(원문 산문 '$' 바로 옆의 수식은 원문 표기다). 뒤 달러는 통화('$10')를 피한다.
_DOLLAR_BEFORE_MATH_RE = re.compile(r"\$[ \t]*(<\s*(m\d+)\b" + _PH_ATTRS + r"\s*/?\s*>)")
_DOLLAR_AFTER_MATH_RE = re.compile(r"(<\s*(m\d+)\b" + _PH_ATTRS + r"\s*/?\s*>)[ \t]*\$(?!\d)")


def _source_dollar_next_to(masked: str, ph_id: str, *, before: bool) -> bool:
    """마스킹된 원문에서 그 플레이스홀더 바로 앞(before)·뒤에 '$'가 있는가."""
    tag = r"<\s*" + re.escape(ph_id) + r"\b" + _PH_ATTRS + r"\s*/?\s*>"
    pattern = r"\$[ \t]*" + tag if before else tag + r"[ \t]*\$"
    return re.search(pattern, masked) is not None


def _strip_one_sided_math_dollars(out: str, masked: str) -> tuple[str, int]:
    count = 0

    def _before(match: re.Match) -> str:
        nonlocal count
        if _source_dollar_next_to(masked, match.group(2), before=True):
            return match.group(0)
        count += 1
        return match.group(1)

    def _after(match: re.Match) -> str:
        nonlocal count
        if _source_dollar_next_to(masked, match.group(2), before=False):
            return match.group(0)
        count += 1
        return match.group(1)

    out = _DOLLAR_BEFORE_MATH_RE.sub(_before, out)
    out = _DOLLAR_AFTER_MATH_RE.sub(_after, out)
    return out, count


# 복원된 수식(\(…\)·\[…\]) 옆의 '$' — 원출력 단계 정리가 생기기 전에 캐시된 번역에 남아 있다
# ('$\(〈y, x̃〉\)$를'·'$\(\tilde{x}…\)에'). 캐시는 복원문을 담으므로 원문 수식 문자열로 찾는다.
def strip_math_dollars(text: str, mapping: dict, src: str) -> str:
    """복원문에서 수식 원문 바로 옆에 모델이 붙인 '$'를 지운다 — 원문에 같은 표기가 있으면 둔다.

    양쪽 감싸기('$ 수식 $')는 수식 원문이 무엇이든, 한쪽 달러는 \\(…\\)·\\[…\\] 수식에만 지운다
    (`$…$` 수식은 그 자체가 달러로 끝난다). 뒤 달러는 통화('$10')를 피한다(감사
    delta-pdf-translate-5)."""
    for original in sorted({str(v) for v in mapping.values()}, key=len, reverse=True):
        if not original.startswith(("\\(", "\\[", "$")):
            continue
        quoted = re.escape(original)
        patterns = [r"\$[ \t]*" + quoted + r"[ \t]*\$"]
        if original.startswith(("\\(", "\\[")):
            patterns += [r"(?<!\d)\$" + quoted, quoted + r"\$(?!\d)"]
        for pattern in patterns:
            if re.search(pattern, src) is None:
                text = re.sub(pattern, lambda _match, keep=original: keep, text)
    return text


def sanitize_translation(
    raw: str, masked: str = "", mapping: dict | None = None,
) -> tuple[str, int]:
    """모델 발명 수식 딜리미터·리터럴 <PAGE>를 제거. (정리문, 치환 건수) 반환.

    엔진의 모든 complete() 출력 경로(최초·repair·분할 반쪽)에 unmask 직전 적용한다.
    치환들은 서로 겹치는 문자열을 만들지 않으므로 순서·연쇄 재매칭 문제가 없다.
    치환은 전체에 적용하되 **카운트는 플레이스홀더 태그 밖만** 센다 — v 속성의
    수식 미리보기(v="\\( E=mc…")까지 세면 리포트가 실측(25p 784건)처럼 부풀려진다.
    masked(마스킹된 원문)를 주면 수식 플레이스홀더 한쪽에만 붙은 '$'도, 원문의 같은 자리에
    '$'가 없을 때 지운다(delta-pdf-translate-5). 원문 산문에 '$'가 하나도 없으면 태그 밖의
    '$'는 전부 모델이 지어낸 것이라 지우고('$x$' → 'x'), mapping(플레이스홀더 → 원문)까지 주면
    수식 플레이스홀더 바로 옆에 같은 식을 TeX로 다시 친 '$b \\geq 0$ <m3/>'의 앞 조각을 지운다.
    """
    count = 0
    # 소형 로컬 모델(실측 Qwen3.5-0.8B)이 프롬프트의 마지막 헤더 '[번역할 원문]' 한 줄을
    # 출력 맨 앞에 붙이고 그 뒤에 정상 번역을 낸다 — 그 한 줄만 걷어낸다. 다른 스캐폴딩
    # (용어집·직전 문맥 섹션 echo)이나 본문 중간의 헤더는 그대로 두어 게이트가 거부한다.
    stripped = _LEADING_SOURCE_HEADER_RE.sub("", raw, count=1)
    if stripped != raw:
        raw, count = stripped, 1
    outside = _PLACEHOLDER_RE.sub("", raw)  # 카운트 전용 — 태그(속성 포함) 제거본
    out = raw
    for needle, repl in _SANITIZE_SUBS:
        if needle in out:
            count += outside.count(needle)
            out = out.replace(needle, repl)
    # 플레이스홀더 옆에 같은 식을 TeX로 다시 친 조각 — 한쪽 달러 규칙이 그 '$'를 먼저 지우면
    # '$b \\geq 0 <m3/>'처럼 짝을 잃어 알아볼 수 없으므로 달러 규칙보다 먼저 본다
    retyped = 0
    if masked and mapping:
        out, retyped = _strip_retyped_math(
            out, mapping, open_runs="$" not in _outside_placeholder_tags(masked),
        )
    # 이중 달러를 지운 뒤 — `$$<m1/>$$`는 위에서 이미 맨 플레이스홀더가 됐다
    out, wrapped = _DOLLAR_WRAPPED_MATH_RE.subn(r"\1", out)
    if masked:
        out, single = _strip_one_sided_math_dollars(out, masked)
        wrapped += single
        out, invented = _strip_invented_dollars(out, masked)
        wrapped += invented
        out, tails = _strip_tag_tails(out, masked)
        wrapped += tails
        out, marks = _strip_invented_heading_marks(out, masked)
        wrapped += marks
    return out, count + wrapped + retyped


# 원문에 없는 마크다운 제목 표시 — 소형 모델이 제목 블록('2 Preliminaries')을 '## 2 예비 연구'로 옮겨
# 리더 개요·문서 개요 API·document.html에 '## '가 그대로 찍혔다(실앱 4B; PDF는 평문화로 지운다).
# 원문(마스킹본)의 어느 줄도 제목 표시로 시작하지 않을 때만 지운다 — md 제목 유닛('## Results')은
# 원문에 표시가 있으니 그대로다.
_HEADING_MARK_RE = re.compile(r"^([ \t]*)#{1,6}[ \t]+(?=\S)", re.MULTILINE)


def _strip_invented_heading_marks(out: str, masked: str) -> tuple[str, int]:
    if _HEADING_MARK_RE.search(masked):
        return out, 0
    return _HEADING_MARK_RE.subn(r"\1", out)


# 플레이스홀더 바로 뒤에 모델이 덧붙인 꼬리 — 미리보기(v)가 잘린 식('\\( [50, 6, 1')이거나 백슬래시로
# 끝나 속성이 덜 닫힌 것처럼 보이자 '">'·'>'·'"'로 한 번 더 닫았다(실앱 4B: 번역 PDF·리더에
# 'x(i:j) >'·'\\( \\tilde{x} \\)"'·'[5, 18, 7, 52] "의'). unmask는 '<m1'·'</m1>' 잔여만 보므로
# 그대로 통과했다. 원문(마스킹본)의 같은 플레이스홀더 바로 뒤에 같은 글자가 없을 때만 지우고,
# '>'·'"'는 출력에 원문보다 많은 만큼만 지운다. 따옴표는 꼬리 모양일 때만이다 — 앞에 짝 없는 여는
# 따옴표가 있으면 닫는 따옴표('"벡터 <m1/>"라')이고, 뒤가 조사+공백·문장부호가 아니면 인용을 여는
# 따옴표('<c1/> "어텐션 메커니즘"을')라 둔다.
_TAG_TAIL_RE = re.compile(r"(<\s*([mkgucft]\d+)\b" + _PH_ATTRS + r"\s*/?\s*>)(\"?/?>)")
_TAG_QUOTE_RE = re.compile(
    r"(?<!\")(<\s*([mkgucft]\d+)\b" + _PH_ATTRS + r"\s*/?\s*>)([ \t]?)\""
    r"(?=(?:으로|에서|[의이가을를은는와과로에도만])?(?:[\s,.;:!?)]|$))"
)


def _source_after_tag(masked: str, pid: str) -> str:
    """마스킹된 원문에서 그 플레이스홀더 바로 뒤 몇 글자."""
    found = re.search(r"<\s*" + re.escape(pid) + r"\b" + _PH_ATTRS + r"\s*/?\s*>", masked)
    return masked[found.end():found.end() + 4] if found else ""


def _strip_tag_tails(out: str, masked: str) -> tuple[str, int]:
    count = 0
    # 부등호는 출력의 '>'가 원문보다 많은 만큼만 지운다 — 원문 '$x$ > 0'을 모델이 '<m1/>>0'으로
    # 붙여 쓴 것은 꼬리가 아니라 옮긴 부등호다
    extra_gt = (
        _outside_placeholder_tags(out).count(">") - _outside_placeholder_tags(masked).count(">")
    )

    def _tail(match: re.Match) -> str:
        nonlocal count, extra_gt
        after = _source_after_tag(masked, match.group(2))
        if extra_gt <= 0 or after.startswith(match.group(3)) or after.lstrip(" \t").startswith(">"):
            return match.group(0)
        extra_gt -= 1
        count += 1
        return match.group(1)

    out = _TAG_TAIL_RE.sub(_tail, out)
    extra = (
        _outside_placeholder_tags(out).count('"') - _outside_placeholder_tags(masked).count('"')
    )
    if extra <= 0:
        return out, count

    removed = 0

    def _quote(match: re.Match) -> str:
        nonlocal count, extra, removed
        opened = _outside_placeholder_tags(out[:match.start()]).count('"') - removed
        if (
            extra <= 0 or opened % 2 == 1
            or _source_after_tag(masked, match.group(2)).lstrip(" \t").startswith('"')
        ):
            return match.group(0)
        extra -= 1
        removed += 1
        count += 1
        return match.group(1) + match.group(3)

    return _TAG_QUOTE_RE.sub(_quote, out), count


# 원문 산문에 '$'가 없는데 모델이 변수·짧은 식을 '$…$'로 감싼 것('$x$'·'$d=200$'·'$b$-비트') —
# 소형 모델의 LaTeX 습관이다(실앱 4B: 25쪽 번역 PDF 6쪽에 '$' 39자, 원문 0자). 원문의 수식은
# 달러까지 통째로 플레이스홀더라, 원문 산문(태그 밖)에 '$'가 없으면 출력의 태그 밖 '$'는 지어낸
# 것이다(원문 산문에 통화 '$5'가 있으면 이 규칙을 쓰지 않는다). 짝을 이룬 '$…$'는 통째로 본다 —
# 평범한 글자('x'·'0.5'·'d=200')는 원문처럼 맨글자로 풀고, TeX 표기('x_{i}'·'\\alpha')는 이 앱의
# 인라인 수식 표기 '\\( … \\)'로 바꿔 리더·한국어 미리보기·PDF가 모두 수식으로 그린다(풀면
# '\\alpha'가 글자로 남는다). 짝 없이 남은 '$'는 지우되 숫자 앞의 것은 '10 dollars'를 옮긴 통화일 수
# 있어 남긴다.
_INVENTED_PAIR_RE = re.compile(r"\$(?=[^\s$])([^$\n<>]{0,160}?[^\s$\\])\$")
_INVENTED_DOLLAR_RE = re.compile(r"\$(?!\d)")
_TEX_SYNTAX_RE = re.compile(r"\\[A-Za-z]+|[_^{}]")


def _outside_placeholder_tags(text: str) -> str:
    return _ANY_PLACEHOLDER_RE.sub(" ", text)


def _unwrap_invented_pair(match: re.Match) -> str:
    content = match.group(1).strip()
    return f"\\( {content} \\)" if _TEX_SYNTAX_RE.search(content) else content


def _strip_invented_dollars(out: str, masked: str) -> tuple[str, int]:
    if "$" in _outside_placeholder_tags(masked):
        return out, 0
    count = 0
    pieces: list[str] = []
    last = 0
    for tag in [*_ANY_PLACEHOLDER_RE.finditer(out), None]:
        segment = out[last:tag.start() if tag else len(out)]
        segment, pairs = _INVENTED_PAIR_RE.subn(_unwrap_invented_pair, segment)
        segment, singles = _INVENTED_DOLLAR_RE.subn("", segment)
        count += 2 * pairs + singles
        pieces.append(segment)
        if tag is not None:
            pieces.append(tag.group(0))
            last = tag.end()
    return "".join(pieces), count


# 수식 플레이스홀더 바로 앞·뒤에 같은 식을 TeX로 다시 친 '$…$'(실앱 4B: '어떤 $b \\geq 0$ <m3/>에
# 대해' → 'b ≥ 0 b ≥ 0'으로 두 번 찍혔다). 식이 그 플레이스홀더 원문과 같으면(공백·중괄호·
# 딜리미터 무시) 다시 친 쪽을 지운다. 원문 산문까지 함께 다시 친 경우('B = b <m2 \\cdot/> d'를
# '$B = b \\cdot d$ <m2/>'로)는 그 안에 플레이스홀더의 식이 한 번만 나오면 그 자리에 플레이스홀더를
# 옮겨 넣는다('B = b <m2/> d') — 다른 식이면 번역의 일부일 수 있어 건드리지 않는다.
_RETYPED_BEFORE_RE = re.compile(
    r"\$([^$\n<>]{1,160}?)\$[ \t]*(<\s*(m\d+)\b" + _PH_ATTRS + r"\s*/?\s*>)"
)
_RETYPED_AFTER_RE = re.compile(
    r"(<\s*(m\d+)\b" + _PH_ATTRS + r"\s*/?\s*>)[ \t]*\$([^$\n<>]{1,160}?)\$"
)
# 닫는 '$' 없이 플레이스홀더에 붙은 다시 친 식 — 한쪽 달러 규칙이 닫는 '$'를 이미 지운 옛 캐시
# ('$b \\geq 0\\( b \\geq 0 \\)')나, 모델이 여는 '$'만 쓴 출력
_RETYPED_OPEN_RE = re.compile(
    r"\$([^$\n<>]{1,160}?)[ \t]*(<\s*(m\d+)\b" + _PH_ATTRS + r"\s*/?\s*>)"
)
_MATH_KEY_DROP_RE = re.compile(r"\\[()\[\]]|\$|[\s{}]")
_MATH_DELIMS_RE = re.compile(r"^\s*(?:\\\(|\\\[|\$\$?)(.*?)(?:\\\)|\\\]|\$\$?)\s*$", re.DOTALL)
# 이보다 짧은 식('x')은 다시 친 식 안에서 우연히 겹치기 쉬워 자리를 옮기지 않는다
_RETYPED_INNER_MIN = 2


def _math_key(text: str) -> str:
    return _MATH_KEY_DROP_RE.sub("", text)


def _retyped_fix(typed: str, tag: str, original) -> str | None:
    """다시 친 식(typed)과 플레이스홀더(tag)를 합친 결과 — 해당 없으면 None."""
    if original is None or not _math_key(typed):
        return None
    if _math_key(typed) == _math_key(str(original)):
        return tag
    match = _MATH_DELIMS_RE.match(str(original))
    inner = (match.group(1) if match else "").strip()
    if len(inner) >= _RETYPED_INNER_MIN and typed.count(inner) == 1:
        return typed.replace(inner, tag)
    return None


def _strip_retyped_math(out: str, mapping: dict, *, open_runs: bool = True) -> tuple[str, int]:
    """open_runs=False면 닫는 '$' 없는 꼴은 보지 않는다 — 원문 산문에 '$'(통화)가 있으면 그
    '$'가 다시 친 식의 여는 '$'인지 통화인지 가릴 수 없다."""
    count = 0

    def _before(match: re.Match) -> str:
        nonlocal count
        fixed = _retyped_fix(match.group(1), match.group(2), mapping.get(match.group(3)))
        if fixed is None:
            return match.group(0)
        count += 1
        return fixed

    def _after(match: re.Match) -> str:
        nonlocal count
        fixed = _retyped_fix(match.group(3), match.group(1), mapping.get(match.group(2)))
        if fixed is None:
            return match.group(0)
        count += 1
        return fixed

    out = _RETYPED_BEFORE_RE.sub(_before, out)
    out = _RETYPED_AFTER_RE.sub(_after, out)
    if open_runs:
        out = _RETYPED_OPEN_RE.sub(_before, out)
    return out, count


def tidy_cached_translation(text: str, mapping: dict, src: str, masked: str | None = None) -> str:
    """이전 실행이 캐시한 복원문에 원출력 단계 정리를 다시 적용한다.

    정리 규칙(지어낸 '$'·다시 친 수식 등)이 생기기 전에 캐시된 번역은 재번역해도 캐시 적중으로
    그대로 쓰였다. 복원문의 수식·인용 원문을 그 플레이스홀더로 되돌려(긴 것부터, 같은 원문이 여러
    플레이스홀더면 나온 순서대로 하나씩 — 같은 글자로 복원되니 어느 쪽이든 같다) 같은
    sanitize_translation을 돌리고 다시 복원한다. 되돌린 결과가 플레이스홀더 정합(누락·중복 없음)을
    통과하지 못하면 손대지 않는다. masked는 호출자가 이미 가진 마스킹본(없으면 다시 마스킹)."""
    text = strip_math_dollars(text, mapping, src)
    if masked is None:
        masked = mask(src)[0]
    by_original: dict[str, list[str]] = {}
    for pid, original in mapping.items():
        by_original.setdefault(str(original), []).append(pid)
    pseudo = text
    for original in sorted(by_original, key=len, reverse=True):
        for pid in by_original[original]:
            pseudo = pseudo.replace(original, f"<{pid}/>", 1)
    clean, changed = sanitize_translation(pseudo, masked, mapping)
    if not changed:
        return text
    restored, missing, dup = unmask(clean, mapping, masked)
    return text if missing or dup else restored


# 참고문헌 항목 줄 — "[12] Gersho, A. …" 형태. 헤딩("References") 기반 스킵은
# OCR 출력이 헤딩을 안 뽑으면(실측 2504.19874v1 — 굵은 텍스트/부재) 무력하므로,
# 항목 모양으로 페이지·뷰(md/layout) 무관하게 감지한다.
_REF_LINE_RE = re.compile(r"^\s*\[\d+\]\s+\S")
# 단일 항목일 때 서지 정보 증거 — 연도·arXiv·이니셜("Smith, J.")·권/쪽 표기
_REF_EVIDENCE_RE = re.compile(r"\b(?:19|20)\d{2}\b|arXiv|,\s*[A-Z]\.|\bpp\.\s*\d|\bvol\.\s*\d", re.I)


def _looks_reference_list(text: str) -> bool:
    lines = [ln for ln in text.strip().split("\n") if ln.strip()]
    if not lines:
        return False
    hits = sum(1 for ln in lines if _REF_LINE_RE.match(ln))
    if hits >= 2:
        return True  # [n] 항목이 여럿 → 참고문헌 목록
    # 단일 [n] 줄은 서지 증거가 있을 때만 (본문 "[1] shows that…" 오탐 방지)
    return hits == len(lines) == 1 and bool(_REF_EVIDENCE_RE.search(text))


# ── 코드·CLI 트랜스크립트 판별 ────────────────────────────────────────────
# 부록의 에이전트 트랜스크립트·소스 리스팅은 번역 대상이 아니다. 그런데 셸 명령과
# 코드에는 알파벳이 많아 아래 non-linguistic 규칙(문자 비율 0.3)을 그대로 통과한다.
# 그 결과 왕복 한 번을 쓰고, 출력 게이트(hangul-ratio)가 거부하고, 래더를 소진한 뒤
# 원문 유지로 떨어진다 — PDF에는 "미번역"으로 집계된다. 더 나쁜 경우는 게이트를
# 통과해 **명령이 실제로 번역되는 것**이다(실측: `$ condensation` → `$ 응축`,
# `ls -l` 출력의 `May 6 10:26` → `5월 6일 10:26`). 그러면 재현 불가능한 명령이
# 산출물에 실린다. 그래서 입력 단계에서 걸러 "의도적 원문 유지"로 만든다.
#
# 오탐이 미탐보다 나쁘다: 건너뛴 산문은 재시도도 경고도 없이 영문으로 굳는다.
# 그래서 **산문 줄이 하나라도 있으면 건너뛰지 않는다**. 실측(46p 논문 556블록):
# 코드로 판정 61건 · 그중 산문 오탐 0건 · 현재 실패하는 47건 중 39건 회수.
# 프롬프트 문자 뒤에는 **공백**이 있어야 한다 — `$E = mc^2$`(인라인 수식)를
# 셸 명령으로 오인하지 않기 위해서다. `#`은 아예 뺀다: 마크다운 제목(`# Deep
# Learning`)과 구분할 수 없고, 제목을 건너뛰면 산문이 통째로 영문으로 남는다.
_SHELL_PROMPT = re.compile(r"^\s*[$>%]\s+\S")
_STEP_MARKER = re.compile(r"^\s*#?\s*\[?\s*(?:Step|단계)\s*:?\s*\d+\s*/\s*\d+\s*\]?\s*$")
# OCR이 권한 문자열에 가짜 하이픈을 끼워 넣는다(`-r-w-r--r--`) — 길이에 여유를 둔다.
_LS_LONG = re.compile(r"^\s*[-dlbcps][-rwxsStT]{8,12}\s+\d+\s+\S+")
_JSONISH = re.compile(r"""^\s*[\{\[].*["'][A-Za-z_]+["']\s*[:=]""")
# 셸 정형 출력. 로그 레벨(INFO/ERROR/MESSAGE …)은 넣지 않는다 — 필드 라벨 뒤의
# 산문을 통째로 삼켜 커밋 메시지 16건을 오탐했다(실측 p19).
_SHELL_OUTPUT = re.compile(
    r"^\s*(?:total\s+\d+\s*$"
    r"|\w[\w.-]*:\s*(?:cannot |No such |command not found|Permission denied))"
)
_DECL_KEYWORD = re.compile(
    r"^\s*(?:use|import|from|package|require|#include|#define|def|class|fn|func|"
    r"impl|struct|pub|let|const|var|module|namespace)\s+\S"
)
_CODE_OPS = re.compile(r"::|->|=>|!==|===|==|!=|\+=|-=|&&|\|\||\bself\b")
_ASSIGN = re.compile(r"^\s*[A-Za-z_][\w.\[\]'\"+:-]*\s*=\s*\S")
_BLOCK_OPEN = re.compile(r"[:{]\s*$")
_PATHY = re.compile(
    r"(?:^|\s)(?:\.{0,2}/[\w./-]+|[\w-]+\.(?:py|rs|sh|c|cc|cpp|h|js|ts|json|jpg|md))"
)
_CALLISH = re.compile(r"\w\([^)]*\)")
_IDENT_TOKEN = re.compile(r"^[a-z0-9][a-z0-9._+-]*$")
_SENTENCE_END = re.compile(r"[.!?][\"')\]]?\s*$")
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]{2,}")
_PROMPT_OR_COMMENT = re.compile(r"^\s*(?:[$#>%]+|//|--|;;)\s*")
# 산문 판정 전용 기능어. `with`/`as`/`in`/`for`/`if`/`not`은 파이썬·러스트 키워드
# 이기도 해서 코드 한 줄을 산문으로 오인시킨다(`with open(...) as f:`) — 뺐다.
_PROSE_WORDS = frozenset("""
the of to this that these those it its we our you your they them their there here
was were been being has have had does did would could should might must
which what when where why how because however therefore although while whereas
than such more most also both each any every other another same different
""".split())


def _identifier_list(text: str) -> bool:
    """공백 없는 소문자 식별자를 쉼표로 나열한 블록 (프로젝트명 목록 등)."""
    parts = [p.strip() for p in text.replace("\n", " ").split(",")]
    parts = [p for p in parts if p]
    if len(parts) < 8:
        return False
    return sum(1 for p in parts if _IDENT_TOKEN.match(p)) / len(parts) >= 0.9


def _code_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if (_SHELL_PROMPT.match(s) or _STEP_MARKER.match(s) or _LS_LONG.match(s)
            or _JSONISH.match(s) or _SHELL_OUTPUT.match(s)
            or _JSON_MEMBER.match(s) or _STRUCTURAL.match(s)):
        return True
    if _DECL_KEYWORD.match(s) and not _SENTENCE_END.search(s):
        return True
    if _ASSIGN.match(s) and not _SENTENCE_END.search(s):
        return True   # 단독 대입문은 그 자체로 코드다 (`data[sos+4] = 2`)
    if _SENTENCE_END.search(s):
        return False
    signals = sum((
        bool(_CODE_OPS.search(s)), bool(_BLOCK_OPEN.search(s)), s.endswith(";"),
        bool(_PATHY.search(s)), bool(_CALLISH.search(s)),
    ))
    return signals >= 2


def _prose_line(line: str) -> bool:
    """자연어 문장으로 볼 만한 줄인가 — 하나라도 있으면 블록을 건너뛰지 않는다.

    OCR이 산문 줄 앞에 프롬프트 기호를 잘못 붙이기도 하므로(`$ Since there are no
    pre-built binaries, …`) 기호를 벗겨 낸 본문으로 판정한다.
    """
    s = line.strip()
    if (not s or _LS_LONG.match(s) or _JSONISH.match(s) or _STEP_MARKER.match(s)
            or _SHELL_OUTPUT.match(s) or _JSON_MEMBER.match(s)):
        return False
    body = _PROMPT_OR_COMMENT.sub("", s)
    words = [w.lower() for w in _WORD.findall(body)]
    if len(words) < 6:
        return False
    if _DECL_KEYWORD.match(body) or body.rstrip().endswith(";"):
        return False
    if sum(1 for w in words if w in _PROSE_WORDS) < 2:
        return False
    return len(re.findall(r"[^\w\s]", body)) / max(1, len(body)) < 0.18


def looks_like_code(text: str) -> str:
    """코드·CLI 트랜스크립트면 사유 슬러그, 아니면 빈 문자열."""
    if re.search(r"[가-힣]", text or ""):
        return ""                       # 이미 한국어가 섞였으면 판단하지 않는다
    if _identifier_list(text):
        return "identifier-list"
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return ""
    if any(_prose_line(ln) for ln in lines):
        return ""                       # 산문이 섞였다 — 번역 대상
    return "code" if sum(1 for ln in lines if _code_line(ln)) * 2 > len(lines) else ""


def should_skip(text: str) -> str:
    """번역 불필요 사유를 반환(빈 문자열이면 번역 대상).

    already-korean: 한글이 비공백 문자의 과반 → 이미 번역됨.
    identifier: 전체가 arXiv id 패턴뿐.
    references: 참고문헌 항목 목록 — 서지 정보는 원문 유지가 정책.
    code / identifier-list: 셸 트랜스크립트·소스 코드·식별자 나열 — 번역하면 안 된다.
    non-linguistic: 마스킹 후 잔여에 2자+ 알파벳 단어가 없거나 영문자 비율 < 0.3.
    """
    stripped = text.strip()
    if not stripped:
        return "non-linguistic"

    if _looks_reference_list(text):
        return "references"

    non_ws = len(re.findall(r"\S", text))
    hangul = len(re.findall(r"[가-힣]", text))
    if non_ws and hangul / non_ws > 0.5:
        return "already-korean"

    if re.fullmatch(r"(?:arXiv:\d{4}\.\d{4,5}(?:v\d+)?\s*)+", stripped):
        return "identifier"

    code_reason = looks_like_code(text)
    if code_reason:
        return code_reason

    masked, _ = mask(text)
    residual = _PLACEHOLDER_RE.sub(" ", masked)
    if not re.search(r"[A-Za-z]{2,}", residual):
        return "non-linguistic"
    letters = len(re.findall(r"[A-Za-z]", residual))
    non_ws_r = len(re.findall(r"\S", residual))
    if non_ws_r == 0 or letters / non_ws_r < 0.3:
        return "non-linguistic"
    return ""


# 모델 거부문 — 길이·한글 비율 검사를 빠져나가는 짧은 유닛까지 잡는 마지막 그물.
# 원문에 같은 표현이 있으면(거부를 다루는 문서) 정상 번역이므로 호출부에서 제외한다.
_REFUSAL_RE = re.compile(
    r"(?:cannot|can'?t|unable to|won'?t)\s+(?:translate|assist|help|comply|process)"
    r"|as an ai(?:\s+language)?\s+model"
    r"|i'?m (?:sorry|unable)"
    r"|i am (?:sorry|unable)"
    # 거부문만 잡도록 좁힌다 — 종전 `번역…없`는 "번역 없이"·"번역이 없는" 같은
    # 정상 산문까지 거부문으로 판정했다(원문이 영어라 src 가드도 무력하다).
    # "수 없"/"불가"를 반드시 요구하고 사이 어절도 거부문 관용구로 한정한다.
    r"|번역(?:을|이|은|할|해)?\s*(?:드릴|제공할|수행할)?\s*수\s*없"
    r"|번역(?:을|이|은)?\s*불가"
    r"|죄송(?:합니다|해요)"
    r"|도와드릴\s*수\s*없",
    re.IGNORECASE,
)
# 위 패턴 중 '번역…수 없/불가' 두 갈래 — 번역 불가능성을 다루는 MT·NLP 논문의 정상
# 번역('직역할 수 없으므로', '번역이 불가능하다')에도 나온다(translate-llm-8). 원문이
# 번역을 다룰 때(translat*)는 이 표현만으로 거부문이라 하지 않는다. 사과·영어 거부문은
# 그대로 잡는다.
_KO_TRANSLATE_NEGATION_RE = re.compile(
    r"번역(?:을|이|은|할|해)?\s*(?:드릴|제공할|수행할)?\s*수\s*없|번역(?:을|이|은)?\s*불가"
)
_SRC_ABOUT_TRANSLATION_RE = re.compile(r"translat", re.IGNORECASE)


def _refusal_hit(src: str, out: str) -> bool:
    if not _REFUSAL_RE.search(out) or _REFUSAL_RE.search(src):
        return False
    if _SRC_ABOUT_TRANSLATION_RE.search(src):
        return bool(_REFUSAL_RE.search(_KO_TRANSLATE_NEGATION_RE.sub(" ", out)))
    return True


# 프롬프트 구조 마커 — 번역 결과에 절대 나올 수 없는 문자열이다. 모델이 프롬프트를
# 되돌려주거나(echo 계열 장애) repair 프롬프트를 그대로 출력하면 이 마커가 산출물에
# 박힌다. 실측: fault=echo 실행에서 repair 프롬프트가 result.ko.md에 20벌 들어갔다.
# 문구는 prompts.py가 소유하며, 드리프트는 test_translate_masking.py의
# test_스캐폴딩_마커가_실제_프롬프트와_일치한다 가 잡는다(import 결합 없이 계약만 고정).
_SCAFFOLD_RE = re.compile(
    r"\[번역할 원문|\[원문 유지|\[용어집|\[직전 문맥|\[첫 등장 병기|\[블록 유형"
    r"|\[수정할 번역문|\[원문 — 아래 꺾쇠 태그|\[논문 개요|\[섹션 제목|\[용어 후보"
    r"|다음 꺾쇠 태그가"
)


# 축퇴(반복 루프) — 같은 조각(1–40자)이 연달아 8번 이상 이어진 구간. greedy(온도 0)
# 소형·양자화 모델이 '…영역을만만만만…'처럼 예산 끝까지 같은 토큰을 내는 실패 모드다
# (probe:MLX-02 실측: 512토큰에서 잘린 루프가 길이비 0.55로 게이트를 통과해 캐시됐다).
# 구분선·말줄임(-----, ......)처럼 글자 없는 반복은 축퇴가 아니라 표기라서 뺀다.
_REPEAT_RE = re.compile(r"(.{1,40}?)\1{7,}", re.DOTALL)
_REPEAT_MEANINGFUL_RE = re.compile(r"[0-9A-Za-z가-힣]")
# 이 길이 미만의 반복은 표 행(| 0 | 0 |…)·짧은 나열로 정상 텍스트에도 나온다.
REPEAT_MIN_SPAN = 80


def longest_repetition(text: str) -> int:
    """연속 반복 구간 중 가장 긴 것의 길이(문자) — 없으면 0. 12k자 기준 ~6ms."""
    best = 0
    for m in _REPEAT_RE.finditer(text or ""):
        if _REPEAT_MEANINGFUL_RE.search(m.group(1)):
            best = max(best, len(m.group(0)))
    return best


# 글자 하나(한글 음절·영문자)가 24번 이상 이어지는 것은 어떤 정상 문장에도 없다 —
# 짧은 유닛의 '만만만…' 루프는 위 80자 기준에 못 미쳐도 축퇴다.
_LETTER_RUN_RE = re.compile(r"([A-Za-z가-힣])\1{23,}")


def is_degenerate_repetition(out: str, src: str = "") -> bool:
    """출력에 원문에는 없는 긴 반복 루프가 있는가.

    원문에도 반복(같은 값이 이어진 표 행 등)이 있으면 그 번역도 반복이 정상이므로
    원문 반복의 2배+여유를 넘을 때만 축퇴로 본다.
    """
    if _LETTER_RUN_RE.search(out or "") and not _LETTER_RUN_RE.search(src or ""):
        return True
    span = longest_repetition(out)
    if span < REPEAT_MIN_SPAN:
        return False
    return span > 2 * longest_repetition(src) + REPEAT_MIN_SPAN // 2


# ── 아주 짧은 유닛 전용 검사 (Phase-0 replay: 'Abstract'·arXiv 스탬프 → '요약입니다.') ──
# 짧은 원문은 길이비 하한(0.12)이 몇 글자에 불과해 캔드 문장이 그대로 통과한다.
# 짧은 라벨이 문장으로 바뀌는 것과, 원문의 연도·식별 번호가 사라지는 것은 번역이
# 아니라 대체다 — 둘 다 정상 번역 쌍(real_translation_pairs 168건)에는 없다.
_SHORT_EXEMPT_MAX_CHARS = 40
# 합쇼체 문장 종결 — 시스템 프롬프트가 금지하는 문체이고, 라벨의 번역은 명사구다.
_KO_POLITE_END_RE = re.compile(r"(?:입니다|습니다)\s*[.!?]?\s*$")
_SRC_SENTENCE_END_RE = re.compile(r"[.!?:;]\s*$")
# 연도·식별 번호 — 4자리 이상 숫자는 번역에서 그대로 남는다(구분 쉼표만 생길 수 있다).
_LONG_NUMBER_RE = re.compile(r"\d{4,}")


def _label_became_sentence(src: str, out: str) -> bool:
    """마침표 없는 1–2단어 라벨이 합쇼체 문장('요약입니다.')으로 바뀌었는가."""
    return not _SRC_SENTENCE_END_RE.search(src.strip()) and bool(
        _KO_POLITE_END_RE.search(out.strip())
    )


def _numbers_dropped(residual: str, out_text: str) -> bool:
    """원문의 4자리 이상 숫자가 출력에 **하나도** 없는가(쉼표·공백 구분은 무시)."""
    numbers = _LONG_NUMBER_RE.findall(residual)
    if not numbers:
        return False
    flat = re.sub(r"[,\s]", "", out_text)
    return not any(n in flat for n in numbers)


# 원문을 통째로 품은 출력 — 소형 모델이 원문 영문을 한국어 메타 문장으로 감싸면 한글
# 비율·길이비를 모두 통과해 번역 PDF에 실렸다(실서버 로컬 MLX 0.8B 실측). 진짜 번역은
# 원문 문장을 통째로 옮겨 적지 않는다 — 실번역 쌍(real_translation_pairs 168건)의 최장
# 연속 원문 단어열은 8단어 이상 원문에서 최대 39%(참고문헌 표제)다. 80% 이상이 한 덩어리로
# 같은 순서로 남으면 번역이 아니라 echo다. 8단어 미만 원문은 고유명사·라벨 echo 면제와 같다.
_ECHO_MIN_SRC_WORDS = 8
# 출력의 연속을 볼 토큰 — 영단어와, 연속을 끊는 한글 어절. 영단어만 뽑으면 사이에 낀 한글 역어가
# 사라져 '대규모 언어 모델(large language models), 검색 증강 생성(retrieval augmented …)'처럼
# 프롬프트 규칙 4의 '역어(원어)' 병기로 옮긴 키워드 목록이 원문 단어 100%의 한 덩어리로 보여
# echo로 거부됐다(감사 delta-pdf-translate-4). 한국어 메타 문장 사이에 원문을 통째로 넣은 echo는
# 그 안에 한글이 없어 그대로 잡힌다.
_ECHO_OUT_TOKEN_RE = re.compile(r"[A-Za-z]{2,}|[가-힣]+")
_ECHO_BREAK = "\x00"  # 한글 어절 자리 — 어떤 원문 단어와도 같지 않다


def _embeds_source_run(src_words: list[str], out_words: list[str]) -> bool:
    """원문 단어의 80% 이상(최소 8개)이 출력에 같은 순서로 **연속해** 나오는가."""
    need = max(_ECHO_MIN_SRC_WORDS, (len(src_words) * 4 + 4) // 5)
    if len(out_words) < need:
        return False
    grams = {tuple(out_words[i:i + need]) for i in range(len(out_words) - need + 1)}
    return any(tuple(src_words[i:i + need]) in grams for i in range(len(src_words) - need + 1))


# 표 — HTML 표(행 경계로 나눈 조각은 `<tr>`로 시작한다)와 구분 행이 있는 파이프 표
_TABLE_RE = re.compile(r"<t[rdh]\b|^[ \t]*\|?[ \t]*:?-+:?[ \t]*\|[ \t:|-]*$", re.IGNORECASE | re.MULTILINE)


def is_table(src: str) -> bool:
    return _TABLE_RE.search(src) is not None


def _without_tokens(out: str, mapping: dict) -> str:
    """복원문에서 불변 토큰의 원문을 뺀 본문 — 긴 것부터 빼야 `Figure 2`가 `Figure 21`을 깨지 않는다."""
    for original in sorted(mapping.values(), key=len, reverse=True):
        out = out.replace(original, " ")
    return out


_CLOSE_BEFORE_KO_RE = re.compile(r"</[a-zA-Z][\w:-]*\s*>(?=[가-힣])")


def numbers_changed(src: str, out: str, mapping: dict) -> bool:
    """원문 본문의 여러 자리 수·소수 가운데 번역에서 사라지거나 바뀐 것이 있는가.

    토큰을 모두 공백으로 바꾸면 이웃한 칸의 `2만`과 `5천`이 한 수로, `Table 2만`의 조사가 홀로 선
    수로 읽힌다 — HTML 태그는 줄바꿈으로, 나머지는 TOKEN으로 자리를 남긴다. `<b>Ours</b>만`의
    조사는 앞말에 붙인다."""
    out = _CLOSE_BEFORE_KO_RE.sub("", out)
    for pid, original in sorted(mapping.items(), key=lambda item: len(item[1]), reverse=True):
        out = out.replace(original, "\n" if pid[0] == "t" else TOKEN)
    return numbers_differ(_PLACEHOLDER_RE.sub(" ", mask(src)[0]), out, repeated=is_table(src))


# 저자·연도식 서지 항목 — `Smith, J., & Doe, A. (2020). …`, `J. Smith, A. Doe, …, 2020`,
# `Jane Doe and John Smith. 2020. …`. 번호가 없어 should_skip은 참고문헌으로 보지 못한다.
_CITATION_RE = re.compile(
    r"\W*(?:(?:[^\W\d_][\w'’-]*[ ]){0,2}[^\W\d_][\w'’-]+,\s*[A-Z]\.|(?:[A-Z]\.[ -]?)+[A-Z][\w'’-]+(?:,|\s+and\b))"
    r"[^\n]*(?:\n[^\n]*)*?\b(?:19|20)\d{2}[a-z]?\b"
    r"|\W*[A-Z][^.\n]*(?:\n[^.\n]*)?\.\s(?:19|20)\d{2}[a-z]?\.\s"
)


# 서지 항목 앞의 목록 표시·번호 — `- `, `[3]`, `[Knu97]`, `3.`
_CITATION_MARK_RE = re.compile(r"\s*(?:[-*+•]\s+)?(?:\[[^\]\n]{1,24}\]|\(?\d{1,3}[.)](?=\s))?\s*")
_NAME = r"(?:[^\W\d_a-zß-öø-ÿ][\w'’.-]*|(?:van|von|de|der|den|di|da|del|la|le)(?=\s))"
_FULL_NAME = rf"{_NAME}(?:\s{_NAME}){{0,4}}"
# 이름을 다 적은 저자 여럿, `Smith J, Doe A.`, `Brown et al.`, `Smith, J.`, `J. Smith,`
_AUTHORS_RE = re.compile(
    rf"{_FULL_NAME}(?:,\s*(?:(?:and|&)\s+)?|\s+(?:and|&)\s+)(?:{_FULL_NAME}|et al)"
    rf"|{_FULL_NAME}\s+(?:et al\.|[A-Z]{{1,3}}[,.](?!\d))"
    rf"|{_FULL_NAME},\s*[A-Z]\.|(?:[A-Z]\.[ -]?)+{_FULL_NAME}(?:[,.]|\s+and\b)"
)
# `OpenAI. GPT-4 technical report. 2023.` — `T. Brown acknowledges …`의 이니셜만으로는 저자가 아니다
_ONE_AUTHOR_RE = re.compile(rf"{_FULL_NAME}(?<=\w\w)\.\s")
# 서지에 쓰는 꼴의 연도·쪽·식별자 — `(2020)`, `, 2020.`, `2017;30:59`. 문장 속 `in 2019`나
# 변경 이력의 `. Released 2019.`는 아니다
_SOURCE_DATE_RE = re.compile(
    r"[,.(]\s*(?:(?!Released\b)[A-Z][a-z]{2,8}\.?\s+(?:\d{1,2},\s*)?)?(?:19|20)\d{2}[a-z]?\s*(?:[).,;:]|\Z)"
    r"|\b(?:19|20)\d{2}\s*[;:]\s*\d|\barXiv\b|\bdoi\b|\bpp\.\s*\d"
)
# `May 2015`의 달 이름은 조동사가 아니다
_STATEMENT_RE = re.compile(
    r"\b(?:may|(?i:is|are|was|were|be|been|has|have|had|can|must|should|will|we|our|you|your|it"
    r"|this|these|they|their))\b"
)
# 저자로 시작하지만 문장인 글(`J. Smith and A. Doe contributed …`, `Brown et al. (2020) show …`)과
# 변경 이력(`Version 1.0. …`)
_WRITTEN_NAME = r"(?:(?:[A-Z]\.-?)+|[A-Z][\w'’-]*)(?:\s(?:(?:[A-Z]\.-?)+|[A-Z][\w'’-]*)){0,4}"
_NOT_ENTRY_RE = re.compile(
    rf"(?:{_WRITTEN_NAME}(?:,\s*{_WRITTEN_NAME})*,?\s+(?:and|&)\s+{_WRITTEN_NAME}"
    rf"|{_FULL_NAME}(?:(?:,\s*(?:(?:and|&)\s+)?|\s+(?:and|&)\s+){_FULL_NAME})*(?:,?\s+et al\.?)?"
    r",?\s*\((?:19|20)\d{2}[a-z]?\),?)"
    r"\s+(?!(?:eds?|et|in|of|on|for|with|to|from|at|by|van|von|de|der|den|di|da|del|la|le"
    r"|unpublished|private|personal)\b)[a-z]{2,}\b"
    r"|(?i:version|revision|release|rev\.|v\.?)\s*\d"
)
# 연도 없이 기관·표준 이름부터 적은 항목 — `ISO 4301-1:2016. Cranes: …`, `OpenAI. ChatGPT. https://…`
_SOURCE_NAME_RE = re.compile(r"[A-Z][\w'’:/&.-]*(?:\s[A-Z\d][\w'’:/&.-]*){0,6}\.\s+\S")
# 제목·저자·출처로 나뉜 글 — `The station complies with the Water Act, 2014.`처럼 한 문장이면 서지가 아니다
_SOURCE_PARTS_RE = re.compile(r"[.!?]\s+\S|[\"“]|://")
# 항목이 끝나는 꼴의 마지막 낱말 — 마침표·닫는 괄호·숫자·주소
_CITATION_END_RE = re.compile(r"[.!?)\]>/\d][\"'”’*_`]*\Z|://|\bwww\.|\bdoi\b", re.IGNORECASE)


def _entry_body(text: str) -> str:
    """목록 표시·번호를 뗀 글. 서지 항목일 수 없는 글이면 빈 문자열."""
    body = _CITATION_MARK_RE.sub("", text, count=1)
    return "" if _NOT_ENTRY_RE.match(body) else body


def starts_citation(line: str) -> bool:
    """서지 항목의 첫 줄인가 — 번호나 저자로 시작한다."""
    mark = _CITATION_MARK_RE.match(line)[0]
    return bool(mark.strip() or _AUTHORS_RE.match(line))


def ends_citation(line: str) -> bool:
    """서지 항목의 마지막 줄일 수 있는가 — 줄 끝에서 잘린 이름의 이니셜(`S.`)은 항목의 끝이 아니다."""
    last = line.split()[-1:]
    return bool(last) and not re.fullmatch(r"\W*[A-Z]\.", last[0]) and bool(_CITATION_END_RE.search(last[0]))


def is_citation(text: str) -> bool:
    """서지 항목으로 시작하는 글인가 — 번호·저자·연도 표기의 모양으로 본다."""
    body = _entry_body(text)
    if _looks_reference_list(text) or _CITATION_RE.match(body):
        return True
    if not _SOURCE_DATE_RE.search(body):
        return False
    statement = len(_STATEMENT_RE.findall(body))
    return bool(
        (statement < 3 and _AUTHORS_RE.match(body)) or (not statement and _ONE_AUTHOR_RE.match(body))
    )


def has_source_date(text: str) -> bool:
    """서지 꼴의 연도·식별자가 있고 문장의 동사·대명사는 없는 글 — 제목부터 적은 서지 항목."""
    body = _entry_body(text)
    return (
        bool(_SOURCE_DATE_RE.search(body)) and bool(_SOURCE_PARTS_RE.search(body))
        and not _STATEMENT_RE.search(text)
    )


def may_be_citation(text: str) -> bool:
    """서지 목록 안에 있을 때 서지로 볼 글인가 — 연도가 없는 항목(`… In press.`)과 쪽에 걸쳐 잘린
    항목은 남기고, 이어지는 본문 문단만 가른다."""
    body = _entry_body(text)
    return (
        not reads_like_prose(text) or bool(_SOURCE_DATE_RE.search(body)) or bool(_AUTHORS_RE.match(body))
    )


def names_source(text: str) -> bool:
    """이름 뒤에 마침표를 찍어 시작하고 문장의 동사·대명사는 없는 글 — 서지 항목 사이에 있을 때만 서지로 본다."""
    return bool(_SOURCE_NAME_RE.match(_entry_body(text))) and not _STATEMENT_RE.search(text)


def _name_line(line: str) -> bool:
    """주소·소속처럼 거의 모든 낱말이 대문자로 시작하는 줄 — `…, U.S.A.`의 마침표는 문장 끝이 아니다."""
    words = _WORD.findall(line)
    return sum(word.istitle() for word in words) >= 0.8 * len(words)


def reads_like_prose(text: str) -> bool:
    """문장이 있는 글인가 — 이름·소속·서지·코드 조각은 원문 그대로 나와도 번역 실패가 아니다."""
    if _CITATION_RE.match(text):
        return False
    return any(
        _prose_line(line)
        or (
            _SENTENCE_END.search(line) and not _code_line(line) and not _name_line(line)
            and len(_WORD.findall(line)) >= 4
        )
        for line in text.splitlines()
    )


def looks_untranslated(src: str, out: str, mapping: dict) -> bool:
    """출력 측 최소 검증 — 거부문·요약·원문 echo면 True(엔진이 래더로 보낸다).

    판정 사유가 필요하면 untranslated_reason()을 쓴다 (이 함수는 그 얇은 래퍼다).
    """
    return bool(untranslated_reason(src, out, mapping))


def untranslated_reason(src: str, out: str, mapping: dict) -> str:
    """게이트 판정 사유 — 통과면 "", 거부면 어느 규칙이 걸었는지 나타내는 슬러그.

    사유: scaffold / refusal / repetition / label-sentence / number-mismatch /
    hangul-ratio / echo / length-ratio.

    **오탐 관측용이다.** 게이트는 오탐해도 조용하다 — 정상 번역이 거부되면 래더
    왕복이 늘고, 래더가 소진되면 그 문단이 영어로 남는다(kept_reason=gate-rejected).
    총합만으로는 어떤 규칙이 몇 건을 걸었는지 알 수 없어, 임계값을 조정해야 하는지
    공급자가 고장 난 것인지 운영자가 구분할 수 없었다. 엔진이 사유별로 집계해
    report.json의 gate_reasons에 남긴다.

    입력 측 should_skip()과 대칭인 게이트다. 플레이스홀더 정합만으로는 모델
    거부문("I cannot translate this text.")·한 줄 요약·영문 echo가 문단을 통째로
    대체해도 '성공'으로 통과해 units.json에 캐시된다(무손실 원칙 위반).

    **오탐도 미탐과 마찬가지로 번역 손실이다** — 거절된 출력은 래더(repair→분할)로
    가고 래더가 소진되면 "kept"(원문 보존)로 떨어진다. 즉 정상 번역을 오탐하면
    그 유닛은 영어 원문 그대로 PDF에 남는다. 따라서 임계값은 "실측 분포 밖"에만
    둔다 — 아래 수치는 data/jobs 실번역 쌍 169건으로 측정했다
    (tests/fixtures/real_translation_pairs.json에 고정).
    """
    # 거부문은 길이·한글 비율 검사보다 먼저 본다. 아래 "짧은 원문 면제"는 고유명사가
    # 그대로 되돌아오는 echo를 허용하려는 것이지 원문이 임의 문장으로 대체되는 것을
    # 허용하려는 게 아니다. 면제가 앞서면 'Abstract' 같은 한 단어 제목이 거부문으로
    # 통째로 바뀌어도 통과한다(실 PDF 하네스에서 실측된 유출 경로).
    # 프롬프트 스캐폴딩이 섞인 출력은 어떤 경우에도 번역이 아니다. 원문 길이·언어와
    # 무관하므로 모든 면제보다 앞에 둔다(원문에 같은 문구가 있으면 정상이므로 제외).
    if _SCAFFOLD_RE.search(out) and not _SCAFFOLD_RE.search(src):
        return "scaffold"

    if _refusal_hit(src, out):
        return "refusal"

    residual = _PLACEHOLDER_RE.sub(" ", mask(src)[0])
    # 복원된 불변 토큰(수식·URL·코드)은 한글일 수 없으므로 비율 계산에서 뺀다 —
    # 넣고 세면 수식·표가 많은 정상 번역이 거부문으로 오탐된다. 반복 검사도 같은
    # 이유로 복원 토큰을 뺀 본문끼리 비교한다(같은 수식이 여러 번 나오는 정상 출력).
    out_text = _without_tokens(out, mapping)
    # 반복 루프는 원문 길이·언어와 무관하게 번역이 아니다 — 짧은 원문 면제보다 먼저 본다.
    if is_degenerate_repetition(out_text, residual):
        return "repetition"
    # 표의 값은 문장과 달리 대조해 볼 단서가 없다 — 하나라도 바뀌면 받지 않는다. 산문은 표현이
    # 달라질 여지가 커서 거부하지 않고 엔진이 리포트 경고로만 알린다.
    if is_table(src) and numbers_changed(src, out, mapping):
        return "number-mismatch"

    src_words = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", residual)]
    if len(src_words) <= 2 and _label_became_sentence(src, out):
        return "label-sentence"
    if len(src_words) < 2:
        # 고유명사·짧은 라벨은 원문 그대로 나와도 정상(echo 면제). 단 출력 길이에는
        # 상한을 둔다 — 소형 모델이 [직전 문맥]까지 번역해 'Introduction' 자리에 앞
        # 문단이 통째로 실려도 면제가 그대로 통과시켰다(translate-llm-11).
        if len(out) > max(_SHORT_EXEMPT_MAX_CHARS, 6 * len(src)):
            return "length-ratio"
        return ""
    if len(src) <= 80 and _numbers_dropped(residual, out_text):
        return "number-mismatch"
    non_ws = len(re.findall(r"\S", out_text))
    hangul_ratio = len(re.findall(r"[가-힣]", out_text)) / non_ws if non_ws else 0.0
    if non_ws and hangul_ratio < 0.15:
        # 한글이 적다고 곧바로 echo는 아니다 — 사사문·저자 소속처럼 고유명사가
        # 대부분인 정상 번역은 실측 한글 비율이 0.09~0.13까지 내려간다. 진짜 echo는
        # 원문 영단어가 그대로 다 남는다(잔존율 1.0). 두 신호를 함께 본다.
        out_words = {w.lower() for w in re.findall(r"[A-Za-z]{2,}", out)}
        retention = sum(1 for w in src_words if w in out_words) / len(src_words)
        if hangul_ratio < 0.05 or retention >= 0.9:
            return "hangul-ratio"  # 한글이 사실상 없음 / 원문 영단어 그대로 → 거부문·echo
    # 한국어 메타 문장으로 감싼 원문 echo('…번역하지 않습니다. 문서: <원문> 번역: …')는 한글
    # 비율도 길이비도 통과한다 — 원문 문장이 통째로 남았는지를 따로 본다.
    if len(src_words) >= _ECHO_MIN_SRC_WORDS and _embeds_source_run(
        src_words,
        [
            _ECHO_BREAK if "가" <= token[0] <= "힣" else token.lower()
            for token in _ECHO_OUT_TOKEN_RE.findall(out_text)
        ],
    ):
        return "echo"
    # 한국어 거부문·한 줄 요약은 한글 비율을 통과하므로 길이비로 잡는다.
    # 하한은 **원문 길이로 나눈다** — 한국어는 짧은 명사구일수록 압축이 극단적이다
    # ('Writing the introduction'→'서론 쓰기' 0.208). 실측 165쌍 분포:
    #   len(src)<=80  min 0.208 / p5 0.227 / p10 0.296
    #   len(src)>80   min 0.444 / p10 0.474
    # 하한을 각 구간 분포 밖(0.12 / 0.25)에 둬 오탐 0을 확보한다.
    lo = 0.12 if len(src) <= 80 else 0.25
    hi = 4.0 if mapping else 3.0  # 수식·표 유닛은 상한 완화
    if lo * len(src) <= len(out) <= hi * len(src):
        return ""
    return "length-ratio"
