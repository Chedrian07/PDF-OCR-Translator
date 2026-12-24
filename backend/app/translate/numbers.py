"""원문과 번역문의 숫자 대조 — 여러 자리 수와 소수가 번역에서 바뀌었는지 본다.

글자가 아니라 **값**으로 비교한다. `300K` → `30만`, `2 million` → `200만`, `1,000` → `1천`,
`Oct 5` → `10월 5일`, `5:30 PM` → `17:30`은 모두 바른 번역이다. 한 자리 정수는 낱말로 풀어
쓰는 일이 흔해(`3 stages` → `세 단계`) 보지 않고, 번역에만 있는 수(`twelve` → `12`)도 문제
삼지 않는다. 순서는 보지 않는다.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal

# 전각 숫자·구두점·빼기 부호와, 자릿수 구분에 쓰는 좁은 공백
_NORMALIZE = str.maketrans("０１２３４５６７８９，．：−", "0123456789,.:-", "\u200b\u2060")
_THIN_GROUP_RE = re.compile(r"(?<=\d)[\u00a0\u2009\u202f'’](?=\d{3}(?!\d))")
# `3 × 10^-4`·`10⁻⁴` — `3e-4`와 같은 꼴로 바꿔 읽는다. `^`가 없는 `3 × 10-4`도 OCR에서 나온다
_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_POWER_RE = re.compile(
    r"(?:(?<![\d.,A-Za-z])(?P<mantissa>\d+(?:\.\d+)?)\s*(?P<times>[×xX*·⋅])\s*)?(?<![\d.,A-Za-z])"
    r"10(?:\s?\^\s?\{?(?P<caret>[+-]?\d{1,2})\}?|(?P<raised>[⁻⁺]?[⁰¹²³⁴-⁹]{1,2})"
    r"|(?(times)(?P<plain>-\d{1,2})|(?!)))(?!\d)"
)

_WORD_SCALES = {
    "hundred": 10**2, "thousand": 10**3, "million": 10**6, "billion": 10**9,
    "trillion": 10**12, "lakh": 10**5, "crore": 10**7,
}
_SUFFIX_SCALES = {
    "k": 10**3, "m": 10**6, "mn": 10**6, "b": 10**9, "bn": 10**9, "t": 10**12, "tn": 10**12,
}
_KO_SMALL = {"십": 10, "백": 100, "천": 1000}
_KO_BIG = {"만": 10**4, "억": 10**8, "조": 10**12, "경": 10**16}

_NUMBER_RE = re.compile(
    r"(?P<num>(?<![\w.])\.\d+|\d+(?:,\d+)*(?:\.\d+)*)"
    r"(?:[eE](?P<exp>[+-]?\d{1,2})(?![A-Za-z0-9_])"
    r"|[\s-]{0,3}(?P<word>hundred|thousand|million|billion|trillion|lakh|crore)s?\b"
    r"|(?P<gap>[ \t]?)(?P<suffix>[KkMmBbTt]|[mbt]n)(?![A-Za-z0-9])"
    r"|\s?(?P<small>[십백천])?\s?(?P<big>[만억조경])"
    r"|\s?(?P<only>[십백천]))?"
)
_RANGE_GAP_RE = re.compile(r"\s*(?:[-‐-―~∼〜～]|to|and|or|에서|내지|또는)\s*[$€£¥₩]?\s*")
_MERIDIEM_RE = re.compile(r"(?::\d\d)?\s?[ap]\.?m\b", re.IGNORECASE)
_SHORT_YEAR_RE = re.compile(
    r"(?:['’]|\b[FC]Y\s?|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s.-]{1,2})$"
)
_SHORT_END_RE = re.compile(r"\s*[-‐-―~/]\s*")

# 숫자 없이 낱말로 쓴 수 — `1 million` → `백만`, `1,000 runs` → `천 번`, `10th` → `열 번째`.
# 홀로 선 낱말만 읽는다: `백본`·`만든`·`조건`의 첫 음절도, `ImageNet만`·`(BERT)만`의 조사도 수가
# 아니다. TOKEN은 수식·코드·참조가 있던 자리다(`Table 2만`).
TOKEN = "\ufffc"
_KO_DIGITS = {ch: n for n, ch in enumerate("일이삼사오육칠팔구", 1)}
_KO_TENS = {"열": 10, "스물": 20, "스무": 20, "서른": 30, "마흔": 40, "쉰": 50,
            "예순": 60, "일흔": 70, "여든": 80, "아흔": 90}
_KO_ONES = {"한": 1, "두": 2, "세": 3, "네": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9}
_KO_COUNTED = (
    r"(?:번\s?째|째|번|개|명|회|배|건|원|달러|가지)"
    r"(?:의|를|을|이|가|은|는|에|로|으로|에서|까지|부터|이상|이하|미만)?"
)
_KO_WORD_RE = re.compile(
    rf"(?<![\w)\]}}%{TOKEN}])(?<!\d )(?P<word>[일이삼사오육칠팔구십백천만억]*[십백천만억][일이삼사오육칠팔구]?)"
    rf"여?(?:{_KO_COUNTED}|을|에서|까지|부터|이상|이하|미만)?(?![가-힣])(?!\s?\d)"  # `만 18세`는 나이다
)
_KO_NATIVE_RE = re.compile(
    rf"(?<![가-힣])(?P<tens>{'|'.join(_KO_TENS)})\s?(?P<ones>{'|'.join(_KO_ONES)})?\s?{_KO_COUNTED}(?![가-힣])"
)
_EMPHASIS = str.maketrans("", "", "*\"'“”‘’")  # `**BERT**만`은 조사, `**백만**`은 수다
_NOON_RE = re.compile(r"(?<![가-힣])(?:정오|자정)(?:에|까지|부터|이후|이전)?(?![가-힣])")
_BARE_NOON_RE = re.compile(r"(?<!12 )(?<!12:00 )\b(?:noon|midday|midnight)\b", re.IGNORECASE)


@dataclass
class _Number:
    """본문의 수 하나. values는 가능한 해석, plain은 단위를 떼고 읽은 값."""

    values: set[Decimal]
    plain: set[Decimal]
    parts: list[Decimal] = field(default_factory=list)  # `128,256`·`3.11.4`를 나눠 읽은 값
    scaled: bool = False    # 원문이 배수(K·million)를 밝혔다 — 단위까지 맞아야 한다
    required: bool = False  # 번역에 있어야 하는 수인가


def _read(match: re.Match) -> _Number:
    token = match["num"]
    parts = [Decimal(p) for p in re.split(r"[.,]", token) if p]
    if token.count(".") > 1:
        number = _Number(set(), set(), parts)  # 버전·날짜(`12.05.2021`)
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", token):  # 유럽식 자릿수 구분 `1.000.000`
            value = Decimal(token.replace(".", ""))
            number.values, number.plain = {value}, {value}
    else:
        value = Decimal(token.replace(",", ""))
        # `1,000`의 `000`처럼 0으로 시작하는 조각이 있으면 목록이 아니라 수 하나다
        listed = "," in token and "." not in token and not re.search(r",0\d", token)
        number = _Number({value}, {value}, parts if listed else [])
        if re.fullmatch(r"\d+,(?:\d\d?|\d{4,})", token):
            number.values.add(Decimal(token.replace(",", ".")))  # 소수점 쉼표 `0,95`
    number.required = "." in token or any(p >= 10 for p in number.parts or number.values)
    if match["exp"]:
        # 가수만 맞으면 되는 수가 아니다 — `1e-4`와 `1e-3`은 다른 값이다
        number.values = {v.scaleb(int(match["exp"])) for v in number.values}
        number.plain, number.parts, number.required = set(number.values), [], True
    return number


def _chain(text: str, matches: list[re.Match], start: int) -> tuple[Decimal, int]:
    """`3억 5천만`·`2만 5,000`처럼 이어 쓴 한국어 수의 값과 마지막 조각 다음 위치."""
    total = section = Decimal(0)
    limit = unit = float("inf")
    index = start
    while index < len(matches):
        match = matches[index]
        if index > start and text[matches[index - 1].end():match.start()] not in ("", " "):
            break  # 공백이 둘 이상이면 표의 다른 칸이다
        if match["num"].count(".") > 1:
            break
        value = Decimal(match["num"].replace(",", ""))
        value *= _KO_SMALL.get(match["small"] or match["only"] or "", 1)
        big = _KO_BIG.get(match["big"] or "", 1)
        if big >= limit or value >= min(limit, unit):
            break  # 앞 단위보다 작지 않은 수(`2만 3만`·`2천 3천`) — 별개의 수다
        section += value
        index += 1
        if big > 1:
            total += section * big
            section, limit, unit = Decimal(0), big, float("inf")
        elif match["only"]:
            unit = _KO_SMALL[match["only"]]
        else:
            break
    return total + section, index


def _power(match: re.Match) -> str:
    exponent = match["caret"] or match["plain"] or match["raised"].translate(_SUPERSCRIPT)
    return f"{match['mantissa'] or 1}e{exponent}"


def _word_value(word: str) -> int:
    """`사천오백만` → 45000000."""
    total = section = digit = 0
    for ch in word:
        if ch in _KO_DIGITS:
            digit = _KO_DIGITS[ch]
        elif ch in _KO_SMALL:
            section += (digit or 1) * _KO_SMALL[ch]
            digit = 0
        else:
            total += (section + digit or 1) * _KO_BIG[ch]
            section = digit = 0
    return total + section + digit


def _spelled(text: str) -> Counter[Decimal]:
    """숫자 없이 낱말로 쓴 수의 값과 개수."""
    text = text.translate(_EMPHASIS)
    values = Counter(Decimal(_word_value(m["word"])) for m in _KO_WORD_RE.finditer(text))
    values.update(
        Decimal(_KO_TENS[m["tens"]] + _KO_ONES.get(m["ones"], 0)) for m in _KO_NATIVE_RE.finditer(text)
    )
    return values


def _numbers(text: str) -> list[_Number]:
    text = _POWER_RE.sub(_power, _THIN_GROUP_RE.sub(",", text.translate(_NORMALIZE)))
    matches = list(_NUMBER_RE.finditer(text))
    numbers = [_read(m) for m in matches]
    scales: list[Decimal | None] = [None] * len(matches)
    index = 0
    while index < len(matches):
        match, number = matches[index], numbers[index]
        if (match["big"] or match["only"]) and number.plain:
            value, end = _chain(text, matches, index)
            number.values = {value}
            if end == index + 1:
                scales[index] = value / max(next(iter(number.plain)), Decimal("1e-9"))
            index = max(end, index + 1)
            continue
        scale = _WORD_SCALES.get(match["word"] or "") or _SUFFIX_SCALES.get(
            (match["suffix"] or "").lower()
        )
        if scale and number.plain:
            scales[index] = Decimal(scale)
            scaled = {v * scale for v in number.plain}
            # `300 K`는 켈빈일 수도 있다 — 접미사는 두 해석을 모두 둔다
            number.values = scaled if match["word"] else number.values | scaled
            number.scaled = True
            number.required |= not match["gap"]
        index += 1

    for i, match in enumerate(matches):
        number = numbers[i]
        before = text[max(0, match.start() - 12):match.start()]
        after = text[match.end("num"):match.end("num") + 12]
        whole = match["num"].isdigit() and len(match["num"]) <= 4
        value = int(match["num"]) if whole else 0
        if i + 1 < len(matches) and scales[i] is None and scales[i + 1]:
            # `10-20 million` — 앞 수도 뒤 수의 단위를 받는다
            if _RANGE_GAP_RE.fullmatch(text, match.end(), matches[i + 1].start()):
                number.values |= {v * scales[i + 1] for v in number.plain}
        if not whole:
            continue
        if i and len(match["num"]) == 3 and text[matches[i - 1].end():match.start()] == " ":
            # `10 000` — 공백으로 자릿수를 나눈 수일 수 있다
            head = matches[i - 1]["num"]
            if head.isdigit() and len(head) <= 3 and head != "0":
                joined = Decimal(head + match["num"])
                number.values.add(joined)
                numbers[i - 1].values.add(joined)
        if _MERIDIEM_RE.match(after) and value <= 12:
            number.values |= {Decimal(value + 12), Decimal(value % 12)}
        elif 12 < value < 24 and re.match(r":\d\d", after):
            number.values.add(Decimal(value - 12))
        head = matches[i - 1]["num"] if i else ""
        if len(match["num"]) < len(head) <= 4 and head.isdigit() and _SHORT_END_RE.fullmatch(
            text, matches[i - 1].end(), match.start(),
        ):
            # `2019-20` → `2019~2020`, `pp. 123–45` → `123~145쪽` — 앞자리를 줄여 쓴 범위의 끝
            end = int(head[:-len(match["num"])] + match["num"])
            if end > int(head):
                number.values.add(Decimal(end))
        if len(match["num"]) == 2:
            if _SHORT_YEAR_RE.search(before) or re.match(r"s\b", after):
                number.values |= {Decimal(1900 + value), Decimal(2000 + value)}
    return numbers


def numbers_differ(source: str, output: str, *, repeated: bool = False) -> bool:
    """source의 여러 자리 정수·소수 가운데 output에서 찾지 못한 것이 있는가.

    repeated=True면 등장 횟수까지 맞아야 한다(표: 같은 값이 여러 칸에 있어도 한 칸이 바뀌면
    드러난다). 산문은 같은 수를 한 번만 옮겨 적기도 해 한 번이라도 있으면 된다.
    """
    wanted = [n for n in _numbers(source) if n.required]
    if not wanted:
        return False
    found = _numbers(output)
    exact: dict[Decimal, set[int]] = {}   # 값 → 그 값으로 읽히는 번역문 수의 번호
    loose: dict[Decimal, set[int]] = {}   # 단위를 뗀 값·쉼표로 이은 목록의 조각까지
    apart: set[Decimal] = set()           # 쉼표로 잇지 않은 수만
    for i, number in enumerate(found):
        for value in number.values:
            exact.setdefault(value, set()).add(i)
        for value in (*number.values, *number.plain, *number.parts):
            loose.setdefault(value, set()).add(i)
        if not number.parts:
            apart |= number.values | number.plain

    seen: Counter[frozenset[Decimal]] = Counter()
    counts: dict[tuple[frozenset[Decimal], bool], int] = {}  # 같은 값의 수마다 다시 세지 않는다
    spelled = _spelled(output)
    # `12 pm` → `정오` — 원문의 `noon`을 옮긴 것은 뺀다
    spelled[Decimal(12)] += max(0, len(_NOON_RE.findall(output)) - len(_BARE_NOON_RE.findall(source)))
    for number in wanted:
        group = frozenset(number.values)
        seen[group] += 1
        if (hits := counts.get((group, number.scaled))) is None:
            index = exact if number.scaled else loose
            hits = len(set().union(*(index.get(value, ()) for value in group)))
            counts[group, number.scaled] = hits
        if hits and (not repeated or seen[group] <= hits):
            continue
        # 쉼표로 이은 목록(`128,256,512`)과 버전·날짜는 나눠 쓴 수가 모두 있으면 된다
        if len(number.parts) > 1 and (apart if number.values else loose.keys()) >= set(number.parts):
            continue
        word = next((value for value in number.values if spelled[value] > 0), None)
        if word is None:
            return True
        spelled[word] -= repeated  # 표에서는 낱말 하나가 수 하나만 대신한다
    return False
