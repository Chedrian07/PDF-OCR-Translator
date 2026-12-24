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

# 전각 숫자·구두점과, 자릿수 구분에 쓰는 좁은 공백
_NORMALIZE = str.maketrans("０１２３４５６７８９，．：", "0123456789,.:", "\u200b\u2060")
_THIN_GROUP_RE = re.compile(r"(?<=\d)[\u00a0\u2009\u202f'’](?=\d{3}(?!\d))")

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
    r"(?:[eE](?P<exp>[+-]?\d{1,2})(?!\w)"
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
_ORDINAL_RE = re.compile(r"(?:st|nd|rd|th)\b")
# `10th` → `열 번째`처럼 낱말로 쓴 서수 — 십의 자리별 낱말
_KO_TENS = ("", "열|십", "스물|스무|이십", "서른|삼십", "마흔|사십", "쉰|오십",
            "예순|육십", "일흔|칠십", "여든|팔십", "아흔|구십")


# 숫자 없이 쓰는 큰 수 — `1 million` → `백만`, `1,000` → `천`
_KO_BARE = {
    100: "백", 10**3: "천", 10**4: "만", 10**5: "십만", 10**6: "백만", 10**7: "천만",
    10**8: "일?억", 10**12: "일?조",
}


@dataclass
class _Number:
    """본문의 수 하나. values는 가능한 해석, plain은 단위를 떼고 읽은 값."""

    values: set[Decimal]
    plain: set[Decimal]
    parts: list[Decimal] = field(default_factory=list)  # `128,256`·`3.11.4`를 나눠 읽은 값
    scaled: bool = False    # 원문이 배수(K·million)를 밝혔다 — 단위까지 맞아야 한다
    required: bool = False  # 번역에 있어야 하는 수인가
    ordinal: int = 0


def _read(match: re.Match) -> _Number:
    token = match["num"]
    parts = [Decimal(p) for p in re.split(r"[.,]", token) if p]
    if token.count(".") > 1:
        number = _Number(set(), set(), parts)  # 버전·날짜(`12.05.2021`)
    else:
        value = Decimal(token.replace(",", ""))
        number = _Number({value}, {value}, parts if "," in token and "." not in token else [])
        if re.fullmatch(r"\d+,(?:\d\d?|\d{4,})", token):
            number.values.add(Decimal(token.replace(",", ".")))  # 소수점 쉼표 `0,95`
    number.required = "." in token or any(p >= 10 for p in number.parts or number.values)
    if match["exp"]:
        number.values |= {v.scaleb(int(match["exp"])) for v in number.plain}
    return number


def _chain(text: str, matches: list[re.Match], start: int) -> tuple[Decimal, int]:
    """`3억 5천만`·`2만 5,000`처럼 이어 쓴 한국어 수의 값과 마지막 조각 다음 위치."""
    total = section = Decimal(0)
    limit: float = float("inf")
    index = start
    while index < len(matches):
        match = matches[index]
        if index > start and text[matches[index - 1].end():match.start()].strip(" "):
            break
        if match["num"].count(".") > 1:
            break
        value = Decimal(match["num"].replace(",", ""))
        value *= _KO_SMALL.get(match["small"] or match["only"] or "", 1)
        big = _KO_BIG.get(match["big"] or "", 1)
        if big >= limit or value >= limit:
            break  # 큰 단위 뒤에 더 큰 수 — 별개의 수다
        section += value
        index += 1
        if big > 1:
            total += section * big
            section, limit = Decimal(0), big
        elif not match["only"]:
            break
    return total + section, index


def _numbers(text: str) -> list[_Number]:
    text = _THIN_GROUP_RE.sub(",", text.translate(_NORMALIZE))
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
        if len(match["num"]) == 2:
            century = re.search(r"(\d\d)\d\d\s*[-‐-―~/]\s*$", before)
            if century:  # `2019-20` → `2019~2020`
                number.values.add(Decimal(int(century[1]) * 100 + value))
            if _SHORT_YEAR_RE.search(before) or re.match(r"s\b", after):
                number.values |= {Decimal(1900 + value), Decimal(2000 + value)}
            if _ORDINAL_RE.match(after):
                number.ordinal = value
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

    groups = Counter(frozenset(n.values) for n in wanted)
    for number in wanted:
        need = groups[frozenset(number.values)] if repeated else 1
        index = exact if number.scaled else loose
        hits = set().union(*(index.get(value, ()) for value in number.values))
        if number.values and len(hits) >= need:
            continue
        # 쉼표로 이은 목록(`128,256,512`)과 버전·날짜는 나눠 쓴 수가 모두 있으면 된다
        if len(number.parts) > 1 and (apart if number.values else loose.keys()) >= set(number.parts):
            continue
        if number.ordinal and re.search(_KO_TENS[number.ordinal // 10], output):
            continue
        words = [_KO_BARE[value] for value in number.values if value in _KO_BARE]
        if words and re.search(rf"(?<![\d가-힣])(?:{'|'.join(words)})", output):
            continue
        return True
    return False
