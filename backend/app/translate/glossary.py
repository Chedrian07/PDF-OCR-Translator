"""문서 용어집 — 시드(큐레이션) + 자동 약어(policy A) + LLM 후보 판정.

용어집은 문서 전체에서 용어를 일관되게 번역하기 위한 것이다. 각 유닛 번역 시
그 유닛에 실제 등장하는 용어쌍만 프롬프트에 실어 비대화를 막는다(for_unit).
policy D 용어는 문서 첫 등장 유닛에서만 "역어(원어)" 병기한다.

policy 분류: A=원문 유지(약어·고유명사) B=확립 학술어 C=음차 D=신조어·병기.
매칭은 단어 경계 + 대소문자 무시("cat"이 "category"에 걸리지 않는다). policy A는
프롬프트/캐시 키에서 제외한다(시스템 프롬프트 5번 규칙이 처리).

LLM 실패 시 시드+약어만으로 진행한다(예외를 삼키고 warnings에 남김). 단 취소
(TranslateCancelled)는 실패가 아니라 그대로 올린다. 실패 여부는 llm_failed로 알려
엔진이 그 용어집을 영구 결과로 굳히지 않고 다음 전체 실행에서 다시 판정하게 한다.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import prompts
from .types import TranslateCancelled

_SEED_PATH = Path(__file__).parent / "data" / "seed_ko.json"

# 대문자 n그램 후보에서 제외할 문두 일반어 — LLM 판정 엔트리에도 같은 가드를 건다
# (실측: LLM이 수학 산문 문두어 "Let"을 policy A로 등재 → 전 문서 위반 유발)
_STOPWORDS = {
    "the", "we", "in", "this", "a", "an", "it", "our", "however", "these", "those",
    "for", "and", "of", "to", "is", "are", "was", "were", "that", "with", "as",
    "by", "on", "or", "from", "at", "which", "their", "they", "its", "also",
    "such", "can", "more", "most", "than", "then", "thus", "here", "there",
    "when", "while", "where", "if", "but", "not", "all", "each", "both", "we",
    "figure", "table", "section", "equation", "appendix", "algorithm", "fig", "eq",
    # 수학·학술 산문 문두어 (Let x be…, Note that…, Given a…)
    "let", "given", "note", "suppose", "assume", "consider", "define", "denote",
    "since", "therefore", "hence", "moreover", "furthermore", "finally", "next",
    "now", "recall", "observe", "otherwise", "similarly", "conversely",
    "first", "second", "third",
    # 전치사·접속사·문두 수식어 (실측: LLM이 Despite→비록, Compared→Compared 등재)
    "despite", "although", "though", "unlike", "whereas", "during", "within",
    "without", "between", "among", "until", "unless", "across", "beyond",
    "above", "below", "under", "over", "compared", "using", "based",
    "toward", "towards", "via", "per", "fine",
}


# 시드 역어가 일반 영어 관용 표현까지 '반드시' 강제하지 않게 하는 용법 가드
# (translate-llm-17). 매칭은 표면형뿐이라 'Recall that …'이 '재현율', 'attracted
# considerable attention'이 '어텐션을 받았다'로 강제됐다. 이 구간은 용어 매칭에서 뺀다 —
# 같은 유닛에 기술 용법이 따로 있으면 그쪽으로 여전히 매칭된다.
_GENERAL_USE = {
    "recall": re.compile(
        r"\brecall(?:s|ed|ing)?\s+(?:that|how|why|what|from)\b"
        r"|\b(?:we|us|i|to|reader|readers)\s+(?:briefly\s+)?recall\b",
        re.IGNORECASE,
    ),
    "attention": re.compile(
        r"\b(?:pay|pays|paid|paying|draw|draws|drew|drawn|drawing|attract|attracts|"
        r"attracted|attracting|receive|receives|received|receiving|gain|gains|gained|"
        r"gaining|garner|garners|garnered|deserve|deserves|deserved|merit|merits|"
        r"merited|warrant|warrants|warranted|devote|devotes|devoted|call|calls|called|"
        r"bring|brings|brought)\b(?:\s+[\w-]+){0,3}?\s+attention\b",
        re.IGNORECASE,
    ),
}


def _valid_a_entry(ko: str) -> bool:
    """policy A(원문 유지) 엔트리 형태 검증 — 대문자 2개 미만의 단일 title-case
    일반어(Long, Model, Fine, to-end)를 걸러낸다. 실측: LLM이 문두 대문자
    일반어를 고유명사로 오판해 문서당 수십 건의 위반 오탐을 만들었다.
    CNN·MSE(전대문자), PubLayNet·GPT-4(내부 대문자), 다단어 고유명사는 통과."""
    if " " in ko:
        return True  # 다단어 고유명사구 (Unlimited OCR 등)
    return sum(c.isupper() for c in ko) >= 2

_CAP_NGRAM_RE = re.compile(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2}\b")
_HYPHEN_RE = re.compile(r"\b[a-z]+(?:-[a-z]+)+\b")
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\d?\b")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)
_PLACEHOLDER_RE = re.compile(r"<[mkgucft]\d+\b[^>]*>")


@dataclass
class GlossaryEntry:
    src: str
    ko: str
    policy: str
    first_unit: str = ""  # md 유닛 순서에서의 첫 등장 유닛 id (result.{lang}.md용)
    first_lay: str = ""   # layout 유닛 순서에서의 첫 등장 유닛 id (PDF·리더용)


def _strip_tokens(md_text: str) -> str:
    """수식·코드·태그 등을 공백으로 치환한 스캔용 텍스트(마스킹 재사용)."""
    from .masking import mask

    masked, _ = mask(md_text)
    return _PLACEHOLDER_RE.sub(" ", masked)


def _drop_shouty_lines(scan: str) -> str:
    """전대문자 제목/헤딩 줄 제거 — 약어·후보 추출 전용 전처리.

    실측(PubLayNet): 제목 "LARGEST DATASET EVER FOR DOCUMENT LAYOUT ANALYSIS"의
    OF·LAYOUT·TABLE이 약어(policy A)로 등재돼 문서 전역 위반 161건을 만들었다.
    알파벳의 70%+가 대문자이고 단어 2개+인 줄은 산문이 아니라 제목으로 본다 —
    진짜 약어(CNN 등)는 혼합 대소문자 산문에도 반드시 다시 나타난다."""
    kept = []
    for ln in scan.split("\n"):
        alpha = re.findall(r"[A-Za-z]", ln)
        words = re.findall(r"[A-Za-z]{2,}", ln)
        if len(words) >= 2 and alpha and sum(c.isupper() for c in alpha) / len(alpha) > 0.7:
            continue
        kept.append(ln)
    return "\n".join(kept)


def _stem(s: str) -> str:
    """중복 판정용 초경량 스테밍 — fine-tuned/fine-tuning이 같은 용어로 취급되게."""
    return re.sub(r"(?:ing|ed|es|s)$", "", s)


class Glossary:
    def __init__(self, entries: list[GlossaryEntry] | None = None) -> None:
        self.entries: list[GlossaryEntry] = entries or []
        self.warnings: list[str] = []
        self._re_cache: dict[str, re.Pattern] = {}
        # build_glossary의 LLM 판정 결과 — llm_ok: 호출이 응답을 돌려줬다(엔드포인트
        # 정상 신호), llm_failed: 호출·파싱이 실패해 시드+약어로 강등됐다.
        self.llm_ok = False
        self.llm_failed = False

    def _matcher(self, src: str) -> re.Pattern:
        pat = self._re_cache.get(src)
        if pat is None:
            body = r"\s+".join(re.escape(w) for w in src.split())
            pat = re.compile(r"\b" + body + r"\b", re.IGNORECASE)
            self._re_cache[src] = pat
        return pat

    def _mentions(self, e: GlossaryEntry, scan: str) -> bool:
        """스캔 텍스트에 용어가 (일반 관용 용법을 뺀 뒤에도) 등장하는가."""
        guard = _GENERAL_USE.get(e.src)
        if guard is not None:
            scan = guard.sub(" ", scan)
        return bool(self._matcher(e.src).search(scan))

    def for_unit(self, text: str, unit_id: str = "") -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        """이 유닛에 등장하는 (일반 용어쌍 B/C/D, 첫 등장 병기쌍 D)를 반환.

        unit_id가 엔트리의 첫 등장 유닛(md 순서의 first_unit 또는 layout 순서의
        first_lay)과 일치하는 D 항목만 병기 목록에 들어간다 — layout이 있는 잡에서
        lay:* 유닛이 md 기준 first_unit과 영원히 일치하지 않아 병기가 PDF·md 어디에도
        안 나오던 문제(translate-llm-12).
        수식·코드·인용 내부 매칭 방지 — 번역 대상 텍스트(마스킹 잔여)에서만 찾는다
        (실측: `\\mathrm{mse}` 안의 mse가 매칭돼 프롬프트·캐시 키를 오염시켰다).
        """
        scan = _strip_tokens(text)
        general: list[tuple[str, str]] = []
        first: list[tuple[str, str]] = []
        for e in self.entries:
            if e.policy == "A":
                continue
            if self._mentions(e, scan):
                general.append((e.src, e.ko))
                if e.policy == "D" and unit_id and unit_id in (e.first_unit, e.first_lay):
                    first.append((e.src, e.ko))
        return general, first

    def keep_terms(self, text: str) -> list[str]:
        """이 유닛의 번역 대상 텍스트에 등장하는 policy A 표기(원형) 목록.

        프롬프트의 [원문 유지] 섹션용 — 규칙 5(약어·고유명사 유지)만으로는 모델이
        산문 속 약어를 풀어쓰는 사례가 실측됨(MSE→"평균 제곱 오차"). 유닛별로
        명시해야 강제력이 생긴다. 결정성 위해 정렬, 프롬프트 비대화 방지 상한 12."""
        scan = _strip_tokens(text)
        out = sorted({e.ko for e in self.entries
                      if e.policy == "A" and self._matcher(e.src).search(scan)})
        return out[:12]

    def compute_first_units(self, ordered_units, lay_units=(), *, settled=()) -> bool:
        """문서 순서의 유닛들을 스캔해 각 엔트리의 첫 등장 유닛 id를 채운다.

        md 순서(ordered_units)는 first_unit, layout 순서(lay_units)는 first_lay에 둔다.
        병기가 실제 산출물에 나오려면 그 산출물을 만드는 유닛 순서로 첫 등장을 정해야
        한다 — layout이 있는 잡은 PDF·리더가 lay:* 번역을, result.{lang}.md도 layout으로
        덮이는 줄은 lay:* 번역을 쓴다. 매칭은 for_unit과 같은 규칙(마스킹 잔여 스캔)이라
        수식·코드 안의 등장은 첫 등장으로 치지 않는다. 바뀐 값이 있으면 True.
        settled(문서의 모든 유닛)를 주면 이미 정한 첫 등장이 그 용어를 아직 담고 있는 한 옮기지
        않는다 — 병기 목록은 캐시 키 재료라 자리가 옮겨가면 번역한 유닛을 다시 과금한다.
        """
        before = [(e.first_unit, e.first_lay) for e in self.entries]
        chosen = {uid for pair in before for uid in pair if uid}
        scans = {u.id: _strip_tokens(u.src) for u in settled if u.id in chosen}
        for e in self.entries:
            if not self._mentions(e, scans.get(e.first_unit, "")):
                e.first_unit = ""
            if not self._mentions(e, scans.get(e.first_lay, "")):
                e.first_lay = ""
        for attr, units in (("first_unit", ordered_units), ("first_lay", lay_units)):
            for unit in units:
                scan = _strip_tokens(unit.src)
                for e in self.entries:
                    if not getattr(e, attr) and self._mentions(e, scan):
                        setattr(e, attr, unit.id)
        return before != [(e.first_unit, e.first_lay) for e in self.entries]

    def save(self, path) -> None:
        data = [
            {"src": e.src, "ko": e.ko, "policy": e.policy, "first_unit": e.first_unit,
             "first_unit_lay": e.first_lay}
            for e in self.entries
        ]
        # tmp + os.replace — 기록 도중 ENOSPC·강제 종료로 잘린 JSON이 남으면 그 잡의
        # 번역이 매번 'Expecting value'로 실패했다(UI는 force를 못 보낸다, concurrency-9).
        path = Path(path)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path) -> "Glossary":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([
            GlossaryEntry(
                d["src"], d["ko"], d["policy"], d.get("first_unit", ""),
                d.get("first_unit_lay", ""),
            )
            for d in data
        ])


def load_seed() -> list[GlossaryEntry]:
    data = json.loads(_SEED_PATH.read_text(encoding="utf-8"))
    return [GlossaryEntry(d["src"].lower(), d["ko"], d["policy"]) for d in data]


def extract_candidates(md_text: str) -> list[str]:
    """용어 후보 — 대문자 1-3그램(빈도≥3)·하이픈 소문자 합성어(빈도≥3). 상한 80.

    전대문자 약어는 여기서 제외한다(build_glossary가 자동 policy A로 처리).
    """
    text = _drop_shouty_lines(_strip_tokens(md_text))
    cap = Counter()
    for m in _CAP_NGRAM_RE.finditer(text):
        phrase = re.sub(r"\s+", " ", m.group()).strip()
        if phrase.split()[0].lower() in _STOPWORDS:
            continue
        cap[phrase] += 1
    hyph = Counter()
    for m in _HYPHEN_RE.finditer(text):
        hyph[m.group()] += 1
    cands = [p for p, c in cap.items() if c >= 3]
    cands += [p for p, c in hyph.items() if c >= 3]
    # 안정적 순서: 빈도 내림차순 → 알파벳
    freq = {**cap, **hyph}
    cands.sort(key=lambda p: (-freq[p], p))
    return cands[:80]


def _parse_glossary_json(raw: str) -> list:
    """LLM 응답의 JSON 배열을 관용 파싱 — 코드펜스 벗기고 배열만 추출."""
    s = raw.strip()
    m = re.match(r"^```[^\n]*\n(.*?)```\s*$", s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    i, j = s.find("["), s.rfind("]")
    if i == -1 or j == -1 or j < i:
        return []
    data = json.loads(s[i:j + 1])
    return data if isinstance(data, list) else []


def build_glossary(md_text: str, ordered_units, client, cfg) -> Glossary:
    """시드 + 자동 약어(A) + (client 있으면) LLM 판정으로 용어집을 만든다.

    ordered_units는 md 유닛(문서 순서) — 마지막에 각 엔트리 first_unit을 계산한다.
    LLM 호출·파싱 실패는 삼키고 warnings에 남긴 뒤 시드만으로 진행한다.
    """
    g = Glossary(load_seed())
    seen = {e.src for e in g.entries}

    # 자동 약어 → policy A. 전대문자 제목/헤딩 줄은 제외 — OF·LAYOUT 같은 일반어가
    # 약어로 오등재되는 것을 막는다 (진짜 약어는 혼합 대소문자 산문에 다시 나온다).
    scan = _drop_shouty_lines(_strip_tokens(md_text))
    for ac in sorted(set(_ACRONYM_RE.findall(scan))):
        if ac.lower() in seen or ac.lower() in _STOPWORDS:
            continue
        g.entries.append(GlossaryEntry(ac.lower(), ac, "A"))
        seen.add(ac.lower())

    cands = [c for c in extract_candidates(md_text) if c.lower() not in seen]
    seen_stems = {_stem(s) for s in seen}

    if client is not None and cands:
        try:
            headings = _HEADING_RE.findall(md_text)
            prompt = prompts.build_glossary_prompt(md_text[:2000], headings, cands)
            # 예산은 reasoning effort 연동 (thinking이 길면 4000 고정으로는 JSON이 잘려
            # 시드로 조용히 강등되던 지점). cfg가 없으면(테스트 등) 종전 4000 유지.
            mt = cfg.max_output_tokens if cfg is not None else 4000
            raw = client.complete(prompts.SYSTEM_GLOSSARY, prompt, max_tokens=mt)
            g.llm_ok = True
            for it in _parse_glossary_json(raw):
                if not isinstance(it, dict):
                    continue
                src = str(it.get("src", "")).strip().lower()
                ko = str(it.get("ko", "")).strip()
                pol = str(it.get("policy", "")).strip().upper()
                if not src or not ko or pol not in ("A", "B", "C", "D"):
                    continue
                # 스테밍 중복 가드: 시드 fine-tuning(파인튜닝)이 있는데 LLM이
                # fine-tuned(미세 조정된)를 추가하면 문서 내 표기가 갈라진다.
                if src in seen or src in _STOPWORDS or _stem(src) in seen_stems:
                    continue
                if pol == "A" and not _valid_a_entry(ko):
                    continue
                g.entries.append(GlossaryEntry(src, ko, pol))
                seen.add(src)
                seen_stems.add(_stem(src))
        except TranslateCancelled:
            raise  # 취소는 실패가 아니다 — 시드 용어집을 결과로 남기지 않는다
        except Exception as e:  # noqa: BLE001 — LLM 실패는 치명적이지 않다
            g.llm_failed = True
            g.warnings.append(f"용어집 LLM 판정 실패 — 시드로 진행: {e}")

    g.compute_first_units(ordered_units)
    return g
