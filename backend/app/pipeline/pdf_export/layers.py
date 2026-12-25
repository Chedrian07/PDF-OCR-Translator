"""대조 PDF의 두 면을 레이어(선택적 콘텐츠)의 기본 상태 그대로 옮긴다.

show_pdf_page는 쪽 내용과 리소스만 옮기고 문서의 레이어 설정(카탈로그 /OCProperties)은 두고 온다.
설정이 없으면 뷰어는 레이어를 모두 그려, 꺼진 초안 표시나 인쇄 전용 워터마크가 대조본에만 보였다.

설정을 그대로 옮기지 않는다 — 두 면의 레이어가 섞이고, 내용이 같은 레이어 사전은 저장이 하나로
합친다. 대신 옮기기 전의 사본에서 레이어마다 기본 상태를 정해, 가려진 것은 모두 꺼진 레이어 하나를
가리키게 하고(settle_layers) 새 문서에는 그것만 꺼 둔다(declare_hidden_layers). 쪽 내용의 연산자는
고치지 않는다 — 가려진 구간의 글꼴·위치 연산자는 그 뒤의 내용에도 듣는다.
"""

from __future__ import annotations

import functools

from .. import pdf_worker

_HIDDEN_NAME = "Hidden in the original"
_HIDDEN_KEY = "UOCRHidden"  # settle_layers가 만든 레이어의 표시 — 원본에 같은 이름의 레이어가 있을 수 있다
_MAX_DEPTH = 32  # 직접(인라인) 객체를 따라 내려가는 깊이 상한


def _once_per_object(compute):
    """LayerStates의 셈을 객체 번호로 기억한다 — 여럿이 함께 가리키는 객체도 한 번만 읽는다."""

    @functools.wraps(compute)
    def lookup(self, obj):
        mu, known, passed = self._mu, self._known, []
        try:
            while num := mu.pdf_to_num(obj):  # 참조만 든 객체가 이어질 수 있다 — 재귀하지 않는다
                key = compute.__name__, num
                if key in known:
                    value = known[key]
                    break
                known[key] = None  # 참조만 든 객체들이 서로를 가리키면 여기서 멈춘다
                passed.append(key)
                obj = mu.pdf_resolve_indirect(obj)
            else:
                value = compute(self, obj)
        except BaseException:
            for key in passed:  # 셈하지 못한 값을 기억하면 그 객체를 쓰는 다른 묶음까지 틀린다
                del known[key]
            raise
        for key in passed:
            known[key] = value
        return value

    return lookup


class LayerStates:
    """한 문서의 레이어와 레이어 묶음이 화면에서 기본으로 가려지는지 정한다.

    레이어의 규칙은 MuPDF(pdf_is_ocg_hidden)와 같지만 MuPDF에 묻지 않는다 — MuPDF는 레이어마다
    설정의 목록과 /Intent를 처음부터 견주고, 그 전에 레이어 창의 목록(/Order)을 모두 펼친다. 1KB
    파일의 레이어 하나에 1초가 걸리고, 배열이 서로를 가리키는 2KB 파일은 메모리를 다 썼다. 여기서는
    설정도 레이어도 한 번씩만 읽어 문서 크기에 비례하는 시간에 끝낸다."""

    def __init__(self, mu, pdoc) -> None:
        self._mu, self._pdoc = mu, pdoc
        self._known: dict[tuple[str, int], object] = {}  # (셈, 객체 번호) → 값
        self._expressions: dict[int, bool | None] = {}  # 표시 조건식의 객체 번호 → 값

    def hidden(self, layer) -> bool:
        """/OC의 값이 가려지는가 — 정할 수 없으면 보이는 것이다."""
        try:
            shown = self._layer_shown(layer)
            return (self._membership_shown(layer) if shown is None else shown) is False
        except Exception as error:  # noqa: BLE001 — 손상된 레이어(MuPDF 예외 타입이 다양함)
            if pdf_worker.out_of_memory(error):
                raise
            return False

    @functools.cached_property
    def _settings(self) -> tuple[dict[int, bool], set[str]]:
        """기본 설정 — (목록에 든 레이어의 객체 번호 → 켜져 있는가, 설정의 /Intent)."""
        mu = self._mu
        settings = _layer_settings(mu, self._pdoc)
        config = mu.pdf_dict_gets(settings, "D")
        if mu.pdf_is_null(config):
            return {}, set()

        def references(array):
            refs = (mu.pdf_array_get(array, i) for i in range(mu.pdf_array_len(array)))
            return [(mu.pdf_to_num(ref), mu.pdf_to_gen(ref)) for ref in refs]

        base = mu.pdf_to_name(mu.pdf_dict_gets(config, "BaseState")) != "OFF"
        states = dict.fromkeys(references(mu.pdf_dict_gets(settings, "OCGs")), base)
        for key, state in (("ON", True), ("OFF", False)):
            for ref in references(mu.pdf_dict_gets(config, key)):
                if ref in states:  # 세대 번호까지 같아야 같은 레이어다
                    states[ref] = state
        return (
            {num: state for (num, _generation), state in states.items()},
            set(_names(mu, mu.pdf_dict_gets(config, "Intent"))),
        )

    @_once_per_object
    def _layer_shown(self, layer) -> bool | None:
        """레이어가 보이는가 — 레이어가 아니면 None."""
        mu = self._mu
        if _type_of(mu, layer) != "OCG":
            return None
        listed, intents = self._settings
        if not listed:  # 레이어 목록이 없는 설정은 아무것도 가리지 않는다
            return True
        view = mu.pdf_dict_gets(mu.pdf_dict_gets(layer, "Usage"), "View")
        if mu.pdf_to_name(mu.pdf_dict_gets(view, "ViewState")) == "OFF":
            return False
        if intents and not self._intended(mu.pdf_dict_gets(layer, "Intent")):
            return False
        return listed.get(mu.pdf_obj_parent_num(layer), True)

    @_once_per_object
    def _intended(self, intent) -> bool:
        """레이어의 /Intent에 설정의 /Intent와 맞는 것이 있는가 — 적지 않았으면 View다."""
        mu = self._mu
        _listed, intents = self._settings
        names = _names(mu, intent)
        if not names and not mu.pdf_is_array(intent):
            names = ["View"]
        return any(name == "All" or name in intents or "All" in intents for name in names)

    @_once_per_object
    def _membership_shown(self, membership) -> bool | None:
        """묶음(/OCMD)이 보이는가 — 묶음이 아니거나 표시 조건식이 잘못됐으면 None.

        이것은 MuPDF와 다르다. MuPDF는 /VE를 보지 않고, 꺼진 레이어 하나의 /AllOn을 보인다고, 켜진
        것이 섞인 /AnyOff를 가려진다고 답한다."""
        mu = self._mu
        if _type_of(mu, membership) != "OCMD":
            return None
        expression = mu.pdf_dict_gets(membership, "VE")
        if mu.pdf_is_array(expression):  # /OCGs·/P보다 우선한다
            return self._expression_shown(expression)
        states = self._group_states(mu.pdf_dict_gets(membership, "OCGs"))
        if not states:
            return True
        policy = mu.pdf_to_name(mu.pdf_dict_gets(membership, "P"))
        if policy == "AllOn":
            return False not in states
        if policy == "AnyOff":
            return False in states
        if policy == "AllOff":
            return True not in states
        return True in states

    @_once_per_object
    def _group_states(self, groups) -> set[bool]:
        """묶음의 /OCGs(레이어 하나나 배열)에 있는 상태들 — 레이어가 아닌 것은 뺀다."""
        mu = self._mu
        items = [groups]
        if mu.pdf_is_array(groups):
            items = (mu.pdf_array_get(groups, i) for i in range(mu.pdf_array_len(groups)))
        return {self._layer_shown(item) for item in items} - {None}

    def _expression_shown(self, expression) -> bool | None:
        """표시 조건식의 값 — 잘못된 식이면 None.

        식은 다른 객체의 식을 가리켜 얼마든지 깊어지고 같은 식을 거듭 쓴다. 재귀하지 않고, 가리키는
        식부터 하나씩 셈해 번호로 기억한다."""
        mu = self._mu
        pending: list[int] = []
        shown = self._term_shown(expression, pending)
        if not pending:
            return shown
        entered = set()
        while pending:
            num = pending.pop()
            if num in self._expressions:
                continue
            missing: list[int] = []
            target = mu.pdf_resolve_indirect(mu.pdf_new_indirect(self._pdoc, num, 0))
            shown = self._term_shown(target, missing)
            if missing and num not in entered:
                entered.add(num)
                pending += [num, *missing]
            else:  # 두 번째에도 모르는 식이 있으면 서로를 가리키는 식이다 — 값이 없다
                self._expressions[num] = shown
        return self._term_shown(expression, [])

    def _term_shown(self, term, missing: list[int], depth: int = 0) -> bool | None:
        """조건식의 항(레이어나 [/And|/Or|/Not 항 …])의 값 — 잘못된 항이 섞였으면 None.

        다른 객체에 든 식은 기억한 값을 쓰고, 아직 모르면 번호를 missing에 적는다."""
        mu = self._mu
        shown = self._layer_shown(term)
        if shown is not None:
            return shown
        num = mu.pdf_to_num(term)
        if num:
            if num not in self._expressions:
                missing.append(num)
            return self._expressions.get(num)
        count = mu.pdf_array_len(term)  # 배열이 아니면 0
        if count < 2 or depth > _MAX_DEPTH:
            return None
        values = {
            self._term_shown(mu.pdf_array_get(term, i), missing, depth + 1)
            for i in range(1, count)
        }
        operator = mu.pdf_to_name(mu.pdf_array_get(term, 0))
        if None in values:
            return None
        if operator == "And":
            return False not in values
        if operator == "Or":
            return True in values
        if operator == "Not" and count == 2:
            return True not in values
        return None


def settle_layers(fitz, doc) -> None:
    """doc(메모리의 사본)의 레이어를 기본 상태로 굳힌다 — 가려진 것이 없으면 그대로 둔다."""
    mu = fitz.mupdf
    pdoc = mu.pdf_document_from_fz_document(doc.this)
    if not mu.pdf_is_dict(_layer_settings(mu, pdoc)):
        return
    found = []
    for num in range(1, mu.pdf_xref_len(pdoc)):
        try:
            obj = mu.pdf_load_object(pdoc, num)
        except Exception:  # noqa: BLE001 — 빈·깨진 xref 항목
            continue
        if mu.pdf_is_indirect(obj):  # 참조만 든 객체 — 가리키는 객체는 제 차례에 고친다
            continue
        found += [obj] if _type_of(mu, obj) == "OCG" else _memberships(mu, obj, 0)
    states = LayerStates(mu, pdoc)
    layers = [(layer, states.hidden(layer)) for layer in found]
    if not any(hidden for _layer, hidden in layers):
        return
    off = doc.get_new_xref()
    doc.update_object(off, f"<</Type/OCG/Name({_HIDDEN_NAME})/{_HIDDEN_KEY} true>>")
    # 상태를 모두 정한 뒤에 고친다 — 묶음의 상태는 레이어의 상태로 계산한다
    for layer, hidden in layers:
        # 맨 앞의 키부터 지운다 — MuPDF는 지울 키를 사전의 처음부터 찾는다
        while mu.pdf_dict_len(layer):
            mu.pdf_dict_del(layer, mu.pdf_dict_get_key(layer, 0))
        # 레이어가 없는 묶음은 늘 보인다
        mu.pdf_dict_puts(layer, "Type", mu.pdf_new_name("OCMD"))
        if hidden:
            mu.pdf_dict_puts(layer, "OCGs", mu.pdf_new_indirect(pdoc, off, 0))


def declare_hidden_layers(fitz, dual) -> None:
    """두 면에서 옮겨 온 꺼진 레이어를 대조 문서의 설정에 적는다 — 레이어 창에는 싣지 않는다."""
    mu = fitz.mupdf
    pdoc = mu.pdf_document_from_fz_document(dual.this)
    hidden = []
    for num in range(1, mu.pdf_xref_len(pdoc)):
        obj = mu.pdf_load_object(pdoc, num)
        if _type_of(mu, obj) == "OCG" and mu.pdf_to_bool(mu.pdf_dict_gets(obj, _HIDDEN_KEY)):
            hidden.append(num)
            mu.pdf_dict_dels(obj, _HIDDEN_KEY)
            # 이름을 달리해 저장이 두 면의 것을 하나로 합치지 않게 한다
            mu.pdf_dict_puts(obj, "Name", mu.pdf_new_text_string(f"{_HIDDEN_NAME} {len(hidden)}"))
    if hidden:
        refs = " ".join(f"{num} 0 R" for num in hidden)
        dual.xref_set_key(
            dual.pdf_catalog(), "OCProperties", f"<</OCGs[{refs}]/D<</OFF[{refs}]/Order[]>>>>")


def _layer_settings(mu, pdoc):
    """카탈로그의 레이어 설정(/OCProperties) — 없으면 null."""
    return mu.pdf_dict_gets(mu.pdf_dict_gets(mu.pdf_trailer(pdoc), "Root"), "OCProperties")


def _type_of(mu, obj) -> str:
    """사전의 /Type — 사전이 아니거나 없으면 빈 문자열."""
    return mu.pdf_to_name(mu.pdf_dict_gets(obj, "Type")) if mu.pdf_is_dict(obj) else ""


def _names(mu, value) -> list[str]:
    """이름 하나나 이름 배열 — 둘 다 아니면 빈 목록."""
    if mu.pdf_is_array(value):
        return [mu.pdf_to_name(mu.pdf_array_get(value, i)) for i in range(mu.pdf_array_len(value))]
    return [mu.pdf_to_name(value)] if mu.pdf_is_name(value) else []


def _memberships(mu, obj, depth: int) -> list:
    """객체 하나와 그 안의 직접(인라인) 사전·배열에 든 레이어 묶음(/OCMD)."""
    if depth > _MAX_DEPTH:
        return []
    if _type_of(mu, obj) == "OCMD":
        return [obj]
    if mu.pdf_is_dict(obj):
        children = [mu.pdf_dict_get_val(obj, i) for i in range(mu.pdf_dict_len(obj))]
    elif mu.pdf_is_array(obj):
        children = [mu.pdf_array_get(obj, i) for i in range(mu.pdf_array_len(obj))]
    else:
        return []
    found = []
    for child in children:
        if not mu.pdf_is_indirect(child) and (mu.pdf_is_dict(child) or mu.pdf_is_array(child)):
            found += _memberships(mu, child, depth + 1)
    return found

