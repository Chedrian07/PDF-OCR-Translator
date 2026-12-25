"""대조 PDF의 두 면을 레이어(선택적 콘텐츠)의 기본 상태 그대로 옮긴다.

show_pdf_page는 쪽 내용과 리소스만 옮기고 문서의 레이어 설정(카탈로그 /OCProperties)은 두고 온다.
설정이 없으면 뷰어는 레이어를 모두 그려, 꺼진 초안 표시나 인쇄 전용 워터마크가 대조본에만 보였다.

설정을 그대로 옮기지 않는다 — 두 면의 레이어가 섞이고, 내용이 같은 레이어 사전은 저장이 하나로
합친다. 대신 옮기기 전의 사본에서 레이어마다 기본 상태를 정해, 가려진 것은 모두 꺼진 레이어 하나를
가리키게 하고(settle_layers) 새 문서에는 그것만 꺼 둔다(declare_hidden_layers). 쪽 내용의 연산자는
고치지 않는다 — 가려진 구간의 글꼴·위치 연산자는 그 뒤의 내용에도 듣는다.
"""

from __future__ import annotations

from .. import pdf_worker

_HIDDEN_NAME = "Hidden in the original"
_HIDDEN_KEY = "UOCRHidden"  # settle_layers가 만든 레이어의 표시 — 원본에 같은 이름의 레이어가 있을 수 있다
# 직접(인라인) 객체를 따라 내려가는 깊이와 표시 조건식(/VE)의 깊이 상한
_MAX_DEPTH = 32
# 문서 하나의 레이어를 정하는 데 드는 계산량 상한(묶음의 항 하나가 1, 1~2초쯤) — 넘는 것은 보이는
# 것으로 둔다. 묶음 2,000개가 레이어 2,000개의 목록을 함께 쓰는 0.3MB 파일에서 1분이 걸렸다.
_MAX_WORK = 1_000_000
# MuPDF는 레이어의 상태를 레이어 목록을 처음부터 훑어 찾는다 — 목록에서 이만큼이 묶음의 항 하나 값이다
_LISTED_PER_WORK = 500


class LayerStates:
    """한 문서의 레이어와 레이어 묶음이 화면에서 기본으로 가려지는지 정한다."""

    def __init__(self, mu, pdoc) -> None:
        self._mu, self._pdoc = mu, pdoc
        self._work = _MAX_WORK
        self._layers: dict[int, bool | None] = {}  # 객체 번호 → 보이는가(레이어가 아니면 None)
        self._memberships: dict[int, bool] = {}  # 객체 번호 → 보이는가
        listed = mu.pdf_dict_gets(_layer_settings(mu, pdoc), "OCGs")
        refs = [mu.pdf_array_get(listed, i) for i in range(mu.pdf_array_len(listed))]
        # MuPDF는 세대 번호까지 같은 참조만 같은 레이어로 본다
        self._listed = {mu.pdf_to_num(ref): ref for ref in refs}

    def hidden(self, layer) -> bool:
        """/OC의 값이 가려지는가 — 정할 수 없으면 보이는 것이다.

        묶음(/OCMD)의 /P와 /VE는 여기서 계산한다. MuPDF는 /VE를 보지 않고, 꺼진 레이어 하나의
        /AllOn을 보인다고, 켜진 것이 섞인 /AnyOff를 가려진다고 답한다."""
        num = self._mu.pdf_to_num(layer)
        if num in self._memberships:
            return not self._memberships[num]
        try:
            if _type_of(self._mu, layer) != "OCMD":
                return self._layer_shown(layer) is False
            shown = self._membership_shown(layer)
        except Exception as error:  # noqa: BLE001 — 손상된 레이어(MuPDF 예외 타입이 다양함)
            if pdf_worker.out_of_memory(error):
                raise
            shown = True
        if num:
            self._memberships[num] = shown
        return not shown

    def hidden_number(self, num: int) -> bool:
        """번호가 num인 레이어 객체가 가려지는가."""
        return self.hidden(self._listed.get(num) or self._mu.pdf_new_indirect(self._pdoc, num, 0))

    def _spend(self, work: int) -> None:
        if work > self._work:
            raise ValueError("레이어가 너무 많습니다")
        self._work -= work

    def _layer_shown(self, item) -> bool | None:
        """레이어가 보이는가 — 레이어가 아니면 None."""
        mu = self._mu
        num = mu.pdf_to_num(item)
        if num in self._layers:
            return self._layers[num]
        shown = None
        if _type_of(mu, item) == "OCG":
            self._spend(1 + len(self._listed) // _LISTED_PER_WORK)
            shown = not mu.pdf_is_ocg_hidden(self._pdoc, mu.PdfResourceStack(), "View", item)
        if num:
            self._layers[num] = shown
        return shown

    def _membership_shown(self, membership) -> bool:
        mu = self._mu
        expression = mu.pdf_dict_gets(membership, "VE")
        if mu.pdf_is_array(expression):  # /OCGs·/P보다 우선한다
            return self._expression_shown(expression, 0)
        groups = mu.pdf_dict_gets(membership, "OCGs")
        items = [groups]
        if mu.pdf_is_array(groups):
            self._spend(mu.pdf_array_len(groups))
            items = [mu.pdf_array_get(groups, i) for i in range(mu.pdf_array_len(groups))]
        states = [state for state in map(self._layer_shown, items) if state is not None]
        if not states:
            return True
        policy = mu.pdf_to_name(mu.pdf_dict_gets(membership, "P"))
        if policy == "AllOn":
            return all(states)
        if policy == "AnyOff":
            return not all(states)
        if policy == "AllOff":
            return not any(states)
        return any(states)

    def _expression_shown(self, term, depth: int) -> bool:
        """표시 조건식 [/And|/Or|/Not 항 …]의 값 — 항은 레이어나 조건식이다. 잘못된 식은 ValueError."""
        mu = self._mu
        if depth > _MAX_DEPTH:
            raise ValueError("표시 조건식이 너무 깊습니다")
        shown = self._layer_shown(term)
        if shown is not None:
            return shown
        count = mu.pdf_array_len(term)  # 배열이 아니면 0
        if count < 2:
            raise ValueError("표시 조건식의 항이 아닙니다")
        self._spend(count)
        operator = mu.pdf_to_name(mu.pdf_array_get(term, 0))
        values = [
            self._expression_shown(mu.pdf_array_get(term, i), depth + 1) for i in range(1, count)
        ]
        if operator == "And":
            return all(values)
        if operator == "Or":
            return any(values)
        if operator == "Not" and len(values) == 1:
            return not values[0]
        raise ValueError("알 수 없는 표시 조건식입니다")


def layer_hidden(mu, pdoc, layer) -> bool:
    return LayerStates(mu, pdoc).hidden(layer)


def settle_layers(fitz, doc) -> None:
    """doc(메모리의 사본)의 레이어를 기본 상태로 굳힌다 — 가려진 것이 없으면 그대로 둔다."""
    mu = fitz.mupdf
    pdoc = mu.pdf_document_from_fz_document(doc.this)
    if not mu.pdf_is_dict(_layer_settings(mu, pdoc)):
        return
    states = LayerStates(mu, pdoc)
    layers, memberships = [], []
    for num in range(1, mu.pdf_xref_len(pdoc)):
        try:
            obj = mu.pdf_load_object(pdoc, num)
        except Exception:  # noqa: BLE001 — 빈·깨진 xref 항목
            continue
        if _type_of(mu, obj) == "OCG":  # 레이어의 상태는 객체 번호로 찾는다
            layers.append((obj, states.hidden_number(num)))
        else:
            memberships += _memberships(mu, obj, 0)
    layers += [(found, states.hidden(found)) for found in memberships]
    if not any(hidden for _layer, hidden in layers):
        return
    off = doc.get_new_xref()
    doc.update_object(off, f"<</Type/OCG/Name({_HIDDEN_NAME})/{_HIDDEN_KEY} true>>")
    # 상태를 모두 정한 뒤에 고친다 — 묶음의 상태는 레이어의 상태로 계산한다
    for layer, hidden in layers:
        for index in reversed(range(mu.pdf_dict_len(layer))):
            mu.pdf_dict_del(layer, mu.pdf_dict_get_key(layer, index))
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

