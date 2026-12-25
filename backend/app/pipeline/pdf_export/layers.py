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
# 직접(인라인) 객체를 따라 내려가는 깊이와 표시 조건식(/VE)의 깊이·항 수 상한
_MAX_DEPTH = 32
_MAX_TERMS = 1000


def layer_hidden(mu, pdoc, layer) -> bool:
    """/OC의 값(레이어나 레이어 묶음)이 화면에서 기본으로 가려지는가 — 정할 수 없으면 보이는 것이다.

    묶음(/OCMD)의 /P와 /VE는 여기서 계산한다. MuPDF는 /VE를 보지 않고, 꺼진 레이어 하나의
    /AllOn을 보인다고, 켜진 것이 섞인 /AnyOff를 가려진다고 답한다."""
    try:
        if _type_of(mu, layer) == "OCMD":
            return not _membership_shown(mu, pdoc, layer)
        return bool(mu.pdf_is_ocg_hidden(pdoc, mu.PdfResourceStack(), "View", layer))
    except Exception as error:  # noqa: BLE001 — 손상된 레이어(MuPDF 예외 타입이 다양함)
        if pdf_worker.out_of_memory(error):
            raise
        return False


def settle_layers(fitz, doc) -> None:
    """doc(메모리의 사본)의 레이어를 기본 상태로 굳힌다 — 가려진 것이 없으면 그대로 둔다."""
    mu = fitz.mupdf
    pdoc = mu.pdf_document_from_fz_document(doc.this)
    catalog = mu.pdf_dict_gets(mu.pdf_trailer(pdoc), "Root")
    if not mu.pdf_is_dict(mu.pdf_dict_gets(catalog, "OCProperties")):
        return
    layers = []
    for num in range(1, mu.pdf_xref_len(pdoc)):
        try:
            obj = mu.pdf_load_object(pdoc, num)
        except Exception:  # noqa: BLE001 — 빈·깨진 xref 항목
            continue
        if _type_of(mu, obj) == "OCG":  # 레이어의 상태는 객체 번호로 찾는다
            layers.append((obj, layer_hidden(mu, pdoc, mu.pdf_new_indirect(pdoc, num, 0))))
        else:
            layers += [(found, layer_hidden(mu, pdoc, found)) for found in _memberships(mu, obj, 0)]
    if not any(hidden for _layer, hidden in layers):
        return
    off = doc.get_new_xref()
    doc.update_object(off, f"<</Type/OCG/Name({_HIDDEN_NAME})>>")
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
        if _type_of(mu, obj) == "OCG" and mu.pdf_to_text_string(
            mu.pdf_dict_gets(obj, "Name")
        ) == _HIDDEN_NAME:
            hidden.append(num)
            # 이름을 달리해 저장이 두 면의 것을 하나로 합치지 않게 한다
            mu.pdf_dict_puts(obj, "Name", mu.pdf_new_text_string(f"{_HIDDEN_NAME} {len(hidden)}"))
    if hidden:
        refs = " ".join(f"{num} 0 R" for num in hidden)
        dual.xref_set_key(
            dual.pdf_catalog(), "OCProperties", f"<</OCGs[{refs}]/D<</OFF[{refs}]/Order[]>>>>")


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


def _membership_shown(mu, pdoc, membership) -> bool:
    expression = mu.pdf_dict_gets(membership, "VE")
    if mu.pdf_is_array(expression):  # /OCGs·/P보다 우선한다
        return _expression_shown(mu, pdoc, expression, 0, [])
    groups = mu.pdf_dict_gets(membership, "OCGs")
    items = [groups]
    if mu.pdf_is_array(groups):
        items = [mu.pdf_array_get(groups, i) for i in range(mu.pdf_array_len(groups))]
    states = [not layer_hidden(mu, pdoc, item) for item in items if _type_of(mu, item) == "OCG"]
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


def _expression_shown(mu, pdoc, term, depth: int, seen: list) -> bool:
    """표시 조건식 [/And|/Or|/Not 항 …]의 값 — 항은 레이어나 조건식이다. 잘못된 식은 ValueError."""
    seen.append(None)
    if depth > _MAX_DEPTH or len(seen) > _MAX_TERMS:
        raise ValueError("표시 조건식이 너무 큽니다")
    if _type_of(mu, term) == "OCG":
        return not layer_hidden(mu, pdoc, term)
    if not mu.pdf_is_array(term) or mu.pdf_array_len(term) < 2:
        raise ValueError("표시 조건식의 항이 아닙니다")
    operator = mu.pdf_to_name(mu.pdf_array_get(term, 0))
    values = [
        _expression_shown(mu, pdoc, mu.pdf_array_get(term, i), depth + 1, seen)
        for i in range(1, mu.pdf_array_len(term))
    ]
    if operator == "And":
        return all(values)
    if operator == "Or":
        return any(values)
    if operator == "Not" and len(values) == 1:
        return not values[0]
    raise ValueError("알 수 없는 표시 조건식입니다")
