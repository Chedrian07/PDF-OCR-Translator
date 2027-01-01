"""Bounded inference scheduler and replayable execution snapshots."""

import asyncio
import base64
import json
import time
from fastapi import Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..api import _abuse_guard, _client_key
from ..llm import LlmError
from . import analysis, policy
from .analysis import Analysis
from .db import check_version, digest, document, encode, key, one
from .records import insert, Record
from .router import router, D, listing
from .sources import evidence, refresh, prepare, save_evidence

ACTIVE = ("queued", "running", "verifying")
R = "/runs/{rid}"


def fetch(db, rid):
    run = one(db, "SELECT * FROM runs WHERE run_id=?", (rid,))
    doc = document(db, run["document_id"])
    return doc, run


def public(db, doc, run):
    params = json.loads(run["params"])
    data = {
        k: run[k]
        for k in (
            "run_id",
            "document_id",
            "revision_id",
            "state",
            "kind",
            "parent_run_id",
            "version",
            "error",
            "created",
        )
    }
    data.update(
        {
            k: params[k]
            for k in (
                "question",
                "provider",
                "model",
                "scope",
                "thread_id",
                "result_id",
                "trigger",
            )
        }
    )
    data["progress"] = json.loads(run["progress"])
    data["events_url"] = "/api/research/v1/runs/" + run["run_id"] + "/events"
    if run["result"]:
        result = json.loads(run["result"])
        result["evidence"] = [evidence(db, doc, e) for e in result["evidence_ids"]]
        data.update(
            result=result, coverage=result["coverage"], cache_hit=result["cache_hit"]
        )
    return data


def current(db, rid):
    doc, run = fetch(db, rid)
    if run["state"] not in ACTIVE or any(
        run[k] != doc[k] for k in ("epoch", "revision_id", "policy_version")
    ):
        raise HTTPException(409, "실행 조건이 변경되었습니다")
    return doc, run


def advance(st, rid, state, **progress):
    with st.library.connect(True) as db:
        current(db, rid)
        db.execute(
            "UPDATE runs SET state=?,progress=?,version=version+1 WHERE run_id=?",
            (state, encode(progress), rid),
        )


class Scheduler:
    """One inference slot per owner. Recheck foreground demand at every checkpoint."""

    def __init__(self, st):
        self.st = st
        self.tasks = {}
        self.manual = set()
        self.slot = asyncio.Lock()

    def start(self, rid, body):
        if body.trigger == "manual":
            self.manual.add(rid)
        task = asyncio.create_task(self.execute(rid, body))
        self.tasks[rid] = task
        task.add_done_callback(lambda _: self.finished(rid))

    def finished(self, rid):
        self.tasks.pop(rid, None)
        self.manual.discard(rid)

    async def stop(self):
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def infer(self, rid, body, context, prompt, image, dependencies):
        st = self.st
        foreground = rid in self.manual
        while not foreground and (
            self.manual or st.worker.current_job_id or st.store.queue_positions()
        ):
            await asyncio.sleep(0.25)
        fingerprint = digest(
            [
                1,
                body.provider,
                body.model,
                body.kind,
                prompt,
                context,
                image,
                dependencies,
            ]
        )
        async with self.slot:
            with st.library.connect() as db:
                doc, run = current(db, rid)
                did = doc["document_id"]
                cached = db.execute(
                    "SELECT response FROM cache WHERE document_id=? AND fingerprint=?",
                    (did, fingerprint),
                ).fetchone()
                if cached:
                    return cached[0], True
            check = policy.guard(
                st.library,
                did,
                policy.remote_provider(body.provider),
                run["policy_version"],
                run["epoch"],
            )
            guard = _abuse_guard(st, "qa")
            if not guard.acquire():
                raise HTTPException(429, "모델이 사용 중입니다")
            try:
                with policy.sending(check, image):
                    reply = await st.llm_router.ask(
                        question=prompt,
                        context=context,
                        provider=body.provider,
                        model=body.model,
                        reasoning_effort="default",
                        reasoning_summary="none",
                        thinking=False,
                    )
            finally:
                guard.release()
            raw = reply.content.strip()
            if not raw:
                raise ValueError("empty response")
            with st.library.connect(True) as db:
                current(db, rid)
                db.execute(
                    "INSERT OR IGNORE INTO cache VALUES(?,?,?)", (did, fingerprint, raw)
                )
            return raw, False

    async def execute(self, rid, body):
        try:
            await self.analyze(rid, body)
            return
        except asyncio.CancelledError:
            state, message = (
                "interrupted",
                "실행이 중단되었습니다. 과금 여부를 확인한 뒤 재개하세요.",
            )
        except HTTPException as exc:
            state, message = "failed", str(exc.detail)
        except LlmError:
            state, message = (
                "failed",
                "모델 호출에 실패했습니다. 연결과 지원 기능 및 사용 한도를 확인하세요.",
            )
        except Exception:
            state, message = (
                "failed",
                "응답 또는 저장 상태를 확인할 수 없습니다. 다시 시도하기 전에 과금 여부를 확인하세요.",
            )
        with self.st.library.connect(True) as db:
            db.execute(
                """UPDATE runs SET state=?,error=?,version=version+1 WHERE run_id=? AND
                      state IN ('queued','running','verifying')""",
                (state, message, rid),
            )

    async def analyze(self, rid, body):
        st = self.st
        with st.library.connect() as db:
            doc, run = current(db, rid)
        did = doc["document_id"]
        job = st.store.get(doc["job_id"])
        with st.library.connect() as db:
            pages, history, coverage = analysis.inputs(db, doc, body, job.failed_pages)
        selection = (
            await asyncio.to_thread(prepare, st, doc, body.selection)
            if body.selection
            else None
        )
        cap = policy.capabilities(body.provider, body.model)
        image = None
        if selection and selection[1]:
            if not cap["vision"]:
                raise HTTPException(422, "이미지 지원을 확인한 모델을 선택하세요")
            if len(selection[1]) > (cap["max_image_bytes"] or 8 * 1024 * 1024):
                raise HTTPException(413, "이미지 영역을 줄이세요")
            image = base64.b64encode(selection[1]).decode()
        prompt = analysis.instructions(body, history)
        limit = cap["max_input_tokens"] or 8192
        if cap["context_tokens"]:
            limit = min(
                limit, cap["context_tokens"] - (cap["max_output_tokens"] or 2048)
            )
        budget = limit - analysis.size(prompt) - 256 - (2048 if image else 0)
        parts = analysis.chunks(pages, budget)
        deps = [body.scope.mode, body.scope.pages, cap, body.result_id]
        if body.selection:
            deps.append(body.selection.model_dump())
        answers = []
        hits = []
        for i, part in enumerate(parts):
            advance(
                st, rid, "running", completed=i, total=len(parts), coverage=coverage
            )
            raw, hit = await self.infer(rid, body, part, prompt, image, deps)
            answers.append(raw)
            hits.append(hit)
        # Hierarchical reduction keeps the original physical citations in each summary.
        level = 0
        while len(answers) > 1:
            level += 1
            advance(
                st, rid, "running", completed=len(parts), total=len(parts), merge=level
            )
            groups = []
            for text in answers:
                if groups and analysis.size(groups[-1] + "\n" + text) <= budget:
                    groups[-1] += "\n" + text
                else:
                    groups.append(text)
            if len(groups) >= len(answers):
                raise HTTPException(
                    413,
                    "통합 결과가 입력 예산을 초과했습니다. 더 큰 모델을 선택하세요.",
                )
            answers = []
            for group in groups:
                raw, hit = await self.infer(
                    rid,
                    body,
                    group,
                    prompt
                    + "\nMerge these partial results and preserve physical page numbers and exact quotes.",
                    None,
                    deps,
                )
                answers.append(raw)
                hits.append(hit)
        advance(st, rid, "verifying", completed=len(parts), total=len(parts))
        raw = answers[0]
        items = []
        if body.kind == "quiz":
            items = analysis.quiz(raw, pages, body.count)
            rows, refs = [], []
        else:
            rows, refs = analysis.claims(raw, pages, body.revision_id)
        await asyncio.to_thread(refresh, st, did)
        with st.library.connect(True) as db:
            latest, _ = current(db, rid)
            if body.selection and body.selection.lang == "ko":
                check_version(
                    latest["translation_run_id"], body.selection.translation_run_id
                )
            ids = [save_evidence(db, did, ev) for ev in refs]
            if selection:
                ids.insert(0, save_evidence(db, did, *selection))
            if items:
                db.execute("INSERT INTO quizzes VALUES(?,?)", (rid, encode(items)))
            if body.kind == "highlight":
                for claim in rows:
                    if (
                        claim["category"] in ("목적", "방법", "결과", "한계")
                        and claim["evidence_ids"]
                    ):
                        quote = evidence(db, latest, claim["evidence_ids"][0])["quote"]
                        insert(
                            db,
                            latest,
                            Record(
                                kind="automatic",
                                body_md=quote,
                                category=claim["category"],
                            ),
                            claim["evidence_ids"],
                        )
            result = dict(
                result_id=rid,
                kind=body.kind,
                claims=rows,
                evidence_ids=ids,
                answer="\n\n".join(row["text"] for row in rows),
                coverage=coverage,
                cache_hit=all(hits),
                image_used=bool(image),
                parts=len(parts),
                quiz_count=len(items),
            )
            state = (
                "partial"
                if coverage["missing_pages"] or (items and len(items) < body.count)
                else "succeeded"
            )
            db.execute(
                "UPDATE runs SET state=?,version=version+1,result=? WHERE run_id=?",
                (state, encode(result), rid),
            )


async def submit(request, did, body, token, parent=None):
    st = request.app.state
    fingerprint = digest([body.model_dump(), parent])

    def previous(db):
        row = db.execute(
            "SELECT * FROM runs WHERE document_id=? AND request_key=?", (did, token)
        ).fetchone()
        if row:
            doc = document(db, did)
            check_version(row["digest"], fingerprint)
            return JSONResponse(
                public(db, doc, row), status_code=200 if row["result"] else 202
            )

    with st.library.connect() as db:
        replay = previous(db)
        if replay:
            return replay
    doc = await asyncio.to_thread(refresh, st, did)
    check_version(doc["revision_id"], body.revision_id)
    check_version(doc["policy_version"], body.policy_version)
    remote = policy.remote_provider(body.provider)
    policy.guard(st.library, did, remote, body.policy_version)()
    if body.kind == "chat" and not body.question:
        raise HTTPException(422, "질문을 입력하세요")
    if body.kind == "verify" and body.trigger != "manual":
        raise HTTPException(422, "심층 검증은 직접 요청하세요")
    if (
        body.selection
        and body.selection.bbox
        and not policy.capabilities(body.provider, body.model)["vision"]
    ):
        raise HTTPException(422, "이미지를 지원하는 모델이 필요합니다")
    _abuse_guard(st, "qa").check_rate(
        (f"qa:job:{doc['job_id']}", f"qa:ip:{_client_key(request)}")
    )
    catalog = await st.llm_router.providers()
    if not any(
        p["id"] == body.provider and body.model in p["models"] and p["available"]
        for p in catalog["providers"]
    ):
        raise HTTPException(422, "현재 사용할 수 없는 모델입니다")
    rid = key("run")
    with st.library.connect(True) as db:
        replay = previous(db)
        if replay:
            return replay
        if len(st.research.tasks) >= 32:
            raise HTTPException(429, "분석 대기열이 가득 찼습니다")
        current_doc = document(db, did)
        check_version(current_doc["epoch"], doc["epoch"])
        check_version(current_doc["revision_id"], doc["revision_id"])
        analysis.inputs(db, doc, body, [])
        params = body.model_dump(exclude={"preferences"})
        params["preferences_hash"] = digest(body.preferences)
        db.execute(
            """INSERT INTO runs(run_id,document_id,revision_id,policy_version,epoch,kind,state,
         request_key,digest,params,parent_run_id,created) VALUES(?,?,?,?,?,?,'queued',?,?,?,?,?)""",
            (
                rid,
                did,
                body.revision_id,
                body.policy_version,
                doc["epoch"],
                body.kind,
                token,
                fingerprint,
                encode(params),
                parent,
                time.time(),
            ),
        )
        response = public(db, doc, fetch(db, rid)[1])
    st.research.start(rid, body)
    return JSONResponse(response, status_code=202)


@router.post(D + "/runs")
async def start(
    request: Request,
    did: str,
    body: Analysis,
    idempotency_key: str = Header(min_length=1, max_length=128),
):
    return await submit(request, did, body, idempotency_key)


@router.get(R)
def snapshot(request: Request, rid: str):
    with request.app.state.library.connect() as db:
        return public(db, *fetch(db, rid))


@router.get(R + "/events")
async def events(
    request: Request, rid: str, last_event_id: int = Header(0)
) -> StreamingResponse:
    snapshot(request, rid)

    async def stream():
        cursor = last_event_id
        while not request.app.state.shutdown.requested:
            try:
                data = await asyncio.to_thread(snapshot, request, rid)
            except HTTPException:
                return
            terminal = data["state"] not in ACTIVE
            if cursor != data["version"]:
                cursor = data["version"]
                event = "result" if terminal else "progress"
                payload = {k: data[k] for k in ("run_id", "state", "progress")}
                yield f"id: {cursor}\nevent: {event}\ndata: {encode(payload)}\n\n"
            if terminal:
                return
            await asyncio.sleep(0.5)

    return StreamingResponse(
        stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
    )


@router.post(R + "/cancel")
async def cancel(request: Request, rid: str):
    st = request.app.state
    with st.library.connect(True) as db:
        doc, row = fetch(db, rid)
        if row["state"] in ACTIVE:
            db.execute(
                "UPDATE runs SET state='canceled',version=version+1 WHERE run_id=?",
                (rid,),
            )
            task = st.research.tasks.get(rid)
            if task:
                task.cancel()
    return snapshot(request, rid)


@router.post(R + "/resume")
async def resume(
    request: Request,
    rid: str,
    body: Analysis,
    idempotency_key: str = Header(min_length=1, max_length=128),
):
    with request.app.state.library.connect() as db:
        doc, row = fetch(db, rid)
        params = json.loads(row["params"])
        if (
            row["state"] not in ("partial", "failed", "interrupted", "canceled")
            or row["revision_id"] != doc["revision_id"]
        ):
            raise HTTPException(409, "이 실행은 재개할 수 없습니다")
        check_version(params.pop("preferences_hash"), digest(body.preferences))
        if params != json.loads(body.model_dump_json(exclude={"preferences"})):
            raise HTTPException(409, "입력 조건이 달라졌습니다. 새 분석을 시작하세요.")
    return await submit(request, doc["document_id"], body, idempotency_key, rid)


@router.get(D + "/results")
def history(
    request: Request, did: str, cursor: int = 0, kind: str = "", thread_id: str = ""
):
    with request.app.state.library.connect() as db:
        doc = document(db, did)
        rows = [
            r
            for r in db.execute(
                "SELECT * FROM runs WHERE document_id=? ORDER BY created DESC", (did,)
            )
            if (not kind or r["kind"] == kind)
            and (not thread_id or json.loads(r["params"])["thread_id"] == thread_id)
        ]
        page = listing(rows, cursor)
        page["items"] = [public(db, doc, r) for r in page["items"]]
        return page


@router.get(D + "/results/{rid}")
def result(request: Request, did: str, rid: str):
    data = snapshot(request, rid)
    if data["document_id"] != did:
        raise HTTPException(404)
    return data
