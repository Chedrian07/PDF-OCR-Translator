"""Bounded inference scheduler and replayable execution snapshots."""

import asyncio
import base64
import json
import time
from fastapi import Header, HTTPException, Request, Query
from pydantic import BaseModel, Field
from fastapi.responses import JSONResponse, StreamingResponse

from ..api import _abuse_guard, _client_key, _require_sse_room, _SSE_BUSY_RETRY
from ..jobs import SubscriberLimitError
from ..llm import LlmError
from . import analysis, charts, policy, segments, verification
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
    if (
        run["state"] in ("failed", "partial", "interrupted", "canceled")
        and run["revision_id"] == doc["revision_id"]
        and run["policy_version"] == doc["policy_version"]
    ):
        # The browser must resupply matching personalization, never disclose its hash or history.
        data["resume_input"] = {
            name: params[name]
            for name in Analysis.model_fields
            if name in params and name != "preferences"
        }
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
    if run["kind"] == "verify":
        tr = json.loads(run["params"]).get("review_translation")
        if tr:
            check_version(doc["translation_run_id"], tr)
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
        self.flights = {}
        self.slot = asyncio.Lock()

    def start(self, rid, body, doc):
        if body.trigger == "manual":
            self.manual.add(rid)
        task = asyncio.create_task(self.execute(rid, body))
        self.tasks[rid] = task
        self.st.library.activity.track(doc, task)
        task.add_done_callback(lambda _: self.finished(rid))

    def finished(self, rid):
        self.tasks.pop(rid, None)
        self.manual.discard(rid)

    async def stop(self):
        tasks = [*self.tasks.values(), *(entry[0] for entry in self.flights.values())]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def infer(self, rid, body, context, prompt, image, dependencies, pages):
        with self.st.library.connect() as db:
            doc, _ = current(db, rid)
        fingerprint = digest(
            [
                3,
                body.provider,
                body.model,
                body.kind,
                prompt,
                context.text,
                context.sources,
                context.quotes,
                image,
                dependencies,
            ]
        )
        flight_key = (doc["document_id"], doc["epoch"], doc["revision_id"], fingerprint)
        if flight_key not in self.flights:
            subscribers = {rid}
            task = asyncio.create_task(
                self.compute(
                    subscribers, doc, body, context, prompt, image, pages, fingerprint
                )
            )
            self.flights[flight_key] = task, subscribers
        task, subscribers = self.flights[flight_key]
        subscribers.add(rid)
        try:
            raw, hit = await asyncio.shield(task)
            return raw, hit, fingerprint
        finally:
            subscribers.discard(rid)
            if not subscribers:
                self.flights.pop(flight_key, None)
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    async def compute(
        self, subscribers, doc, body, context, prompt, image, pages, fingerprint
    ):
        st = self.st
        did = doc["document_id"]

        def check_subscribers(db):
            for rid in subscribers:
                try:
                    current(db, rid)
                    return
                except HTTPException:
                    continue
            raise HTTPException(409, "더 이상 진행 중인 요청이 없습니다")

        while not self.manual.intersection(subscribers) and (
            self.manual or st.worker.current_job_id or st.store.queue_positions()
        ):
            await asyncio.sleep(0.25)
            with st.library.connect() as db:
                check_subscribers(db)
        async with self.slot:
            latest = await asyncio.to_thread(refresh, st, did)
            body.check_translation(latest)
            with st.library.connect() as db:
                check_subscribers(db)
                cached = db.execute(
                    "SELECT response FROM cache WHERE document_id=? AND fingerprint=?",
                    (did, fingerprint),
                ).fetchone()
                if cached:
                    return cached[0], True
            check = policy.pinned(
                st.library, doc, policy.remote_provider(body.provider)
            )
            guard = _abuse_guard(st, "qa")
            if not guard.acquire():
                raise HTTPException(429, "모델이 사용 중입니다")
            try:
                with policy.sending(check, image):
                    reply = await st.llm_router.ask(
                        question=prompt,
                        context=context.text,
                        provider=body.provider,
                        model=body.model,
                        reasoning_effort="default",
                        reasoning_summary="none",
                        thinking=False,
                    )
            finally:
                guard.release()
            raw = reply.content.strip()
            # Never checkpoint malformed responses or an unusable answer key.
            if body.kind == "quiz":
                analysis.quiz(raw, pages, body.count, context)
            else:
                analysis.claims(raw, pages, body.revision_id, context)
            with st.library.connect(True) as db:
                check_subscribers(db)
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
        if job is None:
            raise HTTPException(404, "원본 작업을 찾을 수 없습니다")
        with st.library.connect() as db:
            current(db, rid)
            pages, history, coverage = analysis.inputs(
                db, doc, body, job.failed_pages, json.loads(run["params"])
            )
            prior = history[0] if body.kind == "verify" else None
            original = verification.original_crop(db, doc, prior) if prior else None
        selections = [
            await asyncio.to_thread(prepare, st, doc, excerpt)
            for excerpt in body.excerpts
        ]
        crop = original if prior else selections[0][1] if body.selection else None
        cap = policy.capabilities(body.provider, body.model)
        image = None
        if crop:
            if not cap["vision"]:
                raise HTTPException(422, "이미지 지원을 확인한 모델을 선택하세요")
            if len(crop) > (cap["max_image_bytes"] or 8 * 1024 * 1024):
                raise HTTPException(413, "이미지 영역을 줄이세요")
            image = base64.b64encode(crop).decode()
        prompt = analysis.instructions(body, history)
        limit = cap["max_input_tokens"] or 8192
        if cap["context_tokens"]:
            limit = min(
                limit, cap["context_tokens"] - (cap["max_output_tokens"] or 2048)
            )
        budget = limit - analysis.size(prompt) - 256 - (2048 if image else 0)
        parts = await asyncio.to_thread(segments.windows, pages, budget)
        deps = [body.scope.mode, sorted(set(body.scope.pages)), cap, body.result_id]
        if prior and prior["translation_run_id"]:
            deps.append(prior["translation_run_id"])
        deps.extend(s.model_dump() for s in body.excerpts)
        answers = []
        readings = []
        hits = []
        for i, part in enumerate(parts):
            advance(
                st, rid, "running", completed=i, total=len(parts), coverage=coverage
            )
            raw, hit, fingerprint = await self.infer(
                rid, body, part, prompt, image, deps, pages
            )
            if image and body.kind in ("chat", "explain"):
                reading = charts.observation(analysis.parse(raw).get("chart"))
                if reading:
                    readings.append(reading)
            answers.append((raw, part, fingerprint))
            hits.append(hit)
        # Hierarchical reduction keeps the original physical citations in each summary.
        level = 0
        while len(answers) > 1:
            level += 1
            advance(
                st, rid, "running", completed=len(parts), total=len(parts), merge=level
            )
            groups = []
            merge_budget = budget - 96
            for answer in answers:
                raw, source, _ = answer
                merged = analysis.merge_input(raw, source, pages, body.kind)
                if analysis.size(merged.text) > merge_budget:
                    raise HTTPException(413, "구간 응답이 통합 예산을 초과했습니다")
                if (
                    groups
                    and analysis.size(groups[-1][0].text + "\n" + merged.text)
                    <= merge_budget
                ):
                    group, children = groups[-1]
                    group.extend(merged)
                    children.append(answer)
                else:
                    groups.append((merged, [answer]))
            if len(groups) >= len(answers):
                raise HTTPException(
                    413,
                    "통합 결과가 입력 예산을 초과했습니다. 더 큰 모델을 선택하세요.",
                )
            answers = []
            for group, children in groups:
                if len(children) == 1:
                    answers.extend(children)
                    continue
                raw, hit, fingerprint = await self.infer(
                    rid,
                    body,
                    group,
                    prompt
                    + "\nMerge these partial results and preserve physical page numbers and exact quotes.",
                    None,
                    [*deps, [child[2] for child in children]],
                    pages,
                )
                answers.append((raw, group, fingerprint))
                hits.append(hit)
        advance(st, rid, "verifying", completed=len(parts), total=len(parts))
        raw, source, _ = answers[0]
        items = []
        if body.kind == "quiz":
            items = analysis.quiz(raw, pages, body.count, source)
            rows, refs = [], []
        else:
            rows, refs = analysis.claims(raw, pages, body.revision_id, source)
        await asyncio.to_thread(refresh, st, did)
        with st.library.connect(True) as db:
            latest, _ = current(db, rid)
            body.check_translation(latest)
            if prior and prior["translation_run_id"]:
                check_version(latest["translation_run_id"], prior["translation_run_id"])
            for ref in refs:
                page = one(
                    db,
                    "SELECT regions FROM pages WHERE document_id=? AND page=? AND lang='orig'",
                    (did, ref["page"]),
                )
                matches = [
                    b
                    for b in json.loads(page["regions"])
                    if ref["quote"] in analysis.normalize(b["text"])
                ]
                if len(matches) == 1 and ref["location"] == "exact":
                    ref.update(block_id=matches[0]["block_id"], bbox=matches[0]["bbox"])
            ids = [save_evidence(db, did, ev) for ev in refs]
            if selections:
                ids[:0] = [save_evidence(db, did, *entry) for entry in selections]
            if image:
                if prior:
                    ids.insert(0, prior["image_id"])
                for row in rows:
                    row["evidence_ids"].append(ids[0])
                    if len(row["evidence_ids"]) == 1:
                        row["value_check"] = "needs_review"
                        row["issues"] = ["visual"]
            if items:
                db.execute("INSERT INTO quizzes VALUES(?,?)", (rid, encode(items)))
            if body.kind == "highlight":
                for claim in rows:
                    if (
                        claim["category"] in ("목적", "방법", "결과", "한계")
                        and claim["evidence_ids"]
                    ):
                        source = evidence(db, latest, claim["evidence_ids"][0])
                        quote = source["quote"]
                        if not quote:
                            continue
                        mark_key = digest(
                            [
                                "automatic",
                                body.revision_id,
                                source["page"],
                                quote,
                                claim["category"],
                            ]
                        )
                        if db.execute(
                            "SELECT 1 FROM records WHERE document_id=? AND import_key=?",
                            (did, mark_key),
                        ).fetchone():
                            continue
                        insert(
                            db,
                            latest,
                            Record(
                                kind="automatic",
                                body_md=quote,
                                category=claim["category"],
                            ),
                            claim["evidence_ids"],
                            import_key=mark_key,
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
                chart=charts.reconcile(readings),
                parts=len(parts),
                part_coverage=[
                    dict(index=i + 1, pages=list(part.quotes), cache_hit=hits[i])
                    for i, part in enumerate(parts)
                ],
                merge_steps=len(hits) - len(parts),
                quiz_count=len(items),
                suggestions=analysis.suggestions(raw) if body.kind == "chat" else [],
                comparison=verification.comparison(prior, rows) if prior else None,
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
    if remote and body.trigger == "local":
        raise HTTPException(403, "로컬 사전 분석에 외부 모델을 사용할 수 없습니다")
    policy.guard(st.library, did, remote, body.policy_version)()
    if body.kind == "chat" and not body.question:
        raise HTTPException(422, "질문을 입력하세요")
    if body.kind == "verify":
        if body.trigger != "manual":
            raise HTTPException(422, "심층 검증은 직접 요청하세요")
        with st.library.connect() as db:
            _, prior = verification.prior_answer(db, doc, body)
        if (
            prior["image_id"]
            and not policy.capabilities(body.provider, body.model)["vision"]
        ):
            raise HTTPException(
                422, "원답의 이미지를 검증하려면 이미지 지원 모델을 선택하세요"
            )
    elif body.result_id is not None:
        raise HTTPException(422, "원답은 심층 검증에서만 지정할 수 있습니다")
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
    job = st.store.get(doc["job_id"])
    if job is None:
        raise HTTPException(404, "원본 작업을 찾을 수 없습니다")
    with st.library.connect(True) as db:
        replay = previous(db)
        if replay:
            return replay
        if len(st.research.tasks) >= 32:
            raise HTTPException(429, "분석 대기열이 가득 찼습니다")
        current_doc = document(db, did)
        check_version(current_doc["epoch"], doc["epoch"])
        check_version(current_doc["revision_id"], doc["revision_id"])
        params = body.model_dump(exclude={"preferences"})
        pinned = None
        if parent and body.kind != "verify":
            prior = one(
                db,
                "SELECT params FROM runs WHERE run_id=? AND document_id=?",
                (parent, did),
            )
            pinned = json.loads(prior["params"])
        _, history, coverage = analysis.inputs(db, doc, body, job.failed_pages, pinned)
        if body.kind != "verify":
            params["history"] = history
            if body.scope.mode == "auto":
                params["auto_pages"] = (
                    coverage["used_pages"] + coverage["missing_pages"]
                )
        elif history[0]["translation_run_id"]:
            params["review_translation"] = history[0]["translation_run_id"]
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
    st.research.start(rid, body, doc)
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
    def read(cursor):
        with request.app.state.library.connect() as db:
            _, run = fetch(db, rid)
            entries = db.execute(
                "SELECT version,state,progress FROM run_events WHERE run_id=? AND version>? ORDER BY version LIMIT 64",
                (rid, cursor),
            ).fetchall()
            return entries, run["state"] not in ACTIVE

    initial = await asyncio.to_thread(read, last_event_id)

    broker = request.app.state.broker
    channel = "research:" + rid
    _require_sse_room(broker, channel)

    async def stream():
        try:
            slot = broker.subscribe(channel)
        except SubscriberLimitError:
            yield _SSE_BUSY_RETRY
            return
        try:
            async for message in replay():
                yield message
        finally:
            broker.unsubscribe(channel, slot)

    async def replay():
        cursor = last_event_id
        entries, terminal = initial
        while not request.app.state.shutdown.requested:
            for entry in entries:
                cursor = entry["version"]
                event = "progress" if entry["state"] in ACTIVE else "result"
                payload = dict(
                    run_id=rid,
                    state=entry["state"],
                    progress=json.loads(entry["progress"]),
                )
                yield f"id: {cursor}\nevent: {event}\ndata: {encode(payload)}\n\n"
            if len(entries) < 64:
                if terminal:
                    return
                await asyncio.sleep(0.5)
            try:
                entries, terminal = await asyncio.to_thread(read, cursor)
            except HTTPException:
                return

    return StreamingResponse(
        stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
    )


@router.post(R + "/cancel")
async def cancel(request: Request, rid: str, if_match: str | None = Header(None)):
    st = request.app.state
    with st.library.connect(True) as db:
        doc, row = fetch(db, rid)
        if row["state"] in ACTIVE:
            if if_match is not None:
                check_version(row["version"], if_match)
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
    if_match: str | None = Header(None),
):
    with request.app.state.library.connect() as db:
        doc, row = fetch(db, rid)
        params = json.loads(row["params"])
        if if_match is not None:
            check_version(row["version"], if_match)
        if (
            row["state"] not in ("partial", "failed", "interrupted", "canceled")
            or row["revision_id"] != doc["revision_id"]
        ):
            raise HTTPException(409, "이 실행은 재개할 수 없습니다")
        params.pop("history", None)
        params.pop("auto_pages", None)
        params.pop("review_translation", None)
        params.setdefault("selections", [])
        check_version(params.pop("preferences_hash"), digest(body.preferences))
        if params != json.loads(body.model_dump_json(exclude={"preferences"})):
            raise HTTPException(409, "입력 조건이 달라졌습니다. 새 분석을 시작하세요.")
    return await submit(request, doc["document_id"], body, idempotency_key, rid)


class ThreadTitle(BaseModel):
    title: str = Field(min_length=1, max_length=120)


@router.post(D + "/threads", status_code=201)
def new_thread(request: Request, did: str, body: ThreadTitle):
    with request.app.state.library.connect(True) as db:
        document(db, did)
        tid = key("thread")
        db.execute(
            "INSERT INTO threads VALUES(?,?,?,?)", (tid, did, body.title, time.time())
        )
        return {"thread_id": tid, "title": body.title}


@router.get(D + "/threads")
def threads(request: Request, did: str, cursor: int = Query(0, ge=0)):
    with request.app.state.library.connect() as db:
        document(db, did)
        rows = [dict(thread_id="main", title="기본 대화")]
        rows.extend(
            dict(r)
            for r in db.execute(
                "SELECT thread_id,title FROM threads WHERE document_id=? ORDER BY created DESC,thread_id",
                (did,),
            )
        )
        return listing(rows, cursor)


@router.get(D + "/threads/{thread_id}/messages")
def messages(request: Request, did: str, thread_id: str, cursor: int = Query(0, ge=0)):
    return history(request, did, cursor, "chat", thread_id)


@router.get(D + "/results")
def history(
    request: Request,
    did: str,
    cursor: int = Query(0, ge=0),
    kind: str = "",
    thread_id: str = "",
):
    with request.app.state.library.connect() as db:
        doc = document(db, did)
        if thread_id and thread_id != "main":
            one(
                db,
                "SELECT thread_id FROM threads WHERE document_id=? AND thread_id=?",
                (did, thread_id),
            )
        rows = db.execute(
            """SELECT * FROM runs WHERE document_id=? AND (?='' OR kind=?)
            AND (?='' OR json_extract(params,'$.thread_id')=?)
            ORDER BY created DESC,run_id LIMIT 31 OFFSET ?""",
            (did, kind, kind, thread_id, thread_id, cursor),
        ).fetchall()
        return {
            "items": [public(db, doc, r) for r in rows[:30]],
            "next_cursor": cursor + 30 if len(rows) > 30 else None,
        }


@router.get(D + "/results/{rid}")
def result(request: Request, did: str, rid: str):
    data = snapshot(request, rid)
    if data["document_id"] != did:
        raise HTTPException(404)
    return data
