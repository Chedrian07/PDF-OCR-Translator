"""Durable research library. Open only while holding the jobs directory lock."""

import hashlib
import json
import sqlite3
import time
import uuid
from contextlib import closing, contextmanager
from pathlib import Path

from fastapi import HTTPException

from .activity import Activity

RETENTION = 30 * 86400

_SCHEMA = """
CREATE TABLE documents(
 document_id TEXT PRIMARY KEY, job_id TEXT UNIQUE NOT NULL, title TEXT NOT NULL,
 workflow TEXT NOT NULL, favorite INTEGER DEFAULT 0, version INTEGER DEFAULT 1,
 state TEXT DEFAULT 'active', purge_after REAL, updated REAL NOT NULL,
 external_allowed INTEGER NOT NULL DEFAULT 1, policy_version INTEGER DEFAULT 1,
 epoch INTEGER DEFAULT 0, revision_id TEXT, translation_run_id TEXT, page_count INTEGER DEFAULT 0,
 stamp TEXT, metadata TEXT DEFAULT '{}', position TEXT DEFAULT '{"version":0}',
 relations TEXT DEFAULT '{"status":"unqueried"}'
);
CREATE INDEX recent ON documents(state,updated);
CREATE TABLE labels(
 id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, normalized TEXT NOT NULL,
 parent TEXT REFERENCES labels, version INTEGER DEFAULT 1, UNIQUE(kind,normalized)
);
CREATE TABLE membership(
 document_id TEXT REFERENCES documents ON DELETE CASCADE, label TEXT REFERENCES labels ON DELETE CASCADE,
 PRIMARY KEY(document_id,label)
);
CREATE TABLE revisions(
 document_id TEXT REFERENCES documents ON DELETE CASCADE, revision_id TEXT, page_count INTEGER,
 PRIMARY KEY(document_id, revision_id)
);
CREATE TABLE pages(
 document_id TEXT REFERENCES documents ON DELETE CASCADE, page INTEGER, lang TEXT,
 body TEXT NOT NULL, regions TEXT DEFAULT '[]', PRIMARY KEY(document_id,lang,page)
);
CREATE VIRTUAL TABLE page_fts USING fts5(body, tokenize='unicode61');
CREATE TRIGGER index_page AFTER INSERT ON pages BEGIN
 INSERT INTO page_fts(rowid,body) VALUES(new.rowid,new.body);
END;
CREATE TRIGGER drop_page AFTER DELETE ON pages BEGIN
 DELETE FROM page_fts WHERE rowid=old.rowid;
END;
CREATE TABLE evidence(
 evidence_id TEXT PRIMARY KEY, document_id TEXT REFERENCES documents ON DELETE CASCADE,
 revision_id TEXT, data TEXT NOT NULL, image BLOB
);
CREATE TABLE records(
 record_id TEXT PRIMARY KEY, document_id TEXT REFERENCES documents ON DELETE CASCADE,
 kind TEXT, body_md TEXT, evidence_ids TEXT, category TEXT, version INTEGER DEFAULT 1,
 updated REAL, import_key TEXT, UNIQUE(document_id,import_key)
);
CREATE TABLE runs(
 run_id TEXT PRIMARY KEY, document_id TEXT REFERENCES documents ON DELETE CASCADE,
 revision_id TEXT, policy_version INTEGER, epoch INTEGER, kind TEXT, state TEXT,
 request_key TEXT NOT NULL, digest TEXT, params TEXT, parent_run_id TEXT,
 version INTEGER DEFAULT 1, progress TEXT DEFAULT '{}', result TEXT, error TEXT,
 created REAL, UNIQUE(document_id,request_key)
);
CREATE INDEX history ON runs(document_id,created);
CREATE TABLE cache(
 document_id TEXT REFERENCES documents ON DELETE CASCADE, fingerprint TEXT, response TEXT,
 PRIMARY KEY(document_id,fingerprint)
);
CREATE TABLE quizzes(
 run_id TEXT PRIMARY KEY REFERENCES runs ON DELETE CASCADE, items TEXT
);
CREATE TABLE attempts(
 attempt_id TEXT PRIMARY KEY, run_id TEXT REFERENCES quizzes ON DELETE CASCADE,
 answers TEXT DEFAULT '{}'
);
CREATE TABLE purge_journal(job_id TEXT PRIMARY KEY, stage TEXT, updated REAL);
PRAGMA user_version=1;
"""


_EXECUTION_SCHEMA = """
CREATE TABLE threads(
 thread_id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents ON DELETE CASCADE,
 title TEXT NOT NULL, created REAL NOT NULL
);
CREATE TABLE run_events(
 run_id TEXT NOT NULL REFERENCES runs ON DELETE CASCADE, version INTEGER NOT NULL,
 state TEXT NOT NULL, progress TEXT NOT NULL, PRIMARY KEY(run_id,version)
);
INSERT INTO run_events SELECT run_id,version,state,progress FROM runs;
CREATE TRIGGER run_start AFTER INSERT ON runs BEGIN
 INSERT INTO run_events VALUES(new.run_id,new.version,new.state,new.progress);
END;
CREATE TRIGGER run_progress AFTER UPDATE OF version ON runs BEGIN
 INSERT INTO run_events VALUES(new.run_id,new.version,new.state,new.progress);
END;
CREATE INDEX record_history ON records(document_id,updated);
CREATE INDEX expiry ON documents(state,purge_after);
PRAGMA user_version=2;
"""


# Only untouched defaults change. A later explicit block, including one made
# during upload on a v3 installation, must survive every restart and restore.
_TRANSFER_DEFAULT = """
UPDATE documents SET external_allowed=1, policy_version=policy_version+1, epoch=epoch+1
 WHERE external_allowed=0 AND policy_version=1 AND state IN ('active', 'trashed');
PRAGMA user_version=3;
"""


def key(prefix):
    return f"{prefix}_{uuid.uuid4().hex}"


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def one(db, sql, args=()):
    row = db.execute(sql, args).fetchone()
    if row is None:
        raise HTTPException(404, "자료를 찾을 수 없습니다")
    return dict(row)


def document(db, did):
    return one(
        db, "SELECT * FROM documents WHERE document_id=? AND state='active'", (did,)
    )


def check_version(actual, supplied):
    if str(actual) != str(supplied).strip('"'):
        raise HTTPException(409, "다른 화면에서 변경되었습니다. 최신본을 확인하세요.")


def interrupt(db, did):
    db.execute(
        """UPDATE runs SET state='interrupted',version=version+1
                  WHERE document_id=? AND state IN ('queued','running','verifying')""",
        (did,),
    )


class Library:
    def __init__(self, jobs: Path):
        self.activity = Activity()
        root = jobs.absolute() / ".library"
        if root.is_symlink():
            raise OSError("연구 저장소 링크를 사용할 수 없습니다")
        existing = root.exists()
        marker = root.parent / ".library-initialized"
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = root / "library.sqlite3"
        if self.path.is_symlink() or (
            not self.path.exists() and (existing or marker.exists())
        ):
            raise OSError("연구 DB 복구가 필요합니다")
        fresh = not self.path.exists()
        with closing(sqlite3.connect(self.path)) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if not fresh and version not in (1, 2, 3):
                raise OSError("지원되지 않는 연구 DB 버전입니다")
            db.execute("PRAGMA journal_mode=WAL")
            if version < 3:
                schema = _SCHEMA if fresh else ""
                if version < 2:
                    schema += _EXECUTION_SCHEMA
                db.executescript(
                    "BEGIN IMMEDIATE;\n" + schema + _TRANSFER_DEFAULT + "COMMIT;"
                )
            if (
                db.execute("PRAGMA quick_check").fetchone()[0] != "ok"
                or db.execute("PRAGMA foreign_key_check").fetchone()
            ):
                raise OSError("연구 DB 무결성 검사 실패")
            db.execute(
                "UPDATE runs SET state='interrupted',version=version+1 WHERE state IN ('queued','running','verifying')"
            )
            db.commit()
        if not marker.exists():
            marker.touch(mode=0o600)

    @contextmanager
    def connect(self, write=False):
        with closing(
            sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=3)
        ) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db

    def register(self, job):
        try:
            with self.connect(True) as db:
                journal = db.execute(
                    "SELECT stage FROM purge_journal WHERE job_id=?", (job.id,)
                ).fetchone()
                if journal and journal[0] != "purging":
                    # A partial restore cannot resurrect a previously deleted directory.
                    db.execute(
                        "UPDATE documents SET state='recovery_required' WHERE job_id=?",
                        (job.id,),
                    )
                    return False
                if journal:
                    row = db.execute(
                        "SELECT document_id FROM documents WHERE job_id=? AND state='purging'",
                        (job.id,),
                    ).fetchone()
                    if not row:
                        db.execute(
                            "UPDATE purge_journal SET stage='recovery_required' WHERE job_id=?",
                            (job.id,),
                        )
                        db.execute(
                            "UPDATE documents SET state='recovery_required' WHERE job_id=?",
                            (job.id,),
                        )
                        return False
                    job.document_id = row[0]
                    return False
                db.execute(
                    """INSERT INTO documents(document_id,job_id,title,workflow,updated,external_allowed)
                    VALUES(?,?,?,?,?,?) ON CONFLICT(job_id) DO NOTHING""",
                    (
                        key("doc"),
                        job.id,
                        job.filename,
                        job.workflow,
                        job.dir.stat().st_mtime,
                        job.initial_external_allowed,
                    ),
                )
                row = one(
                    db,
                    "SELECT document_id,state FROM documents WHERE job_id=?",
                    (job.id,),
                )
                job.document_id = row["document_id"]
                return row["state"] == "active"
        except sqlite3.Error as exc:
            raise OSError("연구 문서 등록 실패") from exc

    def transition(self, job, restore, version=None):
        with self.connect(True) as db:
            row = one(db, "SELECT * FROM documents WHERE job_id=?", (job.id,))
            now = time.time()
            if restore and (
                row["state"] in ("purging", "recovery_required")
                or row["purge_after"] is not None
                and now >= row["purge_after"]
            ):
                raise HTTPException(410, "복원 기한이 지났습니다")
            if row["state"] != ("trashed" if restore else "active"):
                raise HTTPException(409, "문서 상태가 변경되었습니다")
            if version is not None:
                check_version(row["version"], version)
            db.execute(
                """UPDATE documents SET state=?,purge_after=?,updated=?,version=version+1,
                       epoch=epoch+1 WHERE job_id=?""",
                (
                    "active" if restore else "trashed",
                    None if restore else now + RETENTION,
                    now,
                    job.id,
                ),
            )
            interrupt(db, row["document_id"])
        self.activity.interrupt(row["document_id"], row["epoch"])

    def reconcile(self, known):
        """Never expose orphaned research rows after legacy recovery or quarantine."""
        with self.connect(True) as db:
            for row in db.execute("SELECT job_id,state FROM documents"):
                if row["job_id"] not in known and row["state"] in ("active", "trashed"):
                    db.execute(
                        "UPDATE documents SET state='recovery_required' WHERE job_id=?",
                        (row["job_id"],),
                    )

    def expired(self):
        with self.connect(True) as db:
            now = time.time()
            db.execute(
                "UPDATE documents SET state='purging' WHERE state='trashed' AND purge_after<=?",
                (now,),
            )
            db.execute(
                """INSERT OR IGNORE INTO purge_journal
                         SELECT job_id,'purging',? FROM documents WHERE state='purging'""",
                (now,),
            )
            return [
                r[0]
                for r in db.execute(
                    "SELECT job_id FROM purge_journal WHERE stage='purging'"
                )
            ]

    def finish_purge(self, jid, uncertain=False):
        with self.connect(True) as db:
            if uncertain:
                db.execute(
                    "UPDATE documents SET state='recovery_required' WHERE job_id=?",
                    (jid,),
                )
            else:
                db.execute(
                    "DELETE FROM documents WHERE job_id=? AND state='purging'", (jid,)
                )
            db.execute(
                "UPDATE purge_journal SET stage=?,updated=? WHERE job_id=?",
                ("recovery_required" if uncertain else "deleted", time.time(), jid),
            )
