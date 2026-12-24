"""원문 ZIP 서비스의 저장·호환·완전성 계약."""
import errno
import io
import json
import os
import re
import zipfile
from pathlib import Path

import pytest

from app.jobs import JobStore
from app.pipeline import artifacts
from conftest import wait_done


def upload(client, sample_pdf, **data):
    return client.post('/api/jobs', files={'file': ('paper.pdf', sample_pdf, 'application/pdf')}, data=data)


def test_workflow_persists_and_defaults(client, sample_pdf):
    jid = upload(client, sample_pdf, workflow='markdown_zip').json()['job_id']
    body = wait_done(client, jid)
    assert body['workflow'] == 'markdown_zip'
    assert body['result']['original_archive_url'].endswith('/archive?scope=original')
    listing = client.get('/api/jobs').json()['jobs']
    assert next(j for j in listing if j['job_id'] == jid)['workflow'] == 'markdown_zip'
    job = client.app.state.store.get(jid)
    restored = JobStore(job.dir.parent)
    restored.load_existing()
    assert restored.get(jid).workflow == 'markdown_zip'
    meta = artifacts.meta(job.dir)
    old = json.loads(meta.read_text())
    del old['workflow']
    meta.write_text(json.dumps(old))
    restored.load_existing()
    assert restored.get(jid).workflow == 'reader'
    legacy_jid = upload(client, sample_pdf).json()['job_id']
    assert wait_done(client, legacy_jid)['workflow'] == 'reader'
    assert upload(client, sample_pdf, workflow='unknown').status_code == 400


def test_original_archive_contents_and_independent_cache(client, sample_pdf):
    jid = upload(client, sample_pdf, workflow='markdown_zip').json()['job_id']
    done = wait_done(client, jid)
    job = client.app.state.store.get(jid)
    url = done['result']['original_archive_url']
    response = client.get(url)
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        names = set(zf.namelist())
        assert {f'pages/page_{i:04d}.png' for i in range(1, 4)} <= names
        assert 'result.md' in names
        assert 'images/p0001_0.jpg' in names
        assert 'meta.json' not in names and 'images/boxes.json' not in names
        assert all(n == 'result.md' or n.startswith(('images/', 'pages/')) for n in names)
        refs = re.findall(r'!\[[^\]]*\]\((images/[^)]+)\)', zf.read('result.md').decode())
        assert refs and all(ref in names for ref in refs)
    cache = artifacts.archive(job.dir, 'original')
    stamp = cache.stat().st_mtime_ns
    (job.dir / 'result.ko.md').write_text('번역')
    assert client.get(url).content == response.content
    assert cache.stat().st_mtime_ns == stamp
    with zipfile.ZipFile(io.BytesIO(client.get(f'/api/jobs/{jid}/archive').content)) as zf:
        assert 'result.ko.md' in zf.namelist()
        assert 'pages/page_0001.png' not in zf.namelist()
    events = client.get(f'/api/jobs/{jid}/events').text
    assert 'original_archive_url' in events
    assert client.get(f'/api/jobs/{jid}/archive?scope=invalid').status_code == 400


@pytest.mark.parametrize('missing', ['result.md', 'pages/page_0002.png', 'images/p0001_0.jpg'])
def test_original_archive_refuses_missing_artifacts_even_when_cached(client, sample_pdf, missing):
    jid = upload(client, sample_pdf).json()['job_id']
    wait_done(client, jid)
    url = f'/api/jobs/{jid}/archive?scope=original'
    assert client.get(url).status_code == 200
    job = client.app.state.store.get(jid)
    (job.dir / missing).unlink()
    assert client.get(url).status_code == 409


def test_original_archive_missing_during_build_is_not_cached(client, sample_pdf, monkeypatch):
    jid = upload(client, sample_pdf).json()['job_id']
    wait_done(client, jid)
    job = client.app.state.store.get(jid)
    real_write = zipfile.ZipFile.write

    def remove_page(zf, filename, arcname=None, *args, **kwargs):
        if arcname == 'pages/page_0002.png':
            filename.unlink()
        return real_write(zf, filename, arcname, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, 'write', remove_page)
    assert client.get(f'/api/jobs/{jid}/archive?scope=original').status_code == 409
    assert not artifacts.archive(job.dir, 'original').exists()
    assert not list(job.dir.glob('.archive.original.*.tmp'))


def test_original_archive_concurrent_requests(client, sample_pdf):
    from concurrent.futures import ThreadPoolExecutor

    jid = upload(client, sample_pdf).json()['job_id']
    wait_done(client, jid)
    url = f'/api/jobs/{jid}/archive?scope=original'
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda _: client.get(url), range(3)))
    for response in results:
        assert response.status_code == 200
        with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
            assert zf.testzip() is None
            assert 'pages/page_0003.png' in zf.namelist()
    job = client.app.state.store.get(jid)
    assert not list(job.dir.glob('.archive.original.*.tmp'))


@pytest.mark.parametrize("mode", ["multi", "per_page"])
def test_invalid_duplicate_and_multibox_figures_match_zip(client, sample_pdf, mode, monkeypatch):
    from app.engine.postprocess import save_results_multi, save_results_single
    from PIL import Image

    image = Image.new("RGB", (200, 200), "white")
    figure = "<BLOCK>figure[100,100,300,400]<FORK>"
    raw = ("<BLOCK>text[1,1,50,50]<FORK>Caption\n"
           "<BLOCK>figure[10,10,10,100]<FORK>\n" + figure + "\n" + figure +
           "\n<BLOCK>figure[[0,0,100,100],[200,200,300,300]]<FORK>")
    engine = client.app.state.engine
    monkeypatch.setattr(engine, "run_single", lambda path, out, *_: save_results_single(raw, image, out))
    monkeypatch.setattr(engine, "run_multi", lambda paths, out, *_: save_results_multi(
        ("<PAGE>" + raw) * len(paths), [image] * len(paths), out,
    ))
    jid = upload(client, sample_pdf, mode=mode).json()["job_id"]
    done = wait_done(client, jid)
    assert done["status"] == "done" and any("그림" in w for w in done["warnings"])
    for scope in ("all", "original"):
        result = client.get(f"/api/jobs/{jid}/archive?scope={scope}")
        assert result.status_code == 200
        with zipfile.ZipFile(io.BytesIO(result.content)) as archive:
            refs = re.findall(r"!\[\]\((images/p0001_\d+\.jpg)\)", archive.read("result.md").decode())
            assert refs == [f"images/p0001_{i}.jpg" for i in range(1, 5)]
            assert set(refs) <= set(archive.namelist())


@pytest.mark.parametrize("mode", ["per_page", "multi"])
def test_empty_output_on_ink_is_visible(client, sample_pdf, mode, monkeypatch):
    engine = client.app.state.engine
    monkeypatch.setattr(engine, "run_single", lambda *args: "")
    monkeypatch.setattr(engine, "run_multi", lambda paths, *args: "<PAGE>" * len(paths))
    jid = upload(client, sample_pdf, mode=mode).json()["job_id"]
    assert any("비어" in item for item in wait_done(client, jid)["warnings"])


@pytest.mark.parametrize("missing", ["result.md", "images/p0001_0.jpg", "translated-figure"])
def test_all_archive_rejects_missing_files(client, sample_pdf, missing):
    jid = upload(client, sample_pdf).json()["job_id"]
    wait_done(client, jid)
    job = client.app.state.store.get(jid)
    assert client.get(f"/api/jobs/{jid}/archive").status_code == 200
    if missing == "translated-figure":
        (job.dir / "result.ko.md").write_text("![그림][a]\n\n[a]: ./images/lost.jpg")
    else:
        (job.dir / missing).unlink()
    assert client.get(f"/api/jobs/{jid}/archive").status_code == 409


@pytest.mark.parametrize("scope", ["original", "all"])
def test_zip_and_html_share_table_math_and_page_parsing(client, sample_pdf, scope):
    from app.pipeline.page_index import write_index

    jid = upload(client, sample_pdf).json()["job_id"]
    wait_done(client, jid)
    job = client.app.state.store.get(jid)
    url = f"/api/jobs/{jid}"
    path = job.dir / "result.md"
    job.page_separator = "\n\n[page]\n\n"

    def replace_pages(pages):
        path.write_text(job.page_separator.join(pages))
        write_index(path, pages, job.page_separator)

    table = "<table><tr><td>value</td></tr></table>\n"
    example = "![figure](images/missing.jpg)"
    replace_pages([table + example, "other text", "end"])
    assert "/files/images/missing.jpg" in client.get(url + "/html").text
    assert client.get(url + "/archive?scope=" + scope).status_code == 409
    replace_pages(["```\n" + example, example, "end"])
    assert "/files/images/missing.jpg" in client.get(url + "/html").text
    assert client.get(url + "/archive?scope=" + scope).status_code == 409
    replace_pages([r"\( " + example + r" \)", "```\n" + example + "\n```", "end"])
    assert "/files/images/missing.jpg" not in client.get(url + "/html").text
    assert client.get(url + "/archive?scope=" + scope).status_code == 200


@pytest.mark.parametrize('scope', ['all', 'original'])
@pytest.mark.parametrize('error, said', [(errno.ENOSPC, '공간이 부족해'), (errno.EIO, '저장 장치 오류')])
def test_archive_that_cannot_be_written_says_why(client, sample_pdf, monkeypatch, scope, error, said):
    jid = upload(client, sample_pdf).json()['job_id']
    wait_done(client, jid)
    url = f'/api/jobs/{jid}/archive?scope={scope}'
    root = client.app.state.store.get(jid).dir

    def fail(self, path, name):
        raise OSError(error, os.strerror(error))

    with monkeypatch.context() as patch:
        patch.setattr(zipfile.ZipFile, 'write', fail)
        response = client.get(url)
    assert response.status_code == 507 and said in response.json()['detail']
    assert not list(root.glob('.archive*')) and not artifacts.archive(root, scope).exists()
    assert client.get(url).status_code == 200


@pytest.mark.skipif(not Path('/dev/full').exists(), reason='/dev/full이 없는 시스템')
def test_archive_on_a_device_that_is_really_full(client, sample_pdf, monkeypatch):
    jid = upload(client, sample_pdf).json()['job_id']
    wait_done(client, jid)
    root = client.app.state.store.get(jid).dir

    def on_full_device(job_dir, scope='all'):
        tmp = job_dir / '.archive.full.tmp'
        tmp.symlink_to('/dev/full')
        return tmp

    monkeypatch.setattr(artifacts, 'archive_tmp', on_full_device)
    response = client.get(f'/api/jobs/{jid}/archive')
    assert response.status_code == 507 and '공간이 부족해' in response.json()['detail']
    assert not (root / '.archive.full.tmp').is_symlink()
