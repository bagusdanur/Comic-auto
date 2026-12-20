#!/usr/bin/env python3
"""Single-concurrency persistent worker for translator jobs."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import psutil
from PIL import Image

from brand_postprocess import apply_branding
from branding_coordinates import project_region
from queue_db import claim_next, connect, load_crops
from webp_archive import archive_webp


def available_ram_mb() -> int:
    return int(psutil.virtual_memory().available / 1024 / 1024)


def load_one_minute() -> float:
    return float(psutil.getloadavg()[0])


def retryable_page_failure(error: str, returncode: int) -> bool:
    """Failures caused by temporary machine/provider pressure should self-heal."""
    message = error.casefold()
    markers = (
        "resource_guard", "available ram", "timed out", "timeout",
        "connection", "bad gateway", "service unavailable", "too many requests",
        "http 429", "http 500", "http 502", "http 503", "http 504",
        "translation failed after", "retain '",
    )
    return returncode in (2, 3, 75) or any(marker in message for marker in markers)


def setting(database, key: str, default: str) -> str:
    row = database.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return row["value"] if row else default


def persist_results(database, job: dict, pipeline_dir: Path, output_path: Path, filename: str, final_status: str) -> None:
    ocr = json.loads((pipeline_dir / "ocr-result.json").read_text(encoding="utf-8"))
    translations = json.loads((pipeline_dir / "translations.json").read_text(encoding="utf-8"))
    typeset = json.loads((pipeline_dir / "typeset-report.json").read_text(encoding="utf-8"))
    typeset_status = {item["id"]: item for item in typeset["results"]}
    branding_path=pipeline_dir/'branding-report.json'
    branding=json.loads(branding_path.read_text()) if branding_path.exists() else {}
    image_id = str(uuid.uuid4())
    with Image.open(output_path) as final_image:
        final_width, final_height = final_image.size
    database.execute(
        "INSERT INTO images(id,job_id,filename,width,height,status,output_path,metadata_path,region_count) VALUES(?,?,?,?,?,?,?,?,?)",
        (image_id, job["id"], filename, final_width, final_height,
         final_status, str(output_path), str(pipeline_dir), len(translations["groups"])),
    )
    for group in translations["groups"]:
        item = typeset_status[group["id"]]
        if item.get('status')=='REMOVED_PROMO':continue
        projected=project_region(item,group['bbox'],branding)
        if projected is None:continue
        display_box,item=projected
        database.execute(
            "INSERT INTO regions(id,image_id,source_text,translation,bbox_json,status,metadata_json) VALUES(?,?,?,?,?,?,?)",
            (str(uuid.uuid4()), image_id, group["text"], group["translation"],
             json.dumps(display_box), item["status"], json.dumps(item)),
        )
    database.execute('UPDATE images SET region_count=(SELECT count(*) FROM regions WHERE image_id=?) WHERE id=?',(image_id,image_id))


def process_clean_only(database, job: dict, root: Path) -> None:
    """Mode "clean only": komik sudah diterjemahkan, hapus logo scanlator lalu
    tempel branding Ryukomik. Tidak ada OCR translasi maupun typeset."""
    job_root = Path(job["input_path"]).parent.parent
    options = job.get("options") or {}
    source_dir = job_root / "original"
    out_dir = job_root / "output" / "clean"
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = Path(job["output_path"])
    archive.parent.mkdir(parents=True, exist_ok=True)
    report = job_root / "output" / "clean-report.json"
    command = [sys.executable, str(root / "tools/branding/clean_marks.py"), str(source_dir),
               "--output", str(out_dir), "--report", str(report)]
    if options.get("erase_only"):
        command.append("--erase-only")
    if options.get("crop_only"):
        # Tanpa pembersihan: cukup salin halaman, potong, lalu tempel logo.
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        for image in sorted(source_dir.iterdir()):
            if image.suffix.casefold() in {".png", ".jpg", ".jpeg", ".webp", ".avif"}:
                shutil.copy2(image, out_dir / f"{image.stem}-clean.png")
    print("CLEAN_ONLY:", " ".join(command), flush=True)
    database.execute("UPDATE jobs SET stage='CLEANING',progress=0.05,updated_at=? WHERE id=?",
                     (time.time(), job["id"]))
    database.commit()
    result = subprocess.run(command, cwd=root, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"clean-only gagal: {result.stderr[-500:]}")
    pages = sorted(out_dir.glob("*-clean.png"))
    if not pages:
        raise RuntimeError("clean-only tidak menghasilkan halaman")
    # Branding Ryukomik juga otomatis untuk mode clean-only.
    from logo_stamp import stamp_logo
    crop_top = max(0, int(options.get("crop_top") or 0))
    crop_bottom = max(0, int(options.get("crop_bottom") or 0))
    for page in pages:
        cut_start = int(options.get("cut_start") or 0)
        cut_end = int(options.get("cut_end") or 0)
        if crop_top or crop_bottom or (cut_end > cut_start > 0):
            with Image.open(page) as opened:
                width, height = opened.size
                top = min(crop_top, max(0, height - 1))
                bottom = min(crop_bottom, max(0, height - top - 1))
                image = opened.convert("RGB")
                if cut_end > cut_start > 0:
                    # Buang pita di tengah (mis. banner vendor).
                    a = min(cut_start, height)
                    b = min(cut_end, height)
                    if b > a:
                        image = Image.fromarray(__import__("numpy").vstack([
                            __import__("numpy").array(image)[:a],
                            __import__("numpy").array(image)[b:],
                        ]))
                if bottom > 0 or top > 0:
                    image = image.crop((0, top, width, image.height - bottom))
                image.save(page, format="PNG")
        stamp_logo(page)
    archive_webp(pages, archive)
    database.execute("DELETE FROM images WHERE job_id=?", (job["id"],))
    for index, page in enumerate(pages):
        with Image.open(page) as opened:
            width, height = opened.size
        # Simpan sebelum/sesudah agar dashboard bisa menampilkan preview
        # "sebelum" seperti review biasa (tanpa menyimpan dua kali di output).
        metadata_dir = job_root / "metadata" / f"page-{index + 1:03d}"
        metadata_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(page, metadata_dir / "typeset.png")
        stem = page.name.replace("-clean.png", "")
        for candidate in (job_root / "original").glob(f"{stem}.*"):
            shutil.copy2(candidate, metadata_dir / "original.png")
            break
        shutil.copy2(page, metadata_dir / "cleaned.png")
        database.execute(
            "INSERT INTO images(id,job_id,filename,width,height,status,output_path,metadata_path,region_count)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (str(uuid.uuid4()), job["id"], page.name.replace("-clean", ""), width, height,
             "COMPLETED", str(page), str(metadata_dir), 0),
        )
    now = time.time()
    database.execute(
        "UPDATE jobs SET status='COMPLETED',stage='DONE',progress=1,review_count=0,error=NULL,"
        "updated_at=?,completed_at=?,heartbeat_at=NULL WHERE id=?",
        (now, now, job["id"]),
    )
    database.commit()


def process_job(database, job: dict, root: Path, *, resume: bool = False) -> None:
    if job["options"].get("clean_only"):
        # Tidak ada OCR/translasi: jangan buang RAM untuk service OCR.
        _process_job(database, job, root, resume=resume, ocr_service=None)
        return
    from resident_ocr import chapter_ocr
    files=job['options'].get('input_files') or [job['input_path']]
    enabled=len(files)>1 and os.getenv('TRANSLATOR_OCR_RESIDENT','1')=='1'
    with chapter_ocr(root,enabled) as service:
        return _process_job(database,job,root,resume=resume,ocr_service=service)


def _process_job(database, job: dict, root: Path, *, resume: bool = False, ocr_service=None) -> None:
    options = job["options"]
    if options.get("clean_only"):
        process_clean_only(database, job, root)
        return
    job_root = Path(job["input_path"]).parent.parent
    filenames = options.get("input_files") or [Path(job["input_path"]).name]
    original_names = options.get("original_names") or []
    input_paths=[job_root/'original'/name for name in filenames]
    from priority_seams import PRIORITY_SLUG,prepare_inputs
    if options.get('title_slug')==PRIORITY_SLUG and options.get('pipeline_engine')=='v5' and options.get('raw_input_mode') not in ('original','joined'):
        input_paths=prepare_inputs(input_paths,job_root/'prepared-seams-v1')
    from raw_join import TITLE_SLUG, prepare_inputs as join_inputs
    if options.get('title_slug') == TITLE_SLUG and options.get('pipeline_engine') == 'v5' and options.get('raw_input_mode') not in ('original','joined'):
        # Completed page caches retain their original coordinate system.
        if (job_root/'prepared-joined-v1/manifest.json').exists() or not resume or not any((job_root/'metadata').glob('page-*/pipeline-status.json')):
            input_paths=join_inputs(input_paths,job_root/'prepared-joined-v1')
            filenames=[p.name for p in input_paths]
    outputs: list[Path] = []
    review_count = 0
    if not resume:
        database.execute("DELETE FROM images WHERE job_id=?", (job["id"],))
    database.commit()
    for index, filename in enumerate(filenames):
        input_path = input_paths[index]
        batch = bool(options.get("batch"))
        output_path = job_root / "output" / f"{Path(filename).stem}.png" if batch else Path(job["output_path"])
        pipeline_dir = job_root / "metadata" / f"page-{index + 1:03d}"
        cached_pipeline=None
        if resume and (pipeline_dir/'pipeline-status.json').exists():
            saved=json.loads((pipeline_dir/'pipeline-status.json').read_text())
            if saved.get('status')=='COMPLETED' and Path(saved.get('input','')).resolve()==input_path.resolve():
                if all((pipeline_dir/name).exists() for name in ('typeset.png','typeset-report.json','translations.json','ocr-result.json')):
                    cached_pipeline=saved
        if resume:
            existing=database.execute('SELECT status,output_path FROM images WHERE job_id=? AND metadata_path=?',(job['id'],str(pipeline_dir))).fetchone()
            if existing:
                if cached_pipeline is None or existing['status']!='COMPLETED' or Path(existing['output_path'])!=output_path:
                    raise RuntimeError('Cannot safely resume inconsistent page: '+pipeline_dir.name)
                with Image.open(output_path) as image:image.verify()
                outputs.append(output_path)
                review_count+=len(cached_pipeline.get('review_ids',[]))
                print(pipeline_dir.name,'REUSED COMPLETED',flush=True)
                continue
        if cached_pipeline is not None:
            shutil.copy2(pipeline_dir/'typeset.png',output_path)
            print(pipeline_dir.name,'RESUME BRANDING',flush=True)
        command = [
            sys.executable, str(root / "translate.py"), str(input_path), str(output_path),
            "--pipeline-engine", options.get("pipeline_engine") or os.getenv("PIPELINE_ENGINE", "legacy"),
            "--provider", options.get("provider", "9router"),
            "--env-file", options.get("env_file", ".env.9router"),
            "--min-y", str(options.get("min_y", 0)), "--job-dir", str(pipeline_dir),
            "--memory", str(root / "data" / "memory" / f"{options.get('title_slug') or 'legacy'}.json"),
            "--chapter-context", str(job_root / "chapter-context.json"),
            "--chapter", str(options.get('chapter') or ''),
            "--quality-v2", options.get("quality_v2") or os.getenv("QUALITY_PIPELINE_V2", "on"),
            "--hybrid-mode", options.get("hybrid_mode") or os.getenv("HYBRID_PIPELINE", "off"),
            "--lama-model", options.get("lama_model") or os.getenv("LAMA_MODEL_PATH", "models/lama.onnx"),
            "--min-font-size", str(options.get("min_font_size", 22)),
            "--min-scale-ratio", str(options.get("min_scale_ratio", 0.52)),
            "--layout-engine", options.get("layout_engine") or os.getenv("TYPESET_LAYOUT_ENGINE", "legacy"),
        ]
        if options.get("glossary"):
            command += ["--glossary", options["glossary"]]
        # Isolate each page pipeline so dashboard Stop can terminate OCR and
        # every active cleanup/typeset child without leaving orphan processes.
        # Cached page already completed OCR/translation/render; retain the same
        # cancellation/result handling while resuming only its branding step.
        run_command=command if cached_pipeline is None else [sys.executable,'-c','pass']
        child_env = os.environ.copy()
        if batch and bool(options.get("branding_enabled", True)):
            # apply_branding replaces source scanlator marks cleanly in place;
            # disable translate.py's blind bottom-corner logo stamp so it never
            # overlaps speech bubbles or collides with raw logos before branding.
            child_env["LOGO_STAMP_ENABLED"] = "0"
        child_env.pop('TRANSLATOR_OCR_SOCKET',None)
        child_env.pop('TRANSLATOR_OCR_PID',None)
        child_env.pop('TRANSLATOR_OCR_OWNER_PID',None)
        if ocr_service:
            child_env['TRANSLATOR_OCR_SOCKET']=str(ocr_service[0])
            child_env['TRANSLATOR_OCR_PID']=str(ocr_service[1])
            child_env['TRANSLATOR_OCR_OWNER_PID']=str(os.getpid())
        configured_model = setting(database, "ninerouter_model", "").strip()
        configured_fallbacks = setting(database, "ninerouter_fallback_models", "").strip()
        if configured_model:
            child_env["NINEROUTER_MODEL"] = configured_model
        if configured_fallbacks:
            child_env["NINEROUTER_FALLBACK_MODELS"] = configured_fallbacks
        process = subprocess.Popen(run_command, cwd=root, start_new_session=True, env=child_env)
        cancelled = False
        while process.poll() is None:
            pipeline_status = pipeline_dir / "pipeline-status.json"
            stage = "PROCESSING"
            if pipeline_status.exists():
                try:
                    stage = json.loads(pipeline_status.read_text(encoding="utf-8")).get("stage", stage)
                except (OSError, json.JSONDecodeError):
                    pass
            now = time.time()
            progress = index / len(filenames)
            database.execute(
                "UPDATE jobs SET stage=?,progress=?,updated_at=?,heartbeat_at=? WHERE id=? AND status='PROCESSING'",
                (f"{stage} [{index + 1}/{len(filenames)}]", progress, now, now, job["id"]),
            )
            database.commit()
            current = database.execute("SELECT status FROM jobs WHERE id=?", (job["id"],)).fetchone()
            if current and current["status"] == "CANCELLED":
                cancelled = True
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=8)
                except ProcessLookupError:
                    pass
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                break
            time.sleep(2)
        # Cover a cancel request arriving after the child exited but before the
        # worker started collecting its result.
        current = database.execute("SELECT status FROM jobs WHERE id=?", (job["id"],)).fetchone()
        if current and current["status"] == "CANCELLED":
            cancelled = True
        now = time.time()
        if cancelled:
            database.execute(
                "UPDATE jobs SET status='CANCELLED',stage='CANCELLED',updated_at=?,completed_at=?,heartbeat_at=NULL "
                "WHERE id=?",
                (now, now, job["id"]),
            )
            database.commit()
            return
        if process.returncode != 0:
            error = f"Pipeline failed on {filename}"
            status_file = pipeline_dir / "pipeline-status.json"
            if status_file.exists():
                error = json.loads(status_file.read_text(encoding="utf-8")).get("error", error)
            previous = re.search(r"\[auto-retry (\d+)/3\]", str(job.get("error") or ""))
            retry_number = (int(previous.group(1)) + 1) if previous else 1
            if retry_number <= 3 and retryable_page_failure(error, process.returncode):
                retry_error = f"[auto-retry {retry_number}/3] {error}"
                database.execute(
                    "UPDATE jobs SET status='QUEUED',stage=?,error=?,updated_at=?,completed_at=NULL,heartbeat_at=NULL WHERE id=?",
                    (f"AUTO_RETRY [{index + 1}/{len(filenames)}]", retry_error, now, job["id"]),
                )
                database.commit()
                print(f"{pipeline_dir.name} transient failure; scheduled {retry_number}/3", flush=True)
                return
            database.execute(
                "UPDATE jobs SET status='FAILED',stage='FAILED',error=?,updated_at=?,completed_at=? WHERE id=?",
                (error, now, now, job["id"]),
            )
            database.commit()
            return
        pipeline = json.loads((pipeline_dir / "pipeline-status.json").read_text(encoding="utf-8"))
        review_count += len(pipeline.get("review_ids", []))
        if batch and bool(options.get("branding_enabled", True)):
            branding_started = time.perf_counter()
            branding_report = apply_branding(
                output_path,
                pipeline_dir / "ocr-result.json",
                root / "assets" / "branding" / "watermark.png",
                root / "assets" / "branding" / "watermark-text.png",
                first_page=index == 0,
                banner_path=(root / "assets" / "branding" / "banner.png")
                if index == len(filenames) - 1 else None,
            )
            # Branding previously ran outside translate.py, so its cost (often
            # ~16% of a page) never appeared in durations and the dashboard
            # could not show the real bottleneck. Record it like other stages.
            pipeline.setdefault("durations", {})["BRANDING"] = round(
                time.perf_counter() - branding_started, 2
            )
            (pipeline_dir / "pipeline-status.json").write_text(
                json.dumps(pipeline, indent=2), encoding="utf-8"
            )
            (pipeline_dir / "branding-report.json").write_text(
                json.dumps(branding_report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        elif batch:
            (pipeline_dir / "branding-report.json").write_text(
                json.dumps({"enabled": False, "reason": "DISABLED_BY_DEFAULT"}, indent=2),
                encoding="utf-8",
            )
        display_name = original_names[index] if len(original_names) == len(filenames) else filename
        persist_results(database, job, pipeline_dir, output_path, display_name, pipeline["status"])
        try:
            # Simpan dialog halaman ini sebagai konteks halaman berikutnya.
            from chapter_context import update as update_chapter_context
            groups = json.loads((pipeline_dir / "translations.json").read_text(encoding="utf-8")).get("groups", [])
            update_chapter_context(job_root / "chapter-context.json", index + 1, groups)
        except Exception as error:  # konteks tidak boleh menggagalkan chapter
            print("chapter-context gagal:", error, flush=True)
        outputs.append(output_path)
        database.commit()

    final_status = "REVIEW" if review_count else "COMPLETED"
    if options.get("batch"):
        archive_path = Path(job["output_path"])
        crops = load_crops(database, outputs)
        archive_webp(outputs, archive_path, crops=crops)
    requested = job.get("requested_output_path")
    if requested:
        Path(requested).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(job["output_path"], requested)
    now = time.time()
    database.execute(
        "UPDATE jobs SET status=?,stage='DONE',progress=1,review_count=?,updated_at=?,completed_at=? WHERE id=?",
        (final_status, review_count, now, now, job["id"]),
    )
    database.commit()
    learn_chapter_addresses(job_root, options)
    prune_job_scratch(job_root)


def learn_chapter_addresses(job_root: Path, options: dict) -> None:
    """Simpan sapaan yang sudah mapan ke memori judul.

    Job berikutnya (chapter lain) langsung memakai bentuk yang sama tanpa
    menunggu halaman pertama menentukan sendiri.

    Dua pengaman supaya gender tidak pernah salah terkunci:
    1. Hanya nama diri sungguhan (gelar/kata sifat seperti "Guru"/"Muda"/"Tua"
       dilewati) — lihat chapter_context.iter_address.
    2. Honorifik bergender hanya dipelajari bila teks sumber Inggris setuju
       (he/his vs she/her). Tanpa bukti, atau bila bertentangan, tidak dikunci.
    3. Bentuk yang sudah mapan TIDAK ditimpa. Dulu `names.update(changed)`
       membalik gender tiap chapter berdasarkan kemunculan pertama, sehingga
       karakter perempuan bisa terpanggil "Bapak" di chapter berikutnya.
    """
    slug = options.get("title_slug")
    if not slug:
        return
    from chapter_context import iter_address
    from language_memory import honorific_gender, source_gender
    found: dict[str, str] = {}
    for page in sorted(job_root.glob("metadata/page-*/translations.json")):
        try:
            groups = json.loads(page.read_text(encoding="utf-8")).get("groups", [])
        except (OSError, ValueError):
            continue
        for group in groups:
            translation = str(group.get("translation") or "")
            source = str(group.get("text") or "")
            for honorific, name in iter_address(translation):
                gender = honorific_gender(honorific)
                if gender != "neutral":
                    evidence = source_gender(source)
                    # Kunci hanya bila sumber menegaskan gender yang sama.
                    if evidence is None or evidence != gender:
                        continue
                found.setdefault(name, f"{honorific} {name}")
    if not found:
        return
    policy_path = Path(__file__).resolve().parent / "data" / "memory" / slug / "editorial-policy.json"
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        policy = json.loads(policy_path.read_text(encoding="utf-8")) if policy_path.exists() else {}
    except ValueError:
        policy = {}
    names = policy.get("address_names") or {}
    if not isinstance(names, dict):
        names = {}
    # Jangan timpa yang sudah mapan; koreksi bentuk lama lewat editorial-policy
    # `address` (operator), bukan lewat tebakan chapter baru.
    changed = {name: form for name, form in found.items() if name not in names}
    if not changed:
        return
    names.update(changed)
    policy["address_names"] = names
    policy_path.write_text(json.dumps(policy, ensure_ascii=False, indent=2), encoding="utf-8")
    print("learned addresses:", changed, flush=True)


def prune_job_scratch(job_root: Path) -> None:
    """Drop regenerable scratch files once a job is done.

    Each page stores three full-size PNGs plus debug renderings; across a
    library that is tens of gigabytes and the disk fills up. cleaned.png and
    typeset.png are kept because the review and maintenance tools compare them
    pixel-for-pixel, but the debug draws are pure diagnostics and can always be
    re-created by re-running the stage that wrote them.
    """
    scratch = ("debug-bboxes.jpg",)
    freed = 0
    removed = 0
    for path in job_root.glob("metadata/page-*/*"):
        if path.name in scratch and path.is_file():
            try:
                freed += path.stat().st_size
                path.unlink()
                removed += 1
            except OSError:
                pass
    if removed:
        print(f"pruned {removed} debug file(s), freed {freed/1e6:.1f} MB", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("data/translator.sqlite3"))
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    database = connect(args.db if args.db.is_absolute() else root / args.db)
    # PM2 can restart this single worker while an OCR child is using peak RAM.
    # A PROCESSING row then has no owner and would otherwise remain frozen
    # forever. On worker startup, safely return its sole interrupted job to the
    # queue; process_job is idempotent and rebuilds its image metadata/output.
    now = time.time()
    recovered = database.execute(
        "UPDATE jobs SET status='QUEUED',stage='RECOVERED_AFTER_RESTART',progress=0,"
        "updated_at=?,started_at=NULL,heartbeat_at=NULL,error=NULL "
        "WHERE status='PROCESSING'",
        (now,),
    ).rowcount
    database.commit()
    if recovered:
        print(f"Recovered {recovered} interrupted job(s)", flush=True)
    while True:
        minimum = int(setting(database, "minimum_free_ram_mb", os.getenv("TRANSLATOR_MIN_FREE_RAM_MB", "2500")))
        maximum_load = float(os.getenv("TRANSLATOR_PAUSE_LOAD_1M", "3.20"))
        job = claim_next(database, available_ram_mb(), minimum) if load_one_minute() <= maximum_load else None
        if job:
            try:
                # Resume is safe for both fresh and retried jobs. Completed
                # pages are verified and reused, so an automatic page retry
                # never restarts the chapter from page one.
                process_job(database, job, root, resume=True)
            except Exception as exc:
                # Branding failures must not crash/restart the worker and
                # silently requeue the same chapter in an endless loop.
                database.rollback()
                now=time.time()
                database.execute("UPDATE jobs SET status='FAILED',stage='FAILED',error=?,updated_at=?,completed_at=?,heartbeat_at=NULL WHERE id=? AND status='PROCESSING'",(str(exc)[:2000],now,now,job['id']))
                database.commit()
                print(f"Job {job['id']} failed: {exc}",flush=True)
            if args.once:
                return 0
            continue
        if args.once:
            return 0
        time.sleep(float(setting(database, "poll_interval_seconds", "5")))


if __name__ == "__main__":
    raise SystemExit(main())
