#!/usr/bin/env python
"""Move a dataset and fine-tuned XTTS models through a Hugging Face repo, encrypted.

Everything uploaded is AES-256 encrypted with a key file you keep, so the repo can be
public (public storage is far roomier than private) without exposing the audio or models.

  python hf_sync.py make-key key.txt
  python hf_sync.py put-data --repo USER/REPO --key-file key.txt --dataset D:/data/my-voice
  python hf_sync.py get-data --repo USER/REPO --key-file key.txt --dest data
  python hf_sync.py push     --repo USER/REPO --key-file key.txt --out out
  python hf_sync.py pull     --repo USER/REPO --key-file key.txt --base-model PATH/xttsv2_2.0.2 --dest PATH/alltalk_tts/models

Uploading needs a write token in the HF_TOKEN environment variable (or a saved login).
Encryption uses the openssl command line tool (on Windows the copy shipped with Git is found
automatically). train_xtts.py can call push for you after every epoch: see --push-repo.
"""
import argparse
import hashlib
import os
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

CIPHER = ["-aes-256-cbc", "-pbkdf2", "-iter", "200000", "-md", "sha256"]
SHARED_FILES = ["config.json", "vocab.json", "dvae.pth", "mel_stats.pth", "speakers_xtts.pth"]
DATA_FILE = "data.tar.enc"


def log(msg):
    print(f"[HF-SYNC] {msg}", flush=True)


def find_openssl():
    exe = shutil.which("openssl")
    if exe:
        return exe
    git = shutil.which("git")
    if git:
        for parent in Path(git).resolve().parents:
            candidate = parent / "usr" / "bin" / "openssl.exe"
            if candidate.is_file():
                return str(candidate)
    sys.exit("openssl was not found. Linux: sudo apt-get install -y openssl. Windows: install Git for Windows.")


def check_key(key_file):
    key_file = Path(key_file)
    if not key_file.is_file() or not key_file.read_text(encoding="utf-8", errors="ignore").strip():
        sys.exit(f"Key file {key_file} is missing or empty (create one with: python hf_sync.py make-key {key_file})")
    return key_file.resolve()


def crypt(src, dst, key_file, decrypt=False):
    cmd = [find_openssl(), "enc"] + (["-d"] if decrypt else ["-salt"]) + CIPHER
    cmd += ["-in", str(src), "-out", str(dst), "-pass", f"file:{key_file}"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        Path(dst).unlink(missing_ok=True)
        hint = " (wrong key file?)" if decrypt else ""
        raise RuntimeError(f"openssl failed{hint}: {result.stderr.strip()[:300]}")


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


_ANONYMOUS = False


def get_api(allow_anonymous=False):
    """HfApi with the configured token; for downloads, fall back to anonymous access when that
    token is missing or no longer valid (a stale HF_TOKEN would otherwise break public downloads)."""
    global _ANONYMOUS
    from huggingface_hub import HfApi

    api = HfApi()
    if allow_anonymous:
        try:
            api.whoami()
        except Exception:
            _ANONYMOUS = True
            api = HfApi(token=False)
    return api


def extract_all(tar, dest):
    try:
        tar.extractall(dest, filter="data")
    except TypeError:  # Python older than 3.11.4
        tar.extractall(dest)


def check_write_access(repo, repo_type):
    """Fail early if the token cannot write to the repo."""
    api = get_api()
    try:
        who = api.whoami()
    except Exception as exc:
        sys.exit(f"No usable Hugging Face token (set HF_TOKEN to a write token): {exc!r}")
    role = (who.get("auth", {}).get("accessToken", {}) or {}).get("role")
    if role == "read":
        sys.exit("The Hugging Face token is read-only; uploads need a write token in HF_TOKEN.")
    api.create_repo(repo, repo_type=repo_type, exist_ok=True)


def download(api, repo, repo_type, filename, work_dir):
    """Download one file into work_dir and return its path. A stalled connection times out and
    the download resumes where it stopped, instead of hanging."""
    import time

    import requests
    import urllib3
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    url = hf_hub_url(repo, filename, repo_type=repo_type)
    headers = dict(build_hf_headers(token=False if _ANONYMOUS else None))
    headers["Accept-Encoding"] = "identity"
    dst = Path(work_dir) / Path(filename).name
    dst.unlink(missing_ok=True)
    done, last_error, attempt, mark = 0, None, 0, 0
    while attempt < 8:
        try:
            request_headers = dict(headers, Range=f"bytes={done}-") if done else headers
            with requests.get(url, headers=request_headers, stream=True, timeout=(15, 60)) as response:
                response.raise_for_status()
                if done and response.status_code != 206:  # server ignored the range: start over
                    done = 0
                expected = done + int(response.headers.get("Content-Length") or 0)
                window_start, window_bytes = time.time(), 0
                with open(dst, "ab" if done else "wb") as fh:
                    # read1 returns whatever has arrived, so a connection that only trickles
                    # (which never trips the read timeout) is noticed here and replaced.
                    read1 = getattr(response.raw, "read1", None)
                    stream = iter(lambda: read1(1024 * 1024), b"") if read1 else response.iter_content(64 * 1024)
                    for chunk in stream:
                        fh.write(chunk)
                        done += len(chunk)
                        window_bytes += len(chunk)
                        if time.time() - window_start >= 30:
                            if window_bytes < 3 * 1024 * 1024 and done < expected:
                                raise requests.Timeout(f"only {window_bytes / 1e6:.1f} MB in 30 s")
                            window_start, window_bytes = time.time(), 0
            if done >= expected:
                return str(dst)
            last_error = f"connection closed at {done} of {expected} bytes"
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError,
                urllib3.exceptions.HTTPError, OSError) as exc:
            last_error = repr(exc)
            done = dst.stat().st_size if dst.exists() else 0
        if done - mark > 20 * 1024 * 1024:  # it made progress: do not count this against the limit
            attempt = 0
        attempt, mark = attempt + 1, done
        log(f"Download of {filename} interrupted ({last_error}); retrying from {done / 1e6:.0f} MB")
        time.sleep(min(30, 3 * attempt))
    raise RuntimeError(f"Could not download {filename}: {last_error}")


def upload_encrypted(api, repo, repo_type, src, remote_path, key_file, message):
    """Encrypt src next to itself, upload it with its plaintext checksum, remove the temp file."""
    src = Path(src)
    tmp = src.with_name(src.name + ".enc.tmp")
    try:
        crypt(src, tmp, key_file)
        api.upload_file(path_or_fileobj=str(tmp), path_in_repo=remote_path, repo_id=repo, repo_type=repo_type, commit_message=message)
        api.upload_file(path_or_fileobj=sha256_of(src).encode(), path_in_repo=remote_path[: -len(".enc")] + ".sha256",
                        repo_id=repo, repo_type=repo_type, commit_message=message + " (checksum)")
    finally:
        tmp.unlink(missing_ok=True)


def fetch_decrypted(api, repo, repo_type, remote_path, dst, key_file, remote_files=None):
    """Download remote_path, decrypt it to dst and verify the checksum when one was uploaded."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="hfsync_", dir=str(dst.parent)))
    try:
        enc = download(api, repo, repo_type, remote_path, work)
        tmp = dst.with_name(dst.name + ".part")
        crypt(enc, tmp, key_file, decrypt=True)
        sha_remote = remote_path[: -len(".enc")] + ".sha256"
        if remote_files is None or sha_remote in remote_files:
            try:
                expected = Path(download(api, repo, repo_type, sha_remote, work)).read_text().strip()
            except Exception:
                expected = None
            if expected and sha256_of(tmp) != expected:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"{remote_path}: checksum mismatch after decryption")
        os.replace(tmp, dst)
    finally:
        shutil.rmtree(work, ignore_errors=True)


# --- models and samples -------------------------------------------------------------

def push_model(repo, key_file, model_dir, repo_type="dataset", api=None):
    """Upload one epoch folder's model.pth (the only file that differs from the base model)."""
    api = api or get_api()
    model_dir = Path(model_dir)
    remote = f"models/{model_dir.name}/model.pth.enc"
    upload_encrypted(api, repo, repo_type, model_dir / "model.pth", remote, key_file, f"Add {model_dir.name}")
    log(f"Pushed {model_dir.name} -> {repo}/{remote}")


def push_samples(repo, key_file, out_dir, run_name, repo_type="dataset", api=None):
    """Upload the test-sentence wavs plus progress.csv and run_args.json as one archive."""
    api = api or get_api()
    out_dir = Path(out_dir)
    tar_path = out_dir / "samples.tar"
    with tarfile.open(tar_path, "w") as tar:
        for item in ("samples", "progress.csv", "run_args.json"):
            if (out_dir / item).exists():
                tar.add(out_dir / item, arcname=item)
    try:
        upload_encrypted(api, repo, repo_type, tar_path, f"runs/{run_name}/samples.tar.enc", key_file, f"Update {run_name} samples")
    finally:
        tar_path.unlink(missing_ok=True)
    log(f"Pushed samples and progress for {run_name}")


def epoch_of(folder_name):
    m = re.search(r"-e(\d+)$", folder_name)
    return int(m.group(1)) if m else None


def cmd_push(args):
    key = check_key(args.key_file)
    check_write_access(args.repo, args.repo_type)
    api = get_api()
    out_dir = Path(args.out)
    folders = sorted(p for p in (out_dir / "models").iterdir() if (p / "model.pth").is_file())
    if args.epochs:
        folders = [p for p in folders if epoch_of(p.name) in args.epochs]
    existing = set(api.list_repo_files(args.repo, repo_type=args.repo_type))
    for folder in folders:
        if f"models/{folder.name}/model.pth.enc" in existing and not args.force:
            log(f"{folder.name} is already in the repo (use --force to replace)")
            continue
        push_model(args.repo, key, folder, args.repo_type, api)
    if folders:
        run_name = re.sub(r"-e\d+$", "", folders[0].name)
        push_samples(args.repo, key, out_dir, run_name, args.repo_type, api)


def cmd_pull(args):
    key = check_key(args.key_file)
    api = get_api(allow_anonymous=True)
    base = Path(args.base_model)
    missing = [f for f in SHARED_FILES[:4] if not (base / f).is_file()]
    if missing:
        sys.exit(f"--base-model {base} is missing {', '.join(missing)}")
    dest = Path(args.dest)
    files = set(api.list_repo_files(args.repo, repo_type=args.repo_type))
    names = sorted(m.group(1) for m in (re.match(r"models/([^/]+)/model\.pth\.enc$", f) for f in files) if m)
    if args.name:
        names = [n for n in names if re.sub(r"-e\d+$", "", n) == args.name]
    if args.epochs:
        names = [n for n in names if epoch_of(n) in args.epochs]
    if not names:
        log("No matching models in the repo.")

    def pull_one(name):
        target = dest / name
        log(f"Pulling {name} ...")
        fetch_decrypted(api, args.repo, args.repo_type, f"models/{name}/model.pth.enc", target / "model.pth", key, files)
        for fname in SHARED_FILES:
            if (base / fname).is_file():
                shutil.copy2(base / fname, target / fname)
        log(f"Ready: {target}")

    todo = []
    for name in names:
        if (dest / name / "model.pth").is_file() and not args.force:
            log(f"{name} already exists in {dest}")
        else:
            todo.append(name)
    failed = []
    if todo:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futures = {name: pool.submit(pull_one, name) for name in todo}
        for name, future in futures.items():
            if future.exception() is not None:
                failed.append(name)
                log(f"FAILED {name}: {future.exception()!r}")
    runs = sorted({re.sub(r"-e\d+$", "", n) for n in names} | ({args.name} if args.name else set()))
    for run in runs:
        remote = f"runs/{run}/samples.tar.enc"
        if remote not in files:
            continue
        samples_dest = Path(args.samples_dest) / run
        samples_dest.mkdir(parents=True, exist_ok=True)
        tar_path = samples_dest / "samples.tar"
        fetch_decrypted(api, args.repo, args.repo_type, remote, tar_path, key, files)
        with tarfile.open(tar_path) as tar:
            extract_all(tar, samples_dest)
        tar_path.unlink()
        log(f"Samples and progress for {run}: {samples_dest}")
    if failed:
        sys.exit(f"{len(failed)} model(s) failed: {', '.join(failed)}. Run the same command again to retry them.")


# --- dataset ------------------------------------------------------------------------

def cmd_put_data(args):
    key = check_key(args.key_file)
    check_write_access(args.repo, args.repo_type)
    api = get_api()
    dataset = Path(args.dataset).resolve()
    if not (dataset / "wavs").is_dir():
        sys.exit(f"{dataset} has no wavs/ folder")
    tar_path = dataset.parent / (dataset.name + ".upload.tar")
    log(f"Packing {dataset} ...")
    with tarfile.open(tar_path, "w") as tar:
        tar.add(dataset / "wavs", arcname=f"{dataset.name}/wavs")
        for meta in sorted(dataset.glob("metadata_*")):
            if meta.suffix in (".txt", ".csv") and meta.name != "metadata_split.txt":
                tar.add(meta, arcname=f"{dataset.name}/{meta.name}")
    try:
        upload_encrypted(api, args.repo, args.repo_type, tar_path, args.file, key, "Add encrypted dataset archive")
    finally:
        tar_path.unlink(missing_ok=True)
    log(f"Uploaded {args.repo}/{args.file}")


def cmd_get_data(args):
    key = check_key(args.key_file)
    api = get_api(allow_anonymous=True)
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    tar_path = dest / "dataset.tar"
    log(f"Downloading {args.repo}/{args.file} ...")
    files = set(api.list_repo_files(args.repo, repo_type=args.repo_type))
    fetch_decrypted(api, args.repo, args.repo_type, args.file, tar_path, key, files)
    with tarfile.open(tar_path) as tar:
        top = sorted({m.name.split("/")[0] for m in tar.getmembers()})
        extract_all(tar, dest)
    tar_path.unlink()
    for name in top:
        wavs = dest / name / "wavs"
        count = len(list(wavs.glob("*.wav"))) if wavs.is_dir() else 0
        log(f"Dataset ready: {dest / name} ({count} wavs)")


def cmd_make_key(args):
    path = Path(args.path)
    if path.exists():
        sys.exit(f"{path} already exists; not overwriting it.")
    path.write_text(secrets.token_urlsafe(32), encoding="ascii")
    log(f"Wrote {path}. Keep it private: anything uploaded can only be read with this file.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--repo", required=True, help="Hugging Face repo, USER/NAME")
        p.add_argument("--repo-type", default="dataset", choices=["dataset", "model"])
        p.add_argument("--key-file", required=True, help="File holding the encryption key")

    p = sub.add_parser("make-key", help="Create a new random key file")
    p.add_argument("path")
    p.set_defaults(func=cmd_make_key)

    p = sub.add_parser("put-data", help="Pack, encrypt and upload a dataset folder")
    common(p)
    p.add_argument("--dataset", required=True)
    p.add_argument("--file", default=DATA_FILE, help="File name in the repo")
    p.set_defaults(func=cmd_put_data)

    p = sub.add_parser("get-data", help="Download, decrypt and unpack the dataset")
    common(p)
    p.add_argument("--dest", default="data")
    p.add_argument("--file", default=DATA_FILE, help="File name in the repo")
    p.set_defaults(func=cmd_get_data)

    p = sub.add_parser("push", help="Upload epoch models and samples from a training output folder")
    common(p)
    p.add_argument("--out", default="out", help="train_xtts.py output folder")
    p.add_argument("--epochs", type=int, nargs="*", help="Only these epochs (default: all)")
    p.add_argument("--force", action="store_true", help="Replace models already in the repo")
    p.set_defaults(func=cmd_push)

    p = sub.add_parser("pull", help="Download epoch models and build AllTalk-ready folders")
    common(p)
    p.add_argument("--base-model", required=True, help="Local base model folder to copy the shared files from")
    p.add_argument("--dest", required=True, help="Where the model folders go, e.g. AllTalk's models folder")
    p.add_argument("--name", default=None, help="Only this run name")
    p.add_argument("--epochs", type=int, nargs="*", help="Only these epochs (default: all)")
    p.add_argument("--jobs", type=int, default=4, help="Models downloaded at the same time")
    p.add_argument("--samples-dest", default="runs", help="Where samples and progress.csv are unpacked")
    p.add_argument("--force", action="store_true", help="Download models that already exist locally")
    p.set_defaults(func=cmd_pull)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
