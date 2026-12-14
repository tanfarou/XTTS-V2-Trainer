#!/usr/bin/env python
"""Standalone XTTS v2 fine-tuner.

Trains the XTTS GPT on a ready-made dataset (wavs + "audio_file|text|speaker_name"
metadata) with nothing but Coqui TTS installed - no AllTalk, no Gradio, no Whisper.
It follows the training recipe of AllTalk TTS's finetune.py (github.com/erew123/alltalk_tts,
AGPL-3.0), itself based on Coqui's XTTS fine-tuning recipe (MPL-2.0), with these changes:

  * every epoch is saved as a compact model folder that AllTalk can load as-is
    (model.pth, config.json, vocab.json, dvae.pth, mel_stats.pth, speakers_xtts.pth)
  * fixed test sentences are rendered to wav after every epoch
  * the clip length limit is a parameter (default 17 s, AllTalk's default was 11 s)
  * the 5.3 GB resumable trainer checkpoints are off unless --full-checkpoints
  * a dataset check runs first, before any GPU time is spent

Example:
  python train_xtts.py --dataset data/my-voice --base-model base/xttsv2_2.0.2 \
      --download-base --name my-voice --epochs 10
"""
import argparse
import csv
import datetime
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("TRAINER_TELEMETRY", "0")
# The Coqui trainer is single-GPU here; on a multi-GPU box use the first card unless told otherwise.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

BASE_FILES = ["model.pth", "config.json", "vocab.json", "dvae.pth", "mel_stats.pth"]
OPTIONAL_BASE_FILES = ["speakers_xtts.pth"]
HF_BASE_REPO = "coqui/XTTS-v2"
HF_BASE_REVISION = "v2.0.2"
TRAIN_META_NAMES = ["metadata_train_split.txt", "metadata_train.csv", "metadata_train.txt"]
EVAL_META_NAMES = ["metadata_eval.txt", "metadata_eval.csv"]
SAMPLE_RATE = 22050
TAG_RE = re.compile(r"\[[^\]]+\]")

DEFAULT_TEST_SENTENCES = [
    "Well, look who it is. I was starting to think you had forgotten about me.",
    "It has been such a long day, and honestly, all I wanted was to hear your voice.",
    "[chuckle] You always know exactly what to say, don't you?",
    "[sigh] It has been a long week. Let's just take it easy tonight.",
]


def log(msg):
    print(f"[XTTS-FT] {msg}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="Standalone XTTS v2 fine-tuner", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset", required=True, help="Folder holding wavs/ and the metadata files")
    p.add_argument("--train-meta", default=None, help="Training metadata file name inside --dataset (auto-detected if omitted)")
    p.add_argument("--eval-meta", default=None, help="Eval metadata file name inside --dataset (auto-detected if omitted)")
    p.add_argument("--base-model", required=True, help="Folder with the model to start from (base XTTS or any AllTalk fine-tune)")
    p.add_argument("--download-base", action="store_true", help=f"Download {HF_BASE_REPO}@{HF_BASE_REVISION} into --base-model if files are missing")
    p.add_argument("--out", default="out", help="Output folder")
    p.add_argument("--name", default=None, help="Model name used for the epoch folders (defaults to the dataset folder name)")
    p.add_argument("--language", default="en")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--max-audio-seconds", type=float, default=17.0, help="Clips longer than this are skipped by the trainer")
    p.add_argument("--max-text-tokens", type=int, default=200, help="Clips whose text encodes to more tokens are skipped")
    p.add_argument("--workers", type=int, default=8, help="Data loader workers")
    p.add_argument("--print-step", type=int, default=50, help="Print the training losses every N steps")
    p.add_argument("--save-every", type=int, default=1, help="Save a compact model on every Nth epoch (the last epoch is always saved)")
    p.add_argument("--save-from", type=int, default=1, help="Do not save epochs before this one")
    p.add_argument("--tags", choices=["keep", "strip", "drop"], default="keep",
                   help="Sound tags like [laugh] in the text: keep them, strip them from the text, or drop tagged clips")
    p.add_argument("--speaker-ref", action="append", default=None, help="Reference wav for the test sentences (auto-picked from the dataset if omitted)")
    p.add_argument("--test-sentences-file", default=None, help="Text file with one test sentence per line")
    p.add_argument("--no-samples", action="store_true", help="Do not render test sentences each epoch")
    p.add_argument("--full-checkpoints", action="store_true", help="Also keep Coqui's 5.3 GB resumable checkpoints (best + every 1000 steps)")
    p.add_argument("--push-repo", default=None, help="Hugging Face repo (USER/NAME) to push each saved epoch to, encrypted; needs --key-file and a write token in HF_TOKEN")
    p.add_argument("--push-repo-type", default="dataset", choices=["dataset", "model"])
    p.add_argument("--key-file", default=None, help="Encryption key file for --push-repo (see hf_sync.py make-key)")
    p.add_argument("--limit-train", type=int, default=0, help="Use only the first N training clips (smoke tests)")
    p.add_argument("--limit-eval", type=int, default=0, help="Use only the first N eval clips (smoke tests)")
    return p.parse_args()


def find_meta(dataset, explicit, candidates, kind):
    if explicit:
        path = dataset / explicit
        if not path.is_file():
            sys.exit(f"{kind} metadata not found: {path}")
        return path
    for name in candidates:
        if (dataset / name).is_file():
            return dataset / name
    sys.exit(f"No {kind} metadata found in {dataset} (looked for {', '.join(candidates)})")


def ensure_base_model(base_dir, download):
    missing = [f for f in BASE_FILES if not (base_dir / f).is_file()]
    if missing and download:
        from huggingface_hub import snapshot_download

        log(f"Downloading {HF_BASE_REPO}@{HF_BASE_REVISION} -> {base_dir}")
        base_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=HF_BASE_REPO,
            revision=HF_BASE_REVISION,
            allow_patterns=BASE_FILES + OPTIONAL_BASE_FILES,
            local_dir=str(base_dir),
        )
        missing = [f for f in BASE_FILES if not (base_dir / f).is_file()]
    if missing:
        sys.exit(f"Base model folder {base_dir} is missing: {', '.join(missing)} (pass --download-base to fetch the 2.0.2 base)")


def clip_seconds(path):
    import soundfile as sf

    info = sf.info(str(path))
    return info.frames / float(info.samplerate)


def apply_tag_mode(samples, mode):
    """keep: untouched. strip: remove tags from the text. drop: remove tagged clips."""
    if mode == "keep":
        return samples
    out = []
    for s in samples:
        if not TAG_RE.search(s["text"]):
            out.append(s)
        elif mode == "strip":
            text = re.sub(r"\s{2,}", " ", TAG_RE.sub(" ", s["text"])).strip()
            if text:
                s = dict(s)
                s["text"] = text
                out.append(s)
    return out


def check_dataset(train_samples, eval_samples, max_seconds):
    """Verify every clip exists, measure it, and report what the trainer will skip."""
    durations = {}
    report = {}
    for label, samples in (("train", train_samples), ("eval", eval_samples)):
        missing, total, too_long, too_short = [], 0.0, 0, 0
        for s in samples:
            path = s["audio_file"]
            if not os.path.isfile(path):
                missing.append(path)
                continue
            d = clip_seconds(path)
            durations[path] = d
            total += d
            too_long += d > max_seconds
            too_short += d < 0.5
        if missing:
            sys.exit(f"{len(missing)} {label} clips are missing, e.g. {missing[0]}")
        report[label] = {"clips": len(samples), "hours": round(total / 3600, 2), "over_limit": int(too_long), "under_0.5s": int(too_short)}
        log(f"{label:5s}: {len(samples)} clips, {total / 3600:.2f} h, {too_long} over {max_seconds:g} s (skipped), {too_short} under 0.5 s (skipped)")
    return durations, report


def pick_speaker_ref(train_samples, durations):
    """Longest clean-speech clip between 6 and 12 s; falls back to the longest clip under 12 s."""
    clean = [s for s in train_samples if not TAG_RE.search(s["text"]) and 6.0 <= durations.get(s["audio_file"], 0) <= 12.0]
    pool = clean or [s for s in train_samples if durations.get(s["audio_file"], 0) <= 12.0] or train_samples
    return max(pool, key=lambda s: durations.get(s["audio_file"], 0))["audio_file"]


def link_or_copy(src, dst):
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    args = parse_args()
    started = time.time()

    dataset = Path(args.dataset).resolve()
    base_dir = Path(args.base_model).resolve()
    out_dir = Path(args.out).resolve()
    name = args.name or dataset.name
    models_dir = out_dir / "models"
    samples_dir = out_dir / "samples"
    trainer_dir = out_dir / "trainer"
    for d in (models_dir, samples_dir, trainer_dir):
        d.mkdir(parents=True, exist_ok=True)

    if not (dataset / "wavs").is_dir():
        sys.exit(f"{dataset} has no wavs/ folder")
    train_meta = find_meta(dataset, args.train_meta, TRAIN_META_NAMES, "training")
    eval_meta = find_meta(dataset, args.eval_meta, EVAL_META_NAMES, "eval")
    ensure_base_model(base_dir, args.download_base)

    # Optional: push every saved epoch to Hugging Face in the background (checked before any GPU time is spent).
    uploader = None
    if args.push_repo:
        from concurrent.futures import ThreadPoolExecutor

        import hf_sync

        if not args.key_file:
            sys.exit("--push-repo needs --key-file")
        push_key = hf_sync.check_key(args.key_file)
        hf_sync.find_openssl()
        hf_sync.check_write_access(args.push_repo, args.push_repo_type)
        uploader = ThreadPoolExecutor(max_workers=1)
        log(f"Each saved epoch will be pushed (encrypted) to {args.push_repo}")

    # Heavy imports happen here so --help stays fast and data loader workers start light.
    import soundfile as sf
    import torch
    from trainer import Trainer, TrainerArgs
    from TTS.config.shared_configs import BaseDatasetConfig
    from TTS.tts.datasets import load_tts_samples
    from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTArgs, GPTTrainer, GPTTrainerConfig, XttsAudioConfig

    if not torch.cuda.is_available():
        sys.exit("CUDA is not available - this trainer needs an Nvidia GPU.")
    gpu = torch.cuda.get_device_properties(0)
    log(f"GPU: {gpu.name}, {gpu.total_memory / 2**30:.0f} GB | torch {torch.__version__}")
    log(f"Dataset: {dataset} | train={train_meta.name} eval={eval_meta.name}")
    log(f"Base model: {base_dir}")

    dataset_config = BaseDatasetConfig(
        formatter="coqui",
        dataset_name="ft_dataset",
        path=str(dataset),
        meta_file_train=train_meta.name,
        meta_file_val=eval_meta.name,
        language=args.language,
    )

    model_args = GPTArgs(
        max_conditioning_length=132300,  # 6 s
        min_conditioning_length=66150,  # 3 s
        debug_loading_failures=False,
        max_wav_length=int(args.max_audio_seconds * SAMPLE_RATE),
        max_text_length=args.max_text_tokens,
        mel_norm_file=str(base_dir / "mel_stats.pth"),
        dvae_checkpoint=str(base_dir / "dvae.pth"),
        xtts_checkpoint=str(base_dir / "model.pth"),
        tokenizer_file=str(base_dir / "vocab.json"),
        gpt_num_audio_tokens=1026,
        gpt_start_audio_token=1024,
        gpt_stop_audio_token=1025,
        gpt_use_masking_gt_prompt_approach=True,
        gpt_use_perceiver_resampler=True,
    )
    audio_config = XttsAudioConfig(sample_rate=SAMPLE_RATE, dvae_sample_rate=SAMPLE_RATE, output_sample_rate=24000)

    config = GPTTrainerConfig(
        epochs=args.epochs,
        output_path=str(trainer_dir),
        model_args=model_args,
        run_name="XTTS_FT",
        project_name="XTTS_trainer",
        run_description="GPT XTTS training",
        dashboard_logger="tensorboard",
        logger_uri=None,
        audio=audio_config,
        batch_size=args.batch_size,
        batch_group_size=48,
        eval_batch_size=args.batch_size,
        num_loader_workers=0 if args.language == "ja" else args.workers,
        eval_split_max_size=256,
        print_step=args.print_step,
        plot_step=100,
        log_model_step=1000,
        save_step=1000,
        save_n_checkpoints=1,
        save_checkpoints=args.full_checkpoints,
        # Without --full-checkpoints the 5.3 GB "best model" file is never written;
        # the per-epoch compact models below replace it.
        save_best_after=0 if args.full_checkpoints else 10**12,
        save_on_interrupt=args.full_checkpoints,
        print_eval=False,
        optimizer="AdamW",
        optimizer_wd_only_on_weights=True,
        optimizer_params={"betas": [0.9, 0.96], "eps": 1e-8, "weight_decay": 1e-2},
        lr=args.lr,
        lr_scheduler="MultiStepLR",
        lr_scheduler_params={"milestones": [50000 * 18, 150000 * 18, 300000 * 18], "gamma": 0.5, "last_epoch": -1},
        test_sentences=[],
    )

    train_samples, eval_samples = load_tts_samples(
        [dataset_config],
        eval_split=True,
        eval_split_max_size=config.eval_split_max_size,
        eval_split_size=config.eval_split_size,
    )
    raw_train_samples = train_samples
    train_samples = apply_tag_mode(train_samples, args.tags)
    eval_samples = apply_tag_mode(eval_samples, args.tags)
    if args.limit_train:
        train_samples = train_samples[: args.limit_train]
    if args.limit_eval:
        eval_samples = eval_samples[: args.limit_eval]
    log(f"Tags: {args.tags}")
    durations, dataset_report = check_dataset(train_samples, eval_samples, args.max_audio_seconds)
    if not train_samples or not eval_samples:
        sys.exit("Nothing to train on after filtering.")
    steps_per_epoch = -(-len(train_samples) // args.batch_size)
    log(f"Plan: {args.epochs} epochs x {steps_per_epoch} steps = {args.epochs * steps_per_epoch} steps | batch {args.batch_size} | grad accum {args.grad_accum} | lr {args.lr:g}")

    # Test sentences rendered after every epoch.
    if not args.no_samples:
        if args.test_sentences_file:
            sentences = [ln.strip() for ln in Path(args.test_sentences_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            sentences = list(DEFAULT_TEST_SENTENCES)
        if args.tags != "keep":
            sentences = [re.sub(r"\s{2,}", " ", TAG_RE.sub(" ", s)).strip() for s in sentences]
        refs = args.speaker_ref or [pick_speaker_ref([s for s in raw_train_samples if s["audio_file"] in durations] or train_samples, durations)]
        for r in refs:
            if not os.path.isfile(r):
                sys.exit(f"Speaker reference not found: {r}")
        log(f"Test sentences: {len(sentences)} | speaker reference: {', '.join(refs)}")
        config.test_sentences = [{"text": s, "speaker_wav": refs, "language": args.language} for s in sentences]
        for i, r in enumerate(refs):
            shutil.copy2(r, samples_dir / f"reference_{i}{Path(r).suffix}")
        (samples_dir / "sentences.txt").write_text("\n".join(f"{i:02d}: {s}" for i, s in enumerate(sentences)) + "\n", encoding="utf-8")

    class EpochSampleTrainer(GPTTrainer):
        """GPTTrainer that also writes each epoch's test sentences to disk."""

        epochs_tested = 0

        @torch.no_grad()
        def test_run(self, assets):
            outputs = super().test_run(assets)
            type(self).epochs_tested += 1
            try:
                audios = outputs.get("audios") or {}
                if audios:
                    epoch_dir = samples_dir / f"e{type(self).epochs_tested:02d}"
                    epoch_dir.mkdir(parents=True, exist_ok=True)
                    for key, wav in audios.items():
                        idx = int(str(key).split("-")[0])
                        if torch.is_tensor(wav):
                            wav = wav.detach().cpu().numpy()
                        sf.write(str(epoch_dir / f"{idx:02d}.wav"), wav.squeeze(), self.args.output_sample_rate)
                    log(f"Wrote {len(audios)} test sentences to {epoch_dir}")
            except Exception as exc:  # never let a sample-writing problem stop training
                log(f"WARNING: could not write test sentences: {exc!r}")
            return outputs

    model = EpochSampleTrainer(config)

    progress_path = out_dir / "progress.csv"
    progress_rows = []
    progress_fields = ["epoch", "step", "train_loss", "eval_loss", "eval_loss_mel_ce", "eval_loss_text_ce", "avg_step_seconds", "peak_vram_gb", "minutes_elapsed", "saved_model"]

    def save_compact_model(trainer, epoch, losses):
        target = models_dir / f"{name}-e{epoch:02d}"
        target.mkdir(parents=True, exist_ok=True)
        net = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
        # Same result as AllTalk's "compact" step: drop the optimizer and the DVAE weights.
        state = {k: v.detach().cpu() for k, v in net.state_dict().items() if "dvae" not in k}
        checkpoint = {
            "config": trainer.config.to_dict(),
            "model": state,
            "scaler": None,
            "step": trainer.total_steps_done,
            "epoch": trainer.epochs_done,
            "date": datetime.date.today().strftime("%B %d, %Y"),
            "model_loss": losses,
        }
        tmp = target / "model.pth.tmp"
        torch.save(checkpoint, str(tmp))
        os.replace(tmp, target / "model.pth")
        del checkpoint, state
        for fname in ["config.json", "vocab.json", "dvae.pth", "mel_stats.pth"] + OPTIONAL_BASE_FILES:
            if (base_dir / fname).is_file():
                link_or_copy(base_dir / fname, target / fname)
        return target

    def push_epoch(target):
        try:
            hf_sync.push_model(args.push_repo, push_key, target, args.push_repo_type)
            hf_sync.push_samples(args.push_repo, push_key, out_dir, name, args.push_repo_type)
        except Exception as exc:  # an upload problem must not stop training
            log(f"WARNING: push of {target.name} failed: {exc!r} (retry later with: python hf_sync.py push)")

    def on_epoch_end(trainer):
        epoch = trainer.epochs_done + 1
        ev = dict(trainer.keep_avg_eval.avg_values) if trainer.keep_avg_eval is not None else {}
        tr = dict(trainer.keep_avg_train.avg_values) if trainer.keep_avg_train is not None else {}
        row = {
            "epoch": epoch,
            "step": trainer.total_steps_done,
            "train_loss": tr.get("avg_loss"),
            "eval_loss": ev.get("avg_loss"),
            "eval_loss_mel_ce": ev.get("avg_loss_mel_ce"),
            "eval_loss_text_ce": ev.get("avg_loss_text_ce"),
            "avg_step_seconds": tr.get("avg_step_time"),
            "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 2**30, 1),
            "minutes_elapsed": round((time.time() - started) / 60, 1),
            "saved_model": "",
        }
        is_last = epoch == trainer.config.epochs
        if is_last or (epoch >= args.save_from and epoch % max(args.save_every, 1) == 0):
            try:
                target = save_compact_model(trainer, epoch, {"train_loss": row["train_loss"], "eval_loss": row["eval_loss"]})
                row["saved_model"] = target.name
                log(f"Epoch {epoch}: saved {target}")
                if uploader is not None:
                    uploader.submit(push_epoch, target)
            except Exception as exc:
                log(f"WARNING: could not save the epoch {epoch} model: {exc!r}")
        progress_rows.append(row)
        with open(progress_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=progress_fields)
            writer.writeheader()
            writer.writerows(progress_rows)
        log(f"Epoch {epoch}/{trainer.config.epochs}: train loss {row['train_loss']}, eval loss {row['eval_loss']}, peak VRAM {row['peak_vram_gb']} GB, {row['minutes_elapsed']} min elapsed")

    (out_dir / "run_args.json").write_text(
        json.dumps({"args": vars(args), "dataset": dataset_report, "steps_per_epoch": steps_per_epoch, "torch": torch.__version__, "gpu": gpu.name}, indent=2),
        encoding="utf-8",
    )

    trainer = Trainer(
        TrainerArgs(
            restore_path=None,  # the starting weights come in through xtts_checkpoint
            skip_train_epoch=False,
            start_with_eval=False,
            grad_accum_steps=args.grad_accum,
        ),
        config,
        output_path=str(trainer_dir),
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
        parse_command_line_args=False,
        callbacks={"on_epoch_end": on_epoch_end},
    )
    trainer.fit()

    if uploader is not None:
        log("Waiting for the remaining uploads to finish ...")
        uploader.shutdown(wait=True)

    log(f"Finished in {(time.time() - started) / 60:.1f} min")
    scored = [r for r in progress_rows if r["eval_loss"] is not None]
    if scored:
        best = min(scored, key=lambda r: r["eval_loss"])
        log(f"Lowest eval loss: epoch {best['epoch']} ({best['eval_loss']:.4f}). Later epochs often sound better - compare by ear.")
    log(f"Models:   {models_dir}")
    log(f"Samples:  {samples_dir}")
    log(f"Progress: {progress_path}")


if __name__ == "__main__":
    main()
