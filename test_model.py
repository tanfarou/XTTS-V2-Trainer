#!/usr/bin/env python
"""Load a fine-tuned XTTS model folder the way AllTalk does and speak a line.

Example:
  python test_model.py --model out/models/BTB-More-e05 --ref out/samples/reference_0.wav \
      --text "Well, look who it is." --out e05.wav
"""
import argparse
import os
import sys


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", required=True, help="Model folder (model.pth, config.json, vocab.json)")
    p.add_argument("--ref", required=True, action="append", help="Reference wav of the voice (repeatable)")
    p.add_argument("--text", default="Well, look who it is. I was starting to think you had forgotten about me.")
    p.add_argument("--language", default="en")
    p.add_argument("--out", default="test_model.wav")
    p.add_argument("--compare", default=None, help="Another model folder; reports whether the weights have the same layout")
    args = p.parse_args()

    import soundfile as sf
    import torch
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    if args.compare:
        a = torch.load(os.path.join(args.model, "model.pth"), map_location="cpu")["model"]
        b = torch.load(os.path.join(args.compare, "model.pth"), map_location="cpu")["model"]
        only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
        shape_diff = [k for k in set(a) & set(b) if a[k].shape != b[k].shape]
        dtype_diff = [k for k in set(a) & set(b) if a[k].dtype != b[k].dtype]
        print(f"keys: {len(a)} vs {len(b)} | only in --model: {len(only_a)} | only in --compare: {len(only_b)} | shape diffs: {len(shape_diff)} | dtype diffs: {len(dtype_diff)}")
        for k in (only_a + only_b + shape_diff)[:10]:
            print("   ", k)
        changed = sum(1 for k in set(a) & set(b) if k.startswith("xtts.gpt.") and a[k].shape == b[k].shape and not torch.equal(a[k], b[k]))
        frozen_changed = sum(1 for k in set(a) & set(b) if not k.startswith("xtts.gpt.") and a[k].shape == b[k].shape and not torch.equal(a[k], b[k]))
        print(f"GPT tensors that differ: {changed} | non-GPT tensors that differ: {frozen_changed}")
        del a, b

    config = XttsConfig()
    config.load_json(os.path.join(args.model, "config.json"))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(
        config,
        checkpoint_dir=args.model,
        checkpoint_path=os.path.join(args.model, "model.pth"),
        vocab_path=os.path.join(args.model, "vocab.json"),
        use_deepspeed=False,
    )
    if torch.cuda.is_available():
        model.cuda()
    gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
        audio_path=args.ref,
        gpt_cond_len=config.gpt_cond_len,
        max_ref_length=config.max_ref_len,
        sound_norm_refs=config.sound_norm_refs,
    )
    out = model.inference(
        text=args.text,
        language=args.language,
        gpt_cond_latent=gpt_cond_latent,
        speaker_embedding=speaker_embedding,
        temperature=config.temperature,
        length_penalty=config.length_penalty,
        repetition_penalty=config.repetition_penalty,
        top_k=config.top_k,
        top_p=config.top_p,
    )
    wav = out["wav"]
    sf.write(args.out, wav, 24000)
    print(f"OK: wrote {args.out} ({len(wav) / 24000:.1f} s)")


if __name__ == "__main__":
    sys.exit(main())
