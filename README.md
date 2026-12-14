# XTTS v2 standalone fine-tuner

Fine-tune XTTS v2 on a ready-made dataset with one script. No AllTalk install, no Gradio,
no Whisper step. The models it saves load directly in AllTalk.

| File | What it is |
|---|---|
| `train_xtts.py` | The trainer |
| `test_model.py` | Loads a saved model the way AllTalk does and speaks a line |
| `setup_linux.sh` | Builds the Python 3.11 environment on a Linux GPU box |
| `requirements.txt`, `constraints.txt` | Pinned versions (torch 2.2.2 CUDA 12.1, TTS 0.22.0, trainer 0.0.36) |

## What you need

- An Nvidia GPU that torch 2.2.2 supports: 30/40-series, A-series, Ada, L40S, A100, H100.
  50-series and other Blackwell cards will not work with these pins.
- A dataset folder:

  ```
  my-voice/
    wavs/                       mono wav clips (any sample rate; resampled to 22.05 kHz)
    metadata_train_split.txt    audio_file|text|speaker_name   (header line first)
    metadata_eval.txt           same format
  ```

  `audio_file` is relative to the dataset folder, e.g. `wavs/clip_0001.wav`.
  `metadata_train.csv` / `metadata_eval.csv` are also picked up automatically.

## Run it on a rented Linux GPU

```bash
git clone https://github.com/tanfarou/XTTS-V2-Trainer.git
cd XTTS-V2-Trainer
bash setup_linux.sh
source .venv/bin/activate

# dataset: one tar in a private Hugging Face dataset repo
huggingface-cli login
huggingface-cli download YOUR_USER/YOUR_DATASET_REPO my-voice.tar --repo-type dataset --local-dir data
tar -xf data/my-voice.tar -C data

# train inside tmux so a dropped SSH session does not stop it
tmux new -s train
python train_xtts.py --dataset data/my-voice --base-model base/xttsv2_2.0.2 --download-base \
    --name my-voice --epochs 10 --batch-size 4
```

`--download-base` fetches the public XTTS 2.0.2 base from `coqui/XTTS-v2`. To continue from
one of your own fine-tunes instead, put its folder on the box and point `--base-model` at it.

## What comes out

```
out/
  models/my-voice-e01 ... e10   one AllTalk-ready folder per epoch (about 2 GB each)
  samples/e01 ... e10           the test sentences spoken by each epoch, plus reference_0.wav
  progress.csv                  losses, step time and peak VRAM per epoch
  trainer/                      Coqui trainer log and TensorBoard events
```

Listen to `samples/` to choose epochs. The lowest eval loss is usually not the best-sounding
epoch, so compare by ear. Copy a chosen `models/<name>-eNN` folder into AllTalk's `models/`.

To bring models home, push the ones you want to a private model repo from the GPU box and
download them on your PC:

```bash
huggingface-cli upload YOUR_USER/YOUR_MODEL_REPO out/models/my-voice-e06 my-voice-e06 --private
```

Try a model on the box first:

```bash
python test_model.py --model out/models/my-voice-e06 --ref out/samples/reference_0.wav --text "Hello there."
```

## Options worth knowing

| Option | Default | Notes |
|---|---|---|
| `--epochs` | 10 | One "epoch" is as many random draws as there are clips |
| `--batch-size` | 4 | Bigger batches need more VRAM; check `peak_vram_gb` in `progress.csv` |
| `--lr` | 5e-6 | Constant learning rate |
| `--max-audio-seconds` | 17 | Longer clips are skipped (AllTalk's default was 11) |
| `--tags` | keep | `[laugh]`-style tags: `keep`, `strip` from the text, or `drop` tagged clips |
| `--save-every`, `--save-from` | 1, 1 | Which epochs to save; the last one is always saved |
| `--speaker-ref` | auto | Reference wav for the test sentences |
| `--test-sentences-file` | built-in | One sentence per line |
| `--full-checkpoints` | off | Also keep Coqui's 5.3 GB resumable checkpoints |
| `--limit-train`, `--limit-eval` | off | Use the first N clips, for a quick smoke test |

Sound tags are not in the XTTS vocabulary. With `--tags keep` a tag such as `[laugh]` reaches
the model as `[UNK] laugh [UNK]`; the vocabulary is unchanged, so the result stays
merge-compatible with other XTTS 2.0.2 fine-tunes.

## Run it on Windows

Use any Python 3.11 environment that already has the pinned packages, for example AllTalk's own:

```powershell
E:\path\to\alltalk_tts\alltalk_environment\env\python.exe train_xtts.py --dataset D:\data\my-voice --base-model E:\path\to\alltalk_tts\models\xttsv2_2.0.2 --name my-voice
```

## Credits and licences

The training recipe follows [AllTalk TTS](https://github.com/erew123/alltalk_tts)'s
`finetune.py` (AGPL-3.0), which builds on Coqui's XTTS fine-tuning recipe (MPL-2.0).
XTTS v2 model weights are under the Coqui Public Model License.
