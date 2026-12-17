"""Train or fine-tune the VoiceFixer analysis generator on aligned speech.

The vocoder stays frozen. This script uses paired data and L1 losses without
a discriminator. The ALL_GSR results in docs/voicefixer refer to the original
pretrained checkpoint. Keep this test set out of training and validation.

Setup from the repository root (Python 3.12, Linux or macOS):
    python -m pip install torch==2.6.0 voicefixer==0.1.3 torchlibrosa==0.1.0 librosa==0.10.2.post1 numpy==1.26.4 soundfile==0.14.0 soxr==1.2.0
    mkdir -p checkpoints
    curl -fL https://zenodo.org/records/5600188/files/vf.ckpt -o checkpoints/vf.ckpt
    curl -fL https://zenodo.org/records/5469951/files/model.ckpt-1490000_trimed.pt -o checkpoints/model.ckpt-1490000_trimed.pt

Prepare disjoint train and validation CSVs with paths relative to each CSV:
    id,input,clean,speaker,denoise
    s01_01,noisy/01.wav,clean/01.wav,s01,noise_free/01.wav

Use aligned audio of equal duration (at least --seconds). The optional denoise
target is the input before additive noise. If omitted, clean is used instead.
Provide speaker IDs to check speaker separation. Audio is mixed to mono and
resampled to 44.1 kHz. Keep data and checkpoints local.

Example:
    python scripts/train_voicefixer.py --train data/train.csv --val data/val.csv --out checkpoints/run1

Use --init scratch for random generator weights (the package still needs both
files at import). Use --resume and increase --epochs to continue from last.pt.
best.pt stores the generator with the lowest validation log-mel L1 loss.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

RATE = 44100
WEIGHTS = {
    'analysis_module/checkpoints/vf.ckpt': '748411b70089cadf34a6c11054f95f3a454e614af562c23b13a82f6cb413109f',
    'synthesis_module/44100/model.ckpt-1490000_trimed.pt': '9410d0b528c10a251ae947bd299d1939b0b3247df680c81c4164e94f5d87dc45',
}


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def setup():
    # Keep the official package's automatic cache local to this project.
    root = Path('checkpoints', '.vfhome').resolve()
    for key, sha in WEIGHTS.items():
        src = Path('checkpoints', Path(key).name).resolve()
        if digest(src) != sha:
            raise ValueError(f'Bad checkpoint {src}')
        dst = root/'.cache/voicefixer'/key
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.symlink_to(src)
        if dst.resolve() != src:
            raise ValueError(dst)
    os.environ['HOME'] = str(root)


def read(path, rate=RATE):
    x, sr = sf.read(path, dtype='float32', always_2d=True)
    x = x.mean(axis=1)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError(path)
    return x if sr == rate else soxr.resample(x, sr, rate, quality='HQ')


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows or len({r.get("id") for r in rows}) != len(rows):
        raise ValueError(f"{path}: empty CSV or duplicate identifiers")
    for row in rows:
        if not all(row.get(k) for k in ("id", "input", "clean")):
            raise ValueError(f"{path}: require id,input,clean")
        for key in ("input", "clean", "denoise"):
            if not row.get(key):
                continue
            p = (path.parent / row[key]).resolve(strict=True)
            if "ALL_GSR" in p.parts or "TestSets" in p.parts:
                raise ValueError(f"Keep the benchmark out of training and validation: {p}")
            row[key] = p
    return rows


def check_split(train, val):
    def files(rows):
        return {r[k] for r in rows for k in ("input", "clean", "denoise") if r.get(k)}
    if files(train) & files(val):
        raise ValueError("An audio path occurs in both splits")
    for key in ("id", "speaker"):
        one, two = ({r[key] for r in rows if r.get(key)} for rows in (train, val))
        if one & two:
            raise ValueError(f"Shared {key} in train and validation")


class Segments(Dataset):
    """Use one aligned crop per recording per epoch. Validation uses the center."""
    def __init__(self, rows, length, seed, epoch=None):
        self.rows, self.length = rows, length
        self.seed, self.epoch = seed, epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        x, y = read(r["input"]), read(r["clean"])
        # Optional reference after bandwidth/reverb processing but before additive noise.
        z = read(r["denoise"]) if r.get("denoise") else y
        n = min(len(x), len(y), len(z))
        if max(len(x), len(y), len(z)) - n > 3 or n < self.length:
            raise ValueError(f"{r['id']}: unequal durations or shorter than --seconds")
        if self.epoch is None:
            start = (n - self.length) // 2
        else:
            rng = np.random.default_rng([self.seed, self.epoch, index])
            start = int(rng.integers(n - self.length + 1))
        return torch.from_numpy(np.stack([a[start : start + self.length] for a in (x, y, z)]))


def loss_terms(model, batch):
    x, ref, noise_free = batch.split(1, dim=1)
    with torch.no_grad():
        spec, mel = model.pre(x)
        target = model.pre(ref)[1].clamp_min(1e-8).log10()
        denoise_target = model.pre(noise_free)[1]
    out = model(spec, mel)
    # The package detaches the denoiser output before passing it to the U-Net.
    # An explicit second loss supplies the gradient to the denoiser.
    return F.l1_loss(out["mel"], target), F.l1_loss(out["clean"], denoise_target)


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.generator.train(training)
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    with torch.set_grad_enabled(training):
        for batch in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            logmel, denoise = loss_terms(model, batch.to(device, non_blocking=True))
            loss = logmel + denoise
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.generator.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
            totals += torch.stack((logmel.detach(), denoise.detach())) * len(batch)
    a, b = (totals / len(loader.dataset)).tolist()
    return dict(logmel=a, denoise=b, total=a + b)


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--init", choices=["pretrained", "scratch"], default="pretrained")
    parser.add_argument("--resume", action="store_true", help="Continue from OUT/last.pt")
    parser.add_argument("--epochs", type=int, default=20, help="Total including completed epochs")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=3.)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if (args.seconds < 1 or not math.isfinite(args.seconds) or args.batch_size < 1
            or args.epochs < 1 or args.workers < 0 or args.seed < 0
            or not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("Use positive settings, --seconds >= 1 and nonnegative workers/seed")
    train, val = load_rows(args.train), load_rows(args.val)
    check_split(train, val)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(out.iterdir()):
        parser.error("Choose an empty --out or pass --resume")
    config = dict(init=args.init, lr=args.lr, seed=args.seed, batch_size=args.batch_size,
                  seconds=args.seconds, rate=RATE, train_sha=digest(args.train), val_sha=digest(args.val))
    torch.manual_seed(args.seed)
    setup()  # Check the two original files before importing the package.
    import voicefixer
    from voicefixer.restorer.model import VoiceFixer as AnalysisModel
    if args.init == "scratch":
        model = AnalysisModel(channels=2, sample_rate=RATE)
    else:
        model = voicefixer.VoiceFixer()._model
    model.eval().requires_grad_(False)
    model.generator.requires_grad_(True)
    # Only analysis and fixed spectral transforms are needed on the accelerator.
    for layer in (model.f_helper, model.mel, model.generator):
        layer.to(args.device)
    opt = torch.optim.Adam(model.generator.parameters(), lr=args.lr, betas=(0.5, 0.999),
                           amsgrad=True, foreach=False)
    history, best = [], math.inf
    if args.resume:
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=True, mmap=True)
        if state["config"] != config:
            parser.error("Training configuration or input CSV changed")
        model.generator.load_state_dict(state["generator"], strict=True)
        opt.load_state_dict(state["optimizer"])
        history, best = state["history"], state["best"]
        del state
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Train {len(train)}, val {len(val)}, device {args.device}, init {args.init}", flush=True)
    length = round(RATE * args.seconds)
    for epoch in range(len(history) + 1, args.epochs + 1):
        torch.manual_seed(args.seed + epoch)

        def loader(rows, training):
            ds = Segments(rows, length, args.seed, epoch if training else None)
            return DataLoader(ds, batch_size=args.batch_size, shuffle=training,
                              num_workers=args.workers, pin_memory=args.device == "cuda",
                              generator=torch.Generator().manual_seed(args.seed + epoch))

        train_stats = run_epoch(model, loader(train, True), args.device, opt)
        val_stats = run_epoch(model, loader(val, False), args.device)
        record = dict(epoch=epoch, train=train_stats, validation=val_stats)
        history.append(record)
        print(json.dumps(record), flush=True)
        if val_stats["logmel"] < best:
            best = val_stats["logmel"]
            save(model.generator.state_dict(), out / "best.pt")
        save(dict(generator=model.generator.state_dict(), optimizer=opt.state_dict(),
                  config=config, history=history, best=best), out / "last.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    main()
