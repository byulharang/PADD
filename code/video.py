"""Extract the four per-video statistics consumed by PADD."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchaudio
from scipy.stats import entropy

SR = 16_000
WINDOW = 0.3


def audio(path, rate):
    data, original = torchaudio.load(str(path))
    mono = data.mean(0, keepdim=True)
    return torchaudio.functional.resample(mono, original, rate)


@torch.inference_mode()
def separate(path, device):
    """Use text-only SAM Audio without span prediction or reranking."""
    from huggingface_hub import snapshot_download
    from sam_audio import SAMAudio, SAMAudioProcessor
    from sam_audio.model.config import SAMAudioConfig

    root = Path(
        snapshot_download(
            "facebook/sam-audio-base",
            revision="81f64008f9f957c2b57a45923fb5299c66e9d186",
        )
    )
    config = json.loads((root / "config.json").read_text())
    config["span_predictor"] = None
    model = SAMAudio(SAMAudioConfig(**config))
    model.load_state_dict(
        torch.load(root / "checkpoint.pt", weights_only=True, map_location="cpu")
    )
    processor = SAMAudioProcessor.from_pretrained(str(root))
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model.eval().to(device, dtype)
    rate = processor.audio_sampling_rate
    wave = audio(path, rate)
    targets, residuals = [], []
    for chunk in wave.split(25 * rate, dim=-1):
        if chunk.shape[-1] < rate:
            break
        batch = processor(audios=[chunk], descriptions=["speech"]).to(device)
        with torch.autocast(device_type=device, dtype=dtype, enabled=device == "cuda"):
            result = model.separate(batch, predict_spans=False, reranking_candidates=1)
        targets.append(result.target[0].float().cpu().flatten())
        residuals.append(result.residual[0].float().cpu().flatten())
    if not targets:
        raise ValueError("The video needs at least one second of audio.")
    return tuple(
        torchaudio.functional.resample(torch.cat(parts).clamp(-1, 1), rate, SR)
        for parts in (targets, residuals)
    )


@torch.no_grad()
def distances(path, retina, device):
    import face_alignment

    faces = face_alignment.FaceAlignment(
        face_alignment.LandmarksType.TWO_D,
        device=device,
        face_detector="retinaface",
        face_detector_kwargs={"path_to_detector": str(retina)},
    )
    hub = "intel-isl/MiDaS:master"
    depth = torch.hub.load(hub, "MiDaS_small").to(device).eval()
    transform = torch.hub.load(hub, "transforms").small_transform
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not (fps > 0):
            raise ValueError("Could not read video or frame rate.")
        i, step = 0, max(1, int(fps * WINDOW))
        while cap.grab():
            i += 1
            if (i - 1) % step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            points = faces.get_landmarks_from_image(rgb)
            if not points:
                continue
            pred = depth(transform(rgb).to(device))
            h, w = frame.shape[:2]
            d = (
                torch.nn.functional.interpolate(
                    pred.unsqueeze(1), (h, w), mode="bicubic", align_corners=False
                )[0, 0]
                .cpu()
                .numpy()
            )
            x, y = points[0][:, :2].astype(int).T
            valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            if valid.any():
                mean = d[y[valid], x[valid]].mean()
                if mean > 1e-5:
                    yield (i - 1) / fps, 1000.0 / (mean + 1e-10)
    finally:
        cap.release()


def envelope(wave):
    # Analytic signal via the discrete Hilbert transform.
    n = wave.numel()
    weights = torch.zeros(n)
    weights[0] = 1
    weights[1 : (n + 1) // 2] = 2
    if n % 2 == 0:
        weights[n // 2] = 1
    return torch.fft.ifft(torch.fft.fft(wave) * weights).abs()


def summarize(samples, speech, noise):
    env = envelope(speech)
    observations = []
    half, split = int(SR * WINDOW / 2), int(SR * 0.05)
    for t, distance in samples:
        start = int(t * SR)
        stop = min(int((t + WINDOW) * SR), len(speech), len(noise))
        # C50 uses a centered window. SNR uses the interval starting at t.
        segment = env[max(0, start - half) : start + half]
        if stop <= start or len(segment) < SR // 10:
            continue
        early = segment[:split].square().sum() + 1e-10
        late = segment[split:].square().sum() + 1e-10
        c50 = 10 * np.log10((early / late).item() + 1e-10)
        ps = speech[start:stop].square().sum().clamp_min(1e-12)
        pn = noise[start:stop].square().sum().clamp_min(1e-12)
        snr = 10 * np.log10((ps / pn).item())
        observations.append((distance, c50, snr))
    data = pd.DataFrame(observations, columns=["distance", "c50", "snr"]).dropna()
    if len(data) < 5:
        raise ValueError("Too few frames with both a detected face and aligned audio.")
    bins = pd.qcut(data.distance, 10, duplicates="drop")
    groups = [g for _, g in data.groupby(bins, observed=True) if len(g) >= 3]
    if not groups:
        raise ValueError(
            "No usable distance bins. Try a longer clip with visible speaker motion."
        )
    stats = {}
    for name in ("c50", "snr"):
        values = [g[name].to_numpy() for g in groups]
        stats[name + "_var"] = round(np.mean([np.var(x) for x in values]), 6)
        ent = [
            entropy(np.histogram(x, bins=10, density=True)[0] + 1e-10) for x in values
        ]
        stats[name + "_entropy"] = round(np.mean(ent), 4)
    return stats


def extract(path, retina, stems=None):
    if not path.is_file() or not retina.is_file():
        raise FileNotFoundError("Check the video and RetinaFace checkpoint paths.")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if stems:
        speech, noise = (audio(p, SR)[0] for p in stems)
    else:
        speech, noise = separate(path, device)
    return summarize(distances(path, retina, device), speech, noise)
