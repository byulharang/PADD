# Running PADD

[Overview](../README.md) · [Input format](../benchmark/README.md) · [Expected scores](../results/README.md)

The CPU quick start uses the frozen scaler and MLP in [padd.json](padd.json). For a new video, the extractor also needs visual models and a speech separator. Run the commands below from the repository root.

We exported the JSON weights by rerunning the archived 300 ms classifier configuration on the historical feature snapshot. We checked the export against the 173 DF24 and 329 RW predictions saved with that run. The original checkpoint used to produce the paper tables was unavailable.

The code reads C₅₀ variance before SNR variance. Section 2.3 of the paper lists them in the opposite order. The bundled scaler and weights follow the code’s feature order.

## Video setup

Use Python 3.11, Git and FFmpeg with shared libraries. The video path was tested on Linux with an RTX 3090 and cached weights. First-time setup needs network access and enough disk space for the upstream models. A CUDA GPU with bfloat16 support is recommended.

1. Request access to [SAM Audio Base](https://huggingface.co/facebook/sam-audio-base). Use your own Hugging Face login. Keep tokens out of scripts.
2. Download [Resnet50_Final.pth](https://drive.google.com/open?id=1oZRSG0ZegbVkVwUd8wUIQx8W7yfZ_ki1) using the [SpeechForensics setup instructions](https://github.com/Eleven4AI/SpeechForensics) and place it in `checkpoints/`.
3. In the active virtual environment, install the pinned video dependencies, then [SAM Audio](https://github.com/facebookresearch/sam-audio). The dependency file pins the upstream Git revisions separately.

```bash
python -m pip install -r code/video-requirements.txt
python -m pip install --no-deps git+https://github.com/facebookresearch/sam-audio.git@68b48d48fff1ad776d3afefbe634eb5f5d60ba7b
hf auth login
```

4. Install the RetinaFace adapter in a local copy of face-alignment. This fetches only the required submodule.

```bash
git clone https://github.com/Eleven4AI/SpeechForensics.git external/SpeechForensics
git -C external/SpeechForensics checkout 70ff45b801ad47bf6bdc0f6c1131f341e1ff94ee
git -C external/SpeechForensics submodule update --init preprocessing/face-alignment
cp -R external/SpeechForensics/modification/retinaface external/SpeechForensics/preprocessing/face-alignment/face_alignment/detection/
export PYTHONPATH="$PWD/external/SpeechForensics/preprocessing/face-alignment:${PYTHONPATH:-}"
```

Repeat the `export` in each new shell. Torch Hub fetches [MiDaS](https://github.com/isl-org/MiDaS) and its backbone on first use. The landmark model and text encoder also fetch pretrained weights.

## Score a video

Choose a single visible speaker with several seconds of continuous motion and a synchronized audio track. Replace `clip.mp4` with the input file.

```bash
python code/padd.py --video clip.mp4 --retina checkpoints/Resnet50_Final.pth --output outputs/clip.csv
```

With aligned speech and residual audio already available, use the same time origin as the video and supply the speech file first.

```bash
python code/padd.py --video clip.mp4 --retina checkpoints/Resnet50_Final.pth --stems speech.wav residual.wav
```

The CSV includes `padd_logit`, the raw output of the final linear layer. Its sigmoid gives `fake_score`. The output column `fake_score` ranges from 0 to 1. Higher scores favor the fake class. The paper evaluates ranking with ROC-AUC and specifies no decision threshold. Scores alone cannot verify provenance. Choose a fresh output filename for each run.

## Extraction settings

| Stage | Implementation |
|:---|:---|
| Speech separation | SAM Audio Base, prompt `speech`, one candidate, no span prediction, 25 s chunks. A trailing chunk shorter than 1 s is skipped. |
| Relative distance | First detected face, RetinaFace and 2D landmarks. Invert mean MiDaS Small depth sampled at the landmarks. |
| Alignment | Sample every `max(1, floor(0.3 × fps))` frames. Resample audio to 16 kHz. |
| Speech clarity | Use a centered 300 ms window on the Hilbert envelope. Compare the first 50 ms against the remaining energy in dB. |
| Signal-to-noise ratio | Compare speech and residual energy over the 300 ms starting at the sampled frame, in dB. |
| Aggregation | Up to 10 distance quantiles. Keep bins with at least 3 observations. Average within-bin population variance and 10-bin histogram entropy, in nats. |

The extractor skips frames without a detected face. If it finds too few measurements or no valid distance bins, it stops without a prediction. Multi-speaker clips may switch faces. Rerunning separation may change features and scores compared with archived audio.

## Train a new classifier

Use a **separate dataset authorized for training**. Keep test videos out of the training CSV. Both classes are required. Follow the [CSV schema](../benchmark/README.md) and use the same feature extraction settings for training and inference.

```bash
python code/train.py my_train.csv --alpha 1.0 --output outputs/model.json
python code/padd.py --model outputs/model.json --features my_test.csv --output outputs/test.csv
```

The trainer fits the robust scaler on complete training rows only. It writes the scaler and two dense layers as JSON. The bundled benchmark files are for evaluation.
