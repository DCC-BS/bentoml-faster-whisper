"""Pre-download the default models into the Hugging Face cache.

Run at Docker build time so the image ships with the weights and the first request
needs no network round-trip. The whisper download goes through
``faster_whisper.download_model``; the pyannote repository is fetched with
``snapshot_download`` and then instantiated from that local snapshot.

Every model is fetched at a pinned commit (``WHISPER_MODEL_REVISION``,
``PYANNOTE_REVISION``), so the image holds exactly the files the model SBOM names
(``models-sbom`` in the Dockerfile). The runtime loads the models by name, which the Hub
cache resolves through ``refs/main``; a download at a commit hash does not write that
ref, so it is written here.

The cache must hold nothing but the pinned repositories: a model pulled in from anywhere
else would be missing from the SBOM, so the build stops if one shows up.

``HF_TOKEN`` is required only for the gated pyannote repo — without it the whisper
model is still cached and pyannote is skipped (a warning, not an error), so a build
without the secret still succeeds.
"""

import os
import sys
from pathlib import Path

WHISPER_REPO = os.environ["WHISPER_MODEL_REPO"]
WHISPER_REVISION = os.environ["WHISPER_MODEL_REVISION"]
PYANNOTE_REPO = "pyannote/speaker-diarization-community-1"


def _pin_main(snapshot: str, revision: str) -> None:
    """Point refs/main at the downloaded commit, as the Hub does for a branch download."""
    refs = Path(snapshot).parents[1] / "refs"
    refs.mkdir(exist_ok=True)
    (refs / "main").write_text(revision)


def _cache_dir_name(repo: str) -> str:
    return "models--" + repo.replace("/", "--")


def main() -> None:
    from faster_whisper import download_model
    from faster_whisper.utils import _MODELS

    model = os.getenv("DEFAULT_WHISPER_MODEL", "large-v2")
    # The service loads WhisperModel(<alias>); the SBOM names WHISPER_MODEL_REPO. They must be
    # the same repository.
    if _MODELS.get(model, model) != WHISPER_REPO:
        sys.exit(f"DEFAULT_WHISPER_MODEL={model} is {_MODELS.get(model, model)}, not WHISPER_MODEL_REPO={WHISPER_REPO}")
    print(f"Downloading Whisper model: {WHISPER_REPO}@{WHISPER_REVISION}", flush=True)
    _pin_main(download_model(WHISPER_REPO, revision=WHISPER_REVISION), WHISPER_REVISION)
    expected = {_cache_dir_name(WHISPER_REPO)}

    raw_token = os.getenv("HF_TOKEN")
    token = raw_token.strip() if raw_token else None
    if not token:
        print("HF_TOKEN not set; skipping pyannote pre-download", flush=True)
    else:
        from huggingface_hub import snapshot_download
        from pyannote.audio import Pipeline

        revision = os.environ["PYANNOTE_REVISION"]
        print(f"Downloading {PYANNOTE_REPO}@{revision}", flush=True)
        snapshot = snapshot_download(PYANNOTE_REPO, revision=revision, token=token)
        _pin_main(snapshot, revision)
        expected.add(_cache_dir_name(PYANNOTE_REPO))

        # Instantiating from the local snapshot proves it is complete and fetches nothing else
        # (its segmentation and embedding models sit in the same repository).
        pipeline = Pipeline.from_pretrained(Path(snapshot) / "config.yaml", token=token)
        if pipeline is None:
            print("Failed to instantiate pyannote pipeline during pre-download", file=sys.stderr, flush=True)
            sys.exit(1)

    cached = {path.name for path in (Path(os.environ["HF_HOME"]) / "hub").glob("models--*")}
    if cached != expected:
        sys.exit(f"The cache holds {sorted(cached)}, expected {sorted(expected)}: the SBOM would not list all models")


if __name__ == "__main__":
    main()
