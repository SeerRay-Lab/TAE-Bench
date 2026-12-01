"""Download pinned model snapshots into /models and record their commits in /models/manifest.json.

First run resolves the current commit of each repository and pins it; later runs re-use the pinned commit,
so every benchmark run loads byte-identical weights. Run inside the teb-tools container:

    docker compose run --rm teb-tools python -m teb_tools.scripts.download_models
"""

import json
import time

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from teb_tools.core import config
from teb_tools.core.models import MANIFEST, MODEL_REPOS, manifest

# Weights we never load: alternative formats and auxiliary heads.
IGNORE = ["*.onnx", "onnx/*", "*.h5", "*.msgpack", "*.ot", "*.tflite", "flax_model*", "tf_model*", "imgs/*",
          "*.jpg", "*.png", "colbert_linear.pt", "sparse_linear.pt", "coreml/*", "openvino/*"]


def main() -> None:
    api = HfApi()
    pinned = manifest()
    for tool_name, repo in MODEL_REPOS.items():
        revision = pinned.get(repo, {}).get("revision") or api.model_info(repo).sha
        files = api.list_repo_files(repo, revision=revision)
        ignore = list(IGNORE)
        if any(f.endswith(".safetensors") for f in files):
            ignore.append("*.bin")  # prefer safetensors when both exist
        started = time.time()
        path = snapshot_download(repo, revision=revision, cache_dir=config.MODEL_DIR / "hf", ignore_patterns=ignore)
        pinned[repo] = {"revision": revision, "tool": tool_name, "path": path,
                        "downloaded_at": pinned.get(repo, {}).get("downloaded_at") or time.strftime("%Y-%m-%d")}
        print(f"{repo}@{revision[:10]} -> {path} ({time.time() - started:.0f}s)", flush=True)
        _write(pinned)

    # DePlot's image processor renders its prompt header with this font (the file transformers fetches on first use).
    hf_hub_download("ybelkada/fonts", "Arial.TTF")

    # Beat This! checkpoint is fetched through torch.hub into TORCH_HOME.
    from beat_this.inference import Audio2Beats

    Audio2Beats(checkpoint_path="final0", device="cpu", dbn=False)
    pinned["CPJKU/beat_this"] = {"revision": "final0", "tool": "audio_beat", "source": "beat_this torch.hub checkpoint"}
    _write(pinned)
    print(f"manifest written to {MANIFEST}")


def _write(pinned: dict) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(pinned, indent=2))


if __name__ == "__main__":
    main()
