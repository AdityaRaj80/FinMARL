"""Download the exact configured FinBERT revision into the ignored local model directory."""

from pathlib import Path

import yaml
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]


def main():
    cfg = yaml.safe_load((ROOT / "configs/news.yaml").read_text())["finbert"]
    info = HfApi().model_info(cfg["model"], revision=cfg["revision"])
    if info.sha != cfg["revision"]:
        raise ValueError("Hub revision differs from the frozen configuration")
    names = {f.rfilename for f in info.siblings}
    weight = "model.safetensors" if "model.safetensors" in names else "pytorch_model.bin"
    destination = ROOT / "data/models/finbert"
    snapshot_download(cfg["model"], revision=cfg["revision"], local_dir=destination,
                      allow_patterns=[weight, "config.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json", "README.md"])
    (destination / "revision.txt").write_text(cfg["revision"])
    print(f"Downloaded {cfg['model']} at {info.sha}")


if __name__ == "__main__":
    main()
