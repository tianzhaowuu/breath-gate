"""Local GRU quantile forecasts and independent, frozen Chronos-2 inference."""

import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from breath_gate.config import Config, Run
from breath_gate.data.records import Array
from breath_gate.models.base import Forecast, Spec, normalize, ordered, training_samples


class QuantileGRU(nn.Module):
    def __init__(self, hidden: int, horizons: int, levels: int) -> None:
        super().__init__()
        self.gru = nn.GRU(1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, horizons * levels)
        self.horizons = horizons

    def forward(self, x: Tensor) -> Tensor:
        _, hidden = self.gru(x.unsqueeze(-1))
        return self.head(hidden[-1]).reshape(len(x), self.horizons, -1)


def pinball(q: Tensor, y: Tensor, levels: Tensor) -> Tensor:
    error = y.unsqueeze(-1) - q
    return torch.maximum(levels * error, (levels - 1) * error).mean()


def weight_dir(params: Config) -> Path:
    override = os.environ.get("BREATH_CHRONOS_DIR")
    if override:
        folder = Path(override)
    else:
        from huggingface_hub import snapshot_download

        folder = Path(
            snapshot_download(
                params["model_id"],
                revision=params["revision"],
                allow_patterns=["config.json", "model.safetensors"],
            )
        )
    for name, key in (("config.json", "config_sha256"), ("model.safetensors", "weights_sha256")):
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != params[key]:
                raise ValueError(f"Unexpected Chronos-2 {name}")
    return folder


def device_for(choice: str) -> str:
    if choice != "auto":
        return choice
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Neural:
    def __init__(self, run: Run, spec: Spec, fit: bool) -> None:
        self.levels = run.cfg["models"]["quantiles"]
        self.horizons = run.cfg["signal"]["horizons"]
        self.params = params = run.cfg["neural"]
        self.floor = run.cfg["models"]["scale_floor_mm"]
        self.batch = run.cfg["models"]["batch"]
        self.name = spec.name
        torch.set_num_threads(params["cpu_threads"])
        torch.manual_seed(run.cfg["seed"])
        if self.name == "chronos":
            from chronos import Chronos2Pipeline

            self.pipe = Chronos2Pipeline.from_pretrained(
                str(weight_dir(params)),
                device_map=device_for(params["device"]),
                local_files_only=True,
            )
            self.pipe.model.eval()
            return
        self.net = QuantileGRU(params["hidden"], len(self.horizons), len(self.levels))
        path = run.root / "models" / f"{spec.tag}.pt"
        if fit:
            self.train_gru(run, spec)
            torch.save(self.net.state_dict(), path)
        else:
            self.net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        self.net.eval()

    def train_gru(self, run: Run, spec: Spec) -> None:
        # Fixed CPU recipe. Shuffle only training windows, never records across splits.
        x_all, y_all = zip(*training_samples(run, spec), strict=True)
        z, loc, scale = normalize(np.concatenate(x_all), self.floor)
        x = torch.tensor(z, dtype=torch.float32)
        y = torch.tensor((np.concatenate(y_all) - loc) / scale, dtype=torch.float32)
        levels = torch.tensor(self.levels)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.params["learning_rate"])
        rng = torch.Generator().manual_seed(run.cfg["seed"])
        for _ in range(self.params["epochs"]):
            for batch in torch.randperm(len(x), generator=rng).split(self.params["batch"]):
                opt.zero_grad()
                loss = pinball(self.net(x[batch]), y[batch], levels)
                loss.backward()
                opt.step()

    @torch.inference_mode()
    def predict(self, history: Array) -> Forecast:
        if self.name == "chronos":
            # 0.025 and 0.975 use the library's quantile interpolation.
            preds, _ = self.pipe.predict_quantiles(
                inputs=history[:, None, :].astype(np.float32),
                prediction_length=max(self.horizons),
                quantile_levels=self.levels,
                cross_learning=False,
                batch_size=self.batch,
            )
            q = torch.cat(preds, dim=0).cpu().numpy()[:, np.array(self.horizons) - 1, :]
            return ordered(q.astype(np.float64))
        z, loc, scale = normalize(history, self.floor)
        q = self.net(torch.tensor(z, dtype=torch.float32)).numpy()
        return ordered(loc[..., None] + scale[..., None] * q)
