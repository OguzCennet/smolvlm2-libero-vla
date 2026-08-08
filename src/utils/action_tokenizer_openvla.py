from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


ACTION_NAMES: tuple[str, ...] = (
    "delta_x",
    "delta_y",
    "delta_z",
    "axis_angle_delta_x",
    "axis_angle_delta_y",
    "axis_angle_delta_z",
    "gripper",
)


@dataclass(frozen=True)
class ActionTokenizerStats:
    """
    Fitted quantization statistics for the seven LIBERO action dimensions.

    Bounds should be fitted on the training split only.
    """

    lower_bounds: tuple[float, ...]
    upper_bounds: tuple[float, ...]
    num_bins: int = 256
    lower_percentile: float = 1.0
    upper_percentile: float = 99.0
    action_names: tuple[str, ...] = ACTION_NAMES

    def __post_init__(self) -> None:
        if isinstance(self.num_bins, bool) or not isinstance(
            self.num_bins, int
        ):
            raise TypeError("num_bins must be an integer")

        if self.num_bins < 2:
            raise ValueError("num_bins must be at least 2")

        if len(self.action_names) != 7:
            raise ValueError("action_names must contain seven entries")

        if len(self.lower_bounds) != 7:
            raise ValueError("lower_bounds must contain seven values")

        if len(self.upper_bounds) != 7:
            raise ValueError("upper_bounds must contain seven values")

        lower = np.asarray(self.lower_bounds, dtype=np.float64)
        upper = np.asarray(self.upper_bounds, dtype=np.float64)

        if not np.all(np.isfinite(lower)):
            raise ValueError("lower_bounds contain NaN or infinity")

        if not np.all(np.isfinite(upper)):
            raise ValueError("upper_bounds contain NaN or infinity")

        if np.any(upper <= lower):
            raise ValueError(
                "Every upper bound must be greater than its lower bound"
            )

        if not 0.0 <= self.lower_percentile < self.upper_percentile <= 100.0:
            raise ValueError(
                "Percentiles must satisfy "
                "0 <= lower_percentile < upper_percentile <= 100"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "openvla_style_shared_action_bins",
            "num_bins": self.num_bins,
            "lower_percentile": self.lower_percentile,
            "upper_percentile": self.upper_percentile,
            "action_names": list(self.action_names),
            "lower_bounds": list(self.lower_bounds),
            "upper_bounds": list(self.upper_bounds),
        }

    def save(self, path: str | Path) -> None:
        output_path = Path(path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "ActionTokenizerStats":
        input_path = Path(path).expanduser().resolve()

        if not input_path.is_file():
            raise FileNotFoundError(
                f"Action-tokenizer statistics not found: {input_path}"
            )

        with input_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        if not isinstance(payload, dict):
            raise TypeError("Statistics file must contain a JSON object")

        required = {
            "num_bins",
            "lower_percentile",
            "upper_percentile",
            "action_names",
            "lower_bounds",
            "upper_bounds",
        }
        missing = required - set(payload)

        if missing:
            raise KeyError(
                f"Statistics file is missing keys: {sorted(missing)}"
            )

        return cls(
            num_bins=int(payload["num_bins"]),
            lower_percentile=float(payload["lower_percentile"]),
            upper_percentile=float(payload["upper_percentile"]),
            action_names=tuple(str(x) for x in payload["action_names"]),
            lower_bounds=tuple(float(x) for x in payload["lower_bounds"]),
            upper_bounds=tuple(float(x) for x in payload["upper_bounds"]),
        )


class OpenVLAActionTokenizer:
    """
    Minimal OpenVLA-style tokenizer for one 7D LIBERO action.

    Continuous action:
        [dx, dy, dz, drx, dry, drz, gripper]

    Discrete output:
        [<ACT_...>, <ACT_...>, ..., <ACT_...>]  # exactly seven tokens

    A single shared vocabulary of ``num_bins`` tokens is used for all seven
    positions. The position in the seven-token output determines which action
    dimension a token refers to.

    Example:
        token position 0 -> delta_x
        token position 1 -> delta_y
        ...
        token position 6 -> gripper

    Numeric bounds remain dimension-specific.
    """

    ACTION_DIMENSION = 7
    TOKEN_PREFIX = "ACT"

    def __init__(self, stats: ActionTokenizerStats) -> None:
        self.stats = stats
        self.num_bins = stats.num_bins

        self.lower_bounds = np.asarray(
            stats.lower_bounds,
            dtype=np.float64,
        )
        self.upper_bounds = np.asarray(
            stats.upper_bounds,
            dtype=np.float64,
        )
        self.ranges = self.upper_bounds - self.lower_bounds
        self.bin_widths = self.ranges / self.num_bins

        self.token_width = max(3, len(str(self.num_bins - 1)))
        self._tokens = tuple(
            f"<{self.TOKEN_PREFIX}_{index:0{self.token_width}d}>"
            for index in range(self.num_bins)
        )
        self._token_to_bin = {
            token: index for index, token in enumerate(self._tokens)
        }

    @property
    def vocabulary_size(self) -> int:
        """
        Number of shared action tokens.

        With 256 bins, vocabulary_size == 256, not 7 * 256.
        """
        return self.num_bins

    @property
    def action_length(self) -> int:
        """One LIBERO action is represented by exactly seven tokens."""
        return self.ACTION_DIMENSION

    @property
    def tokens(self) -> tuple[str, ...]:
        return self._tokens

    @classmethod
    def fit(
        cls,
        actions: np.ndarray | Sequence[Sequence[float]],
        *,
        num_bins: int = 256,
        lower_percentile: float = 1.0,
        upper_percentile: float = 99.0,
    ) -> "OpenVLAActionTokenizer":
        """
        Fit dimension-specific percentile bounds from training actions.

        ``actions`` must have shape [N, 7].

        Fit on the training split only. Validation and test actions must not
        influence the quantization bounds.
        """
        action_array = np.asarray(actions, dtype=np.float64)

        if action_array.ndim != 2 or action_array.shape[1] != 7:
            raise ValueError(
                "actions must have shape [N, 7], received "
                f"{action_array.shape}"
            )

        if action_array.shape[0] == 0:
            raise ValueError("Cannot fit on an empty action array")

        if not np.all(np.isfinite(action_array)):
            raise ValueError("actions contain NaN or infinity")

        if isinstance(num_bins, bool) or not isinstance(num_bins, int):
            raise TypeError("num_bins must be an integer")

        if num_bins < 2:
            raise ValueError("num_bins must be at least 2")

        if not 0.0 <= lower_percentile < upper_percentile <= 100.0:
            raise ValueError(
                "Percentiles must satisfy "
                "0 <= lower_percentile < upper_percentile <= 100"
            )

        lower = np.percentile(
            action_array,
            lower_percentile,
            axis=0,
        )
        upper = np.percentile(
            action_array,
            upper_percentile,
            axis=0,
        )

        # Robust fallback for a dimension that is constant in the fitted data.
        # This is unlikely for the full LIBERO training split, but avoiding a
        # zero-width interval makes the tokenizer safe on small subsets.
        for dimension in range(cls.ACTION_DIMENSION):
            if upper[dimension] <= lower[dimension]:
                observed_min = float(action_array[:, dimension].min())
                observed_max = float(action_array[:, dimension].max())

                if observed_max > observed_min:
                    lower[dimension] = observed_min
                    upper[dimension] = observed_max
                else:
                    center = observed_min
                    half_width = max(abs(center) * 1e-3, 1e-6)
                    lower[dimension] = center - half_width
                    upper[dimension] = center + half_width

        stats = ActionTokenizerStats(
            num_bins=num_bins,
            lower_percentile=lower_percentile,
            upper_percentile=upper_percentile,
            action_names=ACTION_NAMES,
            lower_bounds=tuple(float(x) for x in lower),
            upper_bounds=tuple(float(x) for x in upper),
        )
        return cls(stats)

    @classmethod
    def from_stats_file(
        cls,
        path: str | Path,
    ) -> "OpenVLAActionTokenizer":
        return cls(ActionTokenizerStats.load(path))

    def save_stats(self, path: str | Path) -> None:
        self.stats.save(path)

    def get_tokens(self) -> list[str]:
        """Return the 256 action tokens in deterministic order."""
        return list(self._tokens)

    def quantize(
        self,
        action: np.ndarray | Sequence[float],
    ) -> np.ndarray:
        """
        Convert one continuous 7D action into seven bin indices.

        Values outside the fitted percentile bounds are clipped.
        """
        action_array = np.asarray(action, dtype=np.float64)

        if action_array.shape != (self.ACTION_DIMENSION,):
            raise ValueError(
                "action must have shape (7,), received "
                f"{action_array.shape}"
            )

        if not np.all(np.isfinite(action_array)):
            raise ValueError("action contains NaN or infinity")

        clipped = np.clip(
            action_array,
            self.lower_bounds,
            self.upper_bounds,
        )

        normalized = (
            clipped - self.lower_bounds
        ) / self.ranges

        bin_indices = np.floor(
            normalized * self.num_bins
        ).astype(np.int64)

        # Exact upper bounds produce num_bins before clipping.
        return np.clip(
            bin_indices,
            0,
            self.num_bins - 1,
        )

    def dequantize(
        self,
        bin_indices: np.ndarray | Sequence[int],
    ) -> np.ndarray:
        """
        Decode seven bin indices to the centers of their intervals.
        """
        indices = np.asarray(bin_indices)

        if indices.shape != (self.ACTION_DIMENSION,):
            raise ValueError(
                "bin_indices must have shape (7,), received "
                f"{indices.shape}"
            )

        if not np.issubdtype(indices.dtype, np.integer):
            if not np.all(np.equal(indices, np.floor(indices))):
                raise TypeError("bin_indices must contain integers")
            indices = indices.astype(np.int64)
        else:
            indices = indices.astype(np.int64, copy=False)

        if np.any(indices < 0) or np.any(indices >= self.num_bins):
            raise ValueError(
                f"bin indices must be in [0, {self.num_bins - 1}]"
            )

        return self.lower_bounds + (
            indices.astype(np.float64) + 0.5
        ) * self.bin_widths

    def encode(
        self,
        action: np.ndarray | Sequence[float],
    ) -> list[str]:
        """Convert one continuous 7D action into seven action tokens."""
        return [
            self._tokens[index]
            for index in self.quantize(action).tolist()
        ]

    def decode(
        self,
        action_tokens: Sequence[str],
    ) -> np.ndarray:
        """Convert seven action tokens back into one continuous 7D action."""
        if len(action_tokens) != self.ACTION_DIMENSION:
            raise ValueError(
                "Expected exactly seven action tokens, received "
                f"{len(action_tokens)}"
            )

        indices: list[int] = []

        for position, token in enumerate(action_tokens):
            if token not in self._token_to_bin:
                raise ValueError(
                    f"Unknown action token at position {position}: "
                    f"{token!r}"
                )
            indices.append(self._token_to_bin[token])

        return self.dequantize(indices)

    def action_text(
        self,
        action: np.ndarray | Sequence[float],
    ) -> str:
        """
        Return the seven encoded tokens as one whitespace-separated target.
        """
        return " ".join(self.encode(action))

    def parse_action_text(self, text: str) -> np.ndarray:
        """
        Decode a whitespace-separated seven-token model output.
        """
        tokens = text.strip().split()
        return self.decode(tokens)

    def add_tokens_to_hf_tokenizer(self, hf_tokenizer: Any) -> list[int]:
        """
        Register action tokens as indivisible special tokens.

        The caller must resize the model embeddings afterwards:

            added_ids = action_tokenizer.add_tokens_to_hf_tokenizer(tokenizer)
            model.resize_token_embeddings(len(tokenizer))

        Returns the token IDs in bin order.
        """
        if not hasattr(hf_tokenizer, "add_special_tokens"):
            raise TypeError(
                "hf_tokenizer must provide add_special_tokens()"
            )

        hf_tokenizer.add_special_tokens(
            {
                "additional_special_tokens": list(self._tokens),
            }
        )

        token_ids = hf_tokenizer.convert_tokens_to_ids(
            list(self._tokens)
        )

        if len(token_ids) != self.num_bins:
            raise RuntimeError(
                "Unexpected number of action token IDs returned"
            )

        if len(set(int(token_id) for token_id in token_ids)) != self.num_bins:
            raise RuntimeError(
                "Action tokens did not map to unique tokenizer IDs"
            )

        unknown_id = getattr(hf_tokenizer, "unk_token_id", None)
        if unknown_id is not None and any(
            int(token_id) == int(unknown_id)
            for token_id in token_ids
        ):
            raise RuntimeError(
                "At least one action token mapped to the unknown token"
            )

        return [int(token_id) for token_id in token_ids]


def collect_actions(
    dataset: Iterable[dict[str, Any]],
) -> np.ndarray:
    """
    Collect ``sample["action"]`` from a frame-level training dataset.

    This helper is intentionally simple. For very large datasets, fitting
    percentiles from the underlying column directly is more memory-efficient.
    """
    rows: list[np.ndarray] = []

    for sample_index, sample in enumerate(dataset):
        if "action" not in sample:
            raise KeyError(
                f"Dataset sample {sample_index} has no 'action' field"
            )

        action = sample["action"]

        if hasattr(action, "detach"):
            action = action.detach().cpu().numpy()

        action_array = np.asarray(action, dtype=np.float64)

        if action_array.shape != (7,):
            raise ValueError(
                f"Sample {sample_index} action has shape "
                f"{action_array.shape}, expected (7,)"
            )

        rows.append(action_array)

    if not rows:
        raise ValueError("Dataset contains no actions")

    return np.stack(rows, axis=0)


def _smoke_test() -> None:
    rng = np.random.default_rng(42)

    # Synthetic data only for validating encode/decode behavior.
    train_actions = rng.uniform(-1.0, 1.0, size=(1000, 7))

    tokenizer = OpenVLAActionTokenizer.fit(
        train_actions,
        num_bins=256,
        lower_percentile=1.0,
        upper_percentile=99.0,
    )

    action = np.asarray(
        [0.02, -0.01, 0.03, 0.00, 0.01, -0.02, 1.0],
        dtype=np.float64,
    )

    tokens = tokenizer.encode(action)
    decoded = tokenizer.decode(tokens)

    print("Vocabulary size:", tokenizer.vocabulary_size)
    print("Action length:", tokenizer.action_length)
    print("Tokens:", " ".join(tokens))
    print("Decoded action:", decoded.tolist())
    print("Absolute error:", np.abs(decoded - action).tolist())


if __name__ == "__main__":
    _smoke_test()
