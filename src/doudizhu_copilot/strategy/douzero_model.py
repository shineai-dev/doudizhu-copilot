from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
import urllib.request

import numpy as np
import torch
from torch import nn

from doudizhu_copilot.models import GameState, PlayRecord, Rank, Role, Seat

# Standard 54-card column mapping used by DouZero (54-dim one-hot card matrix)
# Ranks 3..A (12 ranks * 4 = 48), 2 (4 -> 52), B (1 -> 53), R (1 -> 54)
_RANK_TO_COL: dict[int, int] = {
    3: 0,
    4: 1,
    5: 2,
    6: 3,
    7: 4,
    8: 5,
    9: 6,
    10: 7,
    11: 8,
    12: 9,
    13: 10,
    14: 11,
    17: 12,
}

# Official kwai/DouZero checkpoints are hosted externally (Google Drive / Baidu Netdisk)
# rather than in Git; pass custom mirror URLs to `download_pretrained_weights(weights_dir, urls=...)`
# or place `landlord.ckpt`, `landlord_down.ckpt`, `landlord_up.ckpt` in `weights/douzero/`.
DOUZERO_REQUIRED_FILES: tuple[str, ...] = (
    "landlord.ckpt",
    "landlord_down.ckpt",
    "landlord_up.ckpt",
)


class LandlordLstmModel(nn.Module):
    """Exact DouZero Landlord network architecture (z: (B, 5, 162), x: (B, 373))."""

    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(162, 128, batch_first=True)
        self.dense1 = nn.Linear(373 + 128, 512)
        self.dense2 = nn.Linear(512, 512)
        self.dense3 = nn.Linear(512, 512)
        self.dense4 = nn.Linear(512, 512)
        self.dense5 = nn.Linear(512, 512)
        self.dense6 = nn.Linear(512, 1)

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(z)
        lstm_out = lstm_out[:, -1, :]
        h = torch.cat([lstm_out, x], dim=-1)
        h = torch.relu(self.dense1(h))
        h = torch.relu(self.dense2(h))
        h = torch.relu(self.dense3(h))
        h = torch.relu(self.dense4(h))
        h = torch.relu(self.dense5(h))
        return self.dense6(h)


class FarmerLstmModel(nn.Module):
    """Exact DouZero Farmer network architecture (z: (B, 5, 162), x: (B, 484))."""

    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(162, 128, batch_first=True)
        self.dense1 = nn.Linear(484 + 128, 512)
        self.dense2 = nn.Linear(512, 512)
        self.dense3 = nn.Linear(512, 512)
        self.dense4 = nn.Linear(512, 512)
        self.dense5 = nn.Linear(512, 512)
        self.dense6 = nn.Linear(512, 1)

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(z)
        lstm_out = lstm_out[:, -1, :]
        h = torch.cat([lstm_out, x], dim=-1)
        h = torch.relu(self.dense1(h))
        h = torch.relu(self.dense2(h))
        h = torch.relu(self.dense3(h))
        h = torch.relu(self.dense4(h))
        h = torch.relu(self.dense5(h))
        return self.dense6(h)


def cards_to_54(cards: Sequence[Rank] | Counter[Rank]) -> np.ndarray:
    """Encode cards into DouZero's 54-element binary vector."""
    counts = cards if isinstance(cards, Counter) else Counter(cards)
    vec = np.zeros(54, dtype=np.float32)
    for rank, cnt in counts.items():
        if cnt <= 0:
            continue
        cid = rank.douzero_id()
        if cid == 20:
            vec[52] = 1.0
        elif cid == 30:
            vec[53] = 1.0
        else:
            col = _RANK_TO_COL[cid]
            for k in range(min(4, cnt)):
                vec[col * 4 + k] = 1.0
    return vec


def _one_hot_count(count: int, max_cards: int) -> np.ndarray:
    vec = np.zeros(max_cards, dtype=np.float32)
    if 1 <= count <= max_cards:
        vec[count - 1] = 1.0
    return vec


def _one_hot_bombs(num_bombs: int) -> np.ndarray:
    vec = np.zeros(15, dtype=np.float32)
    vec[min(14, max(0, num_bombs))] = 1.0
    return vec


def _count_bombs(history: Sequence[PlayRecord]) -> int:
    total = 0
    for rec in history:
        if len(rec.cards) == 4 and len(set(rec.cards)) == 1:
            total += 1
        elif len(rec.cards) == 2 and set(rec.cards) == {Rank.BLACK_JOKER, Rank.RED_JOKER}:
            total += 1
    return total


def _encode_action_history_z(history: Sequence[PlayRecord]) -> np.ndarray:
    """Encode last 15 actions into (5, 162) tensor (5 steps x 3 actions x 54)."""
    recent = list(history[-15:])
    padded: list[np.ndarray] = [np.zeros(54, dtype=np.float32) for _ in range(15 - len(recent))]
    padded.extend(cards_to_54(rec.cards) for rec in recent)
    return np.stack(padded, axis=0).reshape(5, 162)


def _played_by_seat(history: Sequence[PlayRecord], seat: Seat) -> Counter[Rank]:
    c: Counter[Rank] = Counter()
    for rec in history:
        if rec.seat == seat and not rec.is_pass:
            c.update(rec.cards)
    return c


def _last_move_by_seat(history: Sequence[PlayRecord], seat: Seat) -> tuple[Rank, ...]:
    for rec in reversed(history):
        if rec.seat == seat:
            return rec.cards
    return ()


def encode_state_batch(
    state: GameState,
    legal_actions: Sequence[tuple[Rank, ...]],
) -> tuple[np.ndarray, np.ndarray]:
    """Encode (z_batch, x_batch) for all legal candidate actions."""
    n = len(legal_actions)
    if state.my_role is None:
        raise ValueError("GameState.my_role must be set before encoding DouZero features.")
    role = state.my_role
    my_hand_vec = cards_to_54(state.my_hand)
    other_hand_vec = cards_to_54(state.remaining_cards)
    is_free_lead = (
        state.last_move is None
        or state.last_move.seat == Seat.SELF
        or state.last_move.is_pass
    )
    last_move_vec = cards_to_54(() if is_free_lead else state.last_move.cards)
    bomb_vec = _one_hot_bombs(_count_bombs(state.play_history))
    z_single = _encode_action_history_z(state.play_history)

    if role == Role.LANDLORD:
        # Matches kwai/DouZero landlord feature order: up (LEFT) then down (RIGHT)
        up_played = cards_to_54(_played_by_seat(state.play_history, Seat.LEFT))
        down_played = cards_to_54(_played_by_seat(state.play_history, Seat.RIGHT))
        up_cnt = _one_hot_count(state.hand_counts.get(Seat.LEFT, 17), 17)
        down_cnt = _one_hot_count(state.hand_counts.get(Seat.RIGHT, 17), 17)
        base_x = np.concatenate(
            [my_hand_vec, other_hand_vec, last_move_vec, up_played, down_played, up_cnt, down_cnt, bomb_vec]
        )  # 54*5 + 17 + 17 + 15 = 319 -> +54 action = 373
    else:
        ll_seat = state.landlord_seat or (Seat.LEFT if role == Role.LANDLORD_DOWN else Seat.RIGHT)
        teammate_seat = Seat.RIGHT if ll_seat == Seat.LEFT else Seat.LEFT
        ll_played = cards_to_54(_played_by_seat(state.play_history, ll_seat))
        tm_played = cards_to_54(_played_by_seat(state.play_history, teammate_seat))
        ll_last = cards_to_54(_last_move_by_seat(state.play_history, ll_seat))
        tm_last = cards_to_54(_last_move_by_seat(state.play_history, teammate_seat))
        ll_cnt = _one_hot_count(state.hand_counts.get(ll_seat, 20), 20)
        tm_cnt = _one_hot_count(state.hand_counts.get(teammate_seat, 17), 17)
        base_x = np.concatenate(
            [my_hand_vec, other_hand_vec, ll_played, tm_played, last_move_vec, ll_last, tm_last, ll_cnt, tm_cnt, bomb_vec]
        )  # 54*7 + 20 + 17 + 15 = 430 -> +54 action = 484

    action_vecs = np.stack([cards_to_54(act) for act in legal_actions], axis=0)
    x_batch = np.concatenate([np.repeat(base_x[None, :], n, axis=0), action_vecs], axis=1).astype(np.float32)
    z_batch = np.repeat(z_single[None, :, :], n, axis=0).astype(np.float32)
    return z_batch, x_batch


def download_pretrained_weights(
    weights_dir: str | Path,
    urls: dict[str, str] | None = None,
) -> list[Path]:
    """Download DouZero checkpoints from user-provided mirror URLs with atomic writes."""
    if not urls:
        raise RuntimeError(
            "Official kwai/DouZero checkpoints are hosted on Google Drive / Baidu Netdisk (not GitHub raw). "
            "Download `landlord.ckpt`, `landlord_down.ckpt`, and `landlord_up.ckpt` from "
            "https://github.com/kwai/DouZero#pretrained-models into `weights/douzero/`, "
            "or pass `urls={filename: direct_url}` to download_pretrained_weights()."
        )
    target_dir = Path(weights_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for filename in DOUZERO_REQUIRED_FILES:
        if filename not in urls:
            raise ValueError(f"Missing mirror URL for {filename}")
        dest = target_dir / filename
        if not dest.exists():
            tmp_dest = target_dir / f".{filename}.tmp"
            urllib.request.urlretrieve(urls[filename], tmp_dest)
            tmp_dest.replace(dest)
        saved.append(dest)
    return saved
