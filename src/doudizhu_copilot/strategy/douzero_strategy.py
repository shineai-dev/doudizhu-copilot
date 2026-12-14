from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path

import torch

from doudizhu_copilot.interfaces import StrategyEngine
from doudizhu_copilot.models import (
    BidAdvice,
    GameState,
    MoveOption,
    MoveRecommendation,
    Rank,
    Role,
    Seat,
)
from doudizhu_copilot.rules import generate_legal_moves
from doudizhu_copilot.strategy.bidding import evaluate_bid_heuristic
from doudizhu_copilot.strategy.douzero_model import (
    FarmerLstmModel,
    LandlordLstmModel,
    encode_state_batch,
)


class StrategyError(RuntimeError):
    """Raised when a strategy engine cannot run inference."""


class DouZeroStrategy(StrategyEngine):
    """CPU-friendly DouZero strategy engine supporting landlord and farmer roles."""

    def __init__(
        self,
        weights_dir: str | Path = "weights/douzero",
        top_k: int = 3,
        device: str = "cpu",
    ) -> None:
        self.weights_dir = Path(weights_dir)
        self.top_k = max(1, int(top_k))
        self.device = torch.device(device)
        self._models: dict[Role, torch.nn.Module] = {}

    def _load_model(self, role: Role) -> torch.nn.Module:
        if role in self._models:
            return self._models[role]

        ckpt_name = f"{role.value}.ckpt"
        ckpt_path = self.weights_dir / ckpt_name
        if not ckpt_path.exists():
            raise StrategyError(
                f"DouZero weights file not found: {ckpt_path}. "
                "Download official DouZero WP weights (`landlord.ckpt`, `landlord_down.ckpt`, "
                "`landlord_up.ckpt`) from https://github.com/kwai/DouZero#pretrained-models "
                f"into `{self.weights_dir}`."
            )

        model: torch.nn.Module = LandlordLstmModel() if role == Role.LANDLORD else FarmerLstmModel()
        state_dict = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        self._models[role] = model
        return model

    def evaluate_bid(self, hand: Sequence[Rank]) -> BidAdvice:
        return evaluate_bid_heuristic(hand)

    @staticmethod
    def _raw_to_win_rate(raw_value: float) -> float:
        # DouZero WP predicts expected win-rate value in [-1, 1]; clamp smoothly for MSE overshoot
        return max(0.0, min(1.0, (raw_value + 1.0) / 2.0))

    def recommend(self, state: GameState) -> MoveRecommendation:
        if state.my_role is None:
            raise StrategyError("Cannot recommend move: GameState.my_role is None (landlord role unknown).")
        role = state.my_role
        target = (
            state.last_move.cards
            if (state.last_move is not None and state.last_move.seat != Seat.SELF and not state.last_move.is_pass)
            else None
        )
        legal_moves = generate_legal_moves(state.my_hand, target=target)
        if not legal_moves:
            return MoveRecommendation(best_move=(), win_rate=0.0, alternatives=(), engine_name="douzero")

        model = self._load_model(role)
        z_np, x_np = encode_state_batch(state, legal_moves)

        with torch.no_grad():
            z_t = torch.from_numpy(z_np).to(self.device)
            x_t = torch.from_numpy(x_np).to(self.device)
            scores = model(z_t, x_t).squeeze(-1).cpu().tolist()

        if isinstance(scores, float):
            scores = [scores]

        scored_options = [
            MoveOption(
                cards=move,
                win_rate=self._raw_to_win_rate(float(raw)),
                raw_score=float(raw),
            )
            for move, raw in zip(legal_moves, scores)
        ]
        scored_options.sort(key=lambda opt: opt.raw_score, reverse=True)
        top_options = tuple(scored_options[: self.top_k])
        best = top_options[0]

        return MoveRecommendation(
            best_move=best.cards,
            win_rate=best.win_rate,
            alternatives=top_options,
            engine_name="douzero",
        )
