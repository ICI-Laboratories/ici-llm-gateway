"""Estimate a safe share of the chat engine's unified KV pool for admission."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ChatTokenBudget:
    pool_tokens: int
    shared_output_tokens: int
    burst_output_tokens: int

    def __post_init__(self):
        if not 0 < self.shared_output_tokens <= self.burst_output_tokens < self.pool_tokens:
            raise ValueError("Chat output budgets must satisfy 0 < shared <= burst < pool")

    def grant(self, *, prompt_tokens: int, requested_output: int | None,
              reserved_tokens: int, demanding_apps: int) -> int:
        """Return the output allowance, or zero if this request should wait.

        The controller reserves prompt plus granted output before waking the
        caller. Estimates are deliberately advisory for a lone oversized input:
        the engine owns its tokenizer, image processing and final context check.
        """
        if prompt_tokens < 0 or not 0 <= reserved_tokens <= self.pool_tokens or demanding_apps < 1:
            raise ValueError("Invalid chat admission state")
        requested = self.shared_output_tokens if requested_output is None else requested_output
        if requested < 1:
            raise ValueError("Requested output must be positive")
        baseline = min(requested, self.shared_output_tokens)
        available = self.pool_tokens - reserved_tokens - prompt_tokens
        if available < baseline:
            return 0 if reserved_tokens else baseline
        share = max(self.shared_output_tokens, self.burst_output_tokens // demanding_apps)
        return min(requested, available, share)
