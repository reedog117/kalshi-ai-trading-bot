"""
Persistent market history store for technical analysis.

The store keeps a local, append-only history of observed market snapshots so
technical analysis can accumulate context across process restarts. When a market
is no longer tradeable, its history can be purged from memory and disk to avoid
dragging closed markets forward indefinitely.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from src.utils.logging_setup import TradingLoggerMixin


TRADEABLE_STATUSES = {"active", "open", "trading"}
NON_TRADEABLE_STATUSES = {
    "closed",
    "finalized",
    "settled",
    "expired",
    "inactive",
    "canceled",
    "cancelled",
    "halted",
    "suspended",
}


@dataclass(slots=True)
class TechnicalHistoryEntry:
    """Single observed market snapshot used by technical analysis."""

    market_id: str
    observed_at: str
    yes_price: float
    no_price: float
    volume: int
    status: str
    title: str
    category: str
    expiration_ts: Optional[int] = None
    source: str = "market_ingestion"
    tradeable: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


class TechnicalHistoryStore(TradingLoggerMixin):
    """
    Append-only technical market history with purge support.

    The store keeps a local in-memory index for fast reads and mirrors the data
    to a JSONL file so history survives restarts.
    """

    def __init__(self, history_path: str = "data/technical_history.jsonl") -> None:
        self.history_path = Path(history_path)
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()
        self._records: list[TechnicalHistoryEntry] = []
        self._records_by_market: dict[str, list[TechnicalHistoryEntry]] = {}
        self._load_from_disk()

    @staticmethod
    def is_tradeable_status(status: Optional[str]) -> bool:
        """Return True when a market status is still tradeable."""
        if not status:
            return False
        normalized = status.strip().lower()
        return normalized in TRADEABLE_STATUSES

    @staticmethod
    def is_closed_status(status: Optional[str]) -> bool:
        """Return True when a market status is explicitly closed/non-tradeable."""
        if not status:
            return False
        normalized = status.strip().lower()
        return normalized in NON_TRADEABLE_STATUSES

    def _load_from_disk(self) -> None:
        """Load existing JSONL history into memory."""
        if not self.history_path.exists():
            return

        loaded = 0
        try:
            with self.history_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                        entry = self._coerce_entry(payload)
                    except Exception as exc:  # pragma: no cover - defensive logging
                        self.logger.warning(
                            "Skipping unreadable technical history line",
                            error=str(exc),
                        )
                        continue

                    self._append_entry(entry, persist=False)
                    loaded += 1
        except Exception as exc:  # pragma: no cover - defensive logging
            self.logger.error(
                "Failed to load technical history from disk",
                path=str(self.history_path),
                error=str(exc),
            )
            return

        self.logger.info(
            "Loaded technical history from disk",
            path=str(self.history_path),
            records=loaded,
            markets=len(self._records_by_market),
        )

    def _coerce_entry(self, payload: dict[str, Any]) -> TechnicalHistoryEntry:
        """Convert a raw payload back into a TechnicalHistoryEntry."""
        metadata = payload.get("metadata") or {}
        if not isinstance(metadata, dict):
            metadata = {"raw_metadata": metadata}

        return TechnicalHistoryEntry(
            market_id=str(payload["market_id"]),
            observed_at=str(payload["observed_at"]),
            yes_price=float(payload.get("yes_price", 0.0) or 0.0),
            no_price=float(payload.get("no_price", 0.0) or 0.0),
            volume=int(payload.get("volume", 0) or 0),
            status=str(payload.get("status", "")),
            title=str(payload.get("title", "")),
            category=str(payload.get("category", "unknown")),
            expiration_ts=payload.get("expiration_ts"),
            source=str(payload.get("source", "market_ingestion")),
            tradeable=bool(payload.get("tradeable", True)),
            metadata=metadata,
        )

    def _append_entry(self, entry: TechnicalHistoryEntry, persist: bool = True) -> None:
        """Append an entry to in-memory history and optionally to disk."""
        self._records.append(entry)
        self._records_by_market.setdefault(entry.market_id, []).append(entry)
        if persist:
            self._persist_entry(entry)

    def _persist_entry(self, entry: TechnicalHistoryEntry) -> None:
        """Append a single JSONL entry to disk."""
        with self.history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(entry), separators=(",", ":")))
            handle.write("\n")

    def _rewrite_disk(self) -> None:
        """Rewrite the JSONL file from in-memory records."""
        tmp_path = self.history_path.with_suffix(self.history_path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            for entry in self._records:
                handle.write(json.dumps(asdict(entry), separators=(",", ":")))
                handle.write("\n")
        tmp_path.replace(self.history_path)

    @staticmethod
    def _normalize_snapshot(snapshot: TechnicalHistoryEntry | dict[str, Any]) -> TechnicalHistoryEntry:
        """Normalize a raw snapshot payload into a dataclass entry."""
        if isinstance(snapshot, TechnicalHistoryEntry):
            return snapshot

        metadata = snapshot.get("metadata") or {}
        if not isinstance(metadata, dict):
            metadata = {"raw_metadata": metadata}

        observed_at = snapshot.get("observed_at") or datetime.now(timezone.utc).isoformat()
        return TechnicalHistoryEntry(
            market_id=str(snapshot["market_id"]),
            observed_at=str(observed_at),
            yes_price=float(snapshot.get("yes_price", 0.0) or 0.0),
            no_price=float(snapshot.get("no_price", 0.0) or 0.0),
            volume=int(snapshot.get("volume", 0) or 0),
            status=str(snapshot.get("status", "")),
            title=str(snapshot.get("title", "")),
            category=str(snapshot.get("category", "unknown")),
            expiration_ts=snapshot.get("expiration_ts"),
            source=str(snapshot.get("source", "market_ingestion")),
            tradeable=bool(snapshot.get("tradeable", True)),
            metadata=metadata,
        )

    async def record_market_snapshots(
        self,
        snapshots: Sequence[TechnicalHistoryEntry | dict[str, Any]],
    ) -> int:
        """Persist one or more market snapshots."""
        normalized = [self._normalize_snapshot(snapshot) for snapshot in snapshots if snapshot]
        if not normalized:
            return 0

        async with self._lock:
            for entry in normalized:
                self._append_entry(entry, persist=True)

        self.logger.info(
            "Recorded technical market history",
            records=len(normalized),
            markets=len({entry.market_id for entry in normalized}),
        )
        return len(normalized)

    async def purge_market_history(self, market_id: str) -> int:
        """
        Remove all history for a market from memory and disk.

        Returns the number of purged records.
        """
        async with self._lock:
            removed = await self._purge_market_history_locked(market_id)
        return removed

    async def purge_market_histories(self, market_ids: Iterable[str]) -> int:
        """Remove all history for multiple markets from memory and disk."""
        unique_ids = {market_id for market_id in market_ids if market_id}
        if not unique_ids:
            return 0

        async with self._lock:
            removed = 0
            for market_id in unique_ids:
                removed += await self._purge_market_history_locked(market_id)
        return removed

    async def _purge_market_history_locked(self, market_id: str) -> int:
        """Internal helper to purge one market; caller must hold the lock."""
        market_records = self._records_by_market.pop(market_id, [])
        if not market_records:
            return 0

        removed = len(market_records)
        self._records = [entry for entry in self._records if entry.market_id != market_id]
        self._rewrite_disk()

        self.logger.info(
            "Purged technical market history",
            market_id=market_id,
            removed_records=removed,
            remaining_records=len(self._records),
        )
        return removed

    async def get_market_history(
        self,
        market_id: str,
        limit: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Return the in-memory history for a single market."""
        async with self._lock:
            records = list(self._records_by_market.get(market_id, []))

        if limit is not None and limit >= 0:
            records = records[-limit:]
        return [asdict(entry) for entry in records]

    async def get_market_ids(self) -> set[str]:
        """Return all market IDs with retained history."""
        async with self._lock:
            return set(self._records_by_market.keys())
