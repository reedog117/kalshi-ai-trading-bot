import os
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest

from src.data.technical_history_store import TechnicalHistoryStore
from src.jobs.ingest import process_and_queue_markets
from src.jobs.track import run_tracking
from src.utils.database import DatabaseManager, Position
from src.utils.logging_setup import get_trading_logger


pytestmark = pytest.mark.asyncio


def _snapshot(market_id: str, status: str = "active", yes_price: float = 0.42) -> dict:
    return {
        "market_id": market_id,
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "yes_price": yes_price,
        "no_price": round(1.0 - yes_price, 3),
        "volume": 1234,
        "status": status,
        "title": f"Market {market_id}",
        "category": "crypto",
        "expiration_ts": 2000000000,
        "source": "market_ingestion",
        "tradeable": TechnicalHistoryStore.is_tradeable_status(status),
        "metadata": {"has_position": False},
    }


async def test_technical_history_persists_and_reloads(tmp_path):
    history_path = tmp_path / "technical_history.jsonl"

    store = TechnicalHistoryStore(history_path=str(history_path))
    written = await store.record_market_snapshots(
        [_snapshot("MKT-1"), _snapshot("MKT-2", yes_price=0.37)]
    )

    assert written == 2
    assert history_path.exists()
    assert len(await store.get_market_history("MKT-1")) == 1

    reloaded = TechnicalHistoryStore(history_path=str(history_path))
    mkt1_history = await reloaded.get_market_history("MKT-1")
    mkt2_history = await reloaded.get_market_history("MKT-2")

    assert len(mkt1_history) == 1
    assert len(mkt2_history) == 1
    assert mkt1_history[0]["market_id"] == "MKT-1"
    assert mkt2_history[0]["yes_price"] == 0.37


async def test_purge_market_history_removes_memory_and_disk(tmp_path):
    history_path = tmp_path / "technical_history.jsonl"
    store = TechnicalHistoryStore(history_path=str(history_path))

    await store.record_market_snapshots(
        [
            _snapshot("KEEP-1"),
            _snapshot("PURGE-1"),
            _snapshot("PURGE-1", yes_price=0.51),
        ]
    )

    removed = await store.purge_market_history("PURGE-1")
    assert removed == 2
    assert await store.get_market_history("PURGE-1") == []
    assert len(await store.get_market_history("KEEP-1")) == 1

    with history_path.open("r", encoding="utf-8") as handle:
        lines = [line for line in handle if line.strip()]

    assert len(lines) == 1
    assert "PURGE-1" not in lines[0]

    reloaded = TechnicalHistoryStore(history_path=str(history_path))
    assert await reloaded.get_market_history("PURGE-1") == []
    assert len(await reloaded.get_market_history("KEEP-1")) == 1


async def test_process_and_queue_markets_purges_closed_markets(tmp_path):
    db_path = tmp_path / "technical_history_ingest.db"
    history_path = tmp_path / "technical_history_ingest.jsonl"
    queue = AsyncMock()
    queue.put = AsyncMock()
    logger = get_trading_logger("technical_history_test")
    db_manager = DatabaseManager(db_path=str(db_path))
    await db_manager.initialize()
    store = AsyncMock(spec=TechnicalHistoryStore)
    store.record_market_snapshots = AsyncMock(return_value=1)
    store.purge_market_histories = AsyncMock(return_value=1)

    markets = [
        {
            "ticker": "ACTIVE-1",
            "title": "Active market",
            "yes_bid_dollars": 0.40,
            "yes_ask_dollars": 0.44,
            "no_bid_dollars": 0.56,
            "no_ask_dollars": 0.60,
            "volume_fp": 5000,
            "expiration_time": "2030-01-01T00:00:00Z",
            "category": "crypto",
            "status": "active",
        },
        {
            "ticker": "CLOSED-1",
            "title": "Closed market",
            "yes_bid_dollars": 0.20,
            "yes_ask_dollars": 0.22,
            "no_bid_dollars": 0.78,
            "no_ask_dollars": 0.80,
            "volume_fp": 9000,
            "expiration_time": "2030-01-01T00:00:00Z",
            "category": "crypto",
            "status": "closed",
        },
    ]

    try:
        await process_and_queue_markets(
            markets,
            db_manager,
            queue,
            existing_position_market_ids=set(),
            logger=logger,
            technical_history_store=store,
        )

        assert store.record_market_snapshots.await_count == 1
        assert store.purge_market_histories.await_count == 1
        assert queue.put.await_count == 1
        purge_args = store.purge_market_histories.await_args.args[0]
        assert "CLOSED-1" in purge_args
    finally:
        if db_path.exists():
            os.remove(db_path)


@patch("src.jobs.execute.place_profit_taking_orders", new_callable=AsyncMock)
@patch("src.jobs.execute.place_stop_loss_orders", new_callable=AsyncMock)
@patch("src.jobs.track.KalshiClient")
async def test_run_tracking_purges_closed_market_history(
    mock_kalshi_client,
    mock_stop_loss_orders,
    mock_profit_taking_orders,
    tmp_path,
):
    db_path = tmp_path / "technical_history_track.db"
    db_manager = DatabaseManager(db_path=str(db_path))
    await db_manager.initialize()

    position = Position(
        market_id="TRACK-CLOSED-1",
        side="YES",
        entry_price=0.40,
        quantity=5,
        timestamp=datetime.now(timezone.utc),
        rationale="Closed market test",
        confidence=0.75,
        live=True,
        status="open",
    )
    position_id = await db_manager.add_position(position)
    position.id = position_id

    mock_api = mock_kalshi_client.return_value
    mock_api.get_market = AsyncMock(
        return_value={"market": {"status": "closed", "result": "YES"}}
    )
    mock_api.close = AsyncMock()
    mock_profit_taking_orders.return_value = {"orders_placed": 0, "positions_processed": 0}
    mock_stop_loss_orders.return_value = {"orders_placed": 0, "positions_processed": 0}
    technical_store = AsyncMock(spec=TechnicalHistoryStore)
    technical_store.purge_market_history = AsyncMock(return_value=1)

    try:
        await run_tracking(
            db_manager=db_manager,
            technical_history_store=technical_store,
        )

        technical_store.purge_market_history.assert_awaited_once_with("TRACK-CLOSED-1")
    finally:
        if db_path.exists():
            os.remove(db_path)
