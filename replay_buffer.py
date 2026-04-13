#!/usr/bin/env python3
"""
Replay Buffer — Trading ML Lab
=================================
Lê arquivos .dbn.zst (Databento, schema tbbo/mbp-1) de raw_data/ e injeta
os ticks diretamente no pipeline do live_executor, gerando AuditLog CSV em
logs/ para comparação com backtest local.

NÃO requer conexão Tradovate nem variáveis de ambiente.

Uso:
  python replay_buffer.py                                  # todos .dbn.zst em raw_data/
  python replay_buffer.py raw_data/glbx-mdp3-20260127.tbbo.dbn.zst
  python replay_buffer.py --symbol MNQH6                   # outro contrato
  python replay_buffer.py --no-replay-log                  # não grava .jsonl (mais rápido)
"""

import argparse
import asyncio
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from live_executor import (
    ET_ZONE, LOGS_DIR, MODELS_DIR,
    Tick, VolumeBarBuilder, RealTimeFeatures,
    SignalEngine, TimeFilter, AuditLog, TickReplayLogger,
)

DBN_PRICE_SCALE = 1_000_000_000
RAW_DATA_DIR    = Path("raw_data")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("replay")


# ── Conversão MBP1Msg → Tick ──────────────────────────────────────────────────

def record_to_tick(record) -> Tick | None:
    """
    Converte MBP1Msg (tbbo / mbp-1) em Tick.
    Filtra tudo que não for action='T' (trade executado).
    """
    action = getattr(record, "action", None)
    if action is None:
        return None
    # action pode ser str 'T' ou enum com .value == 84 (ord('T'))
    action_val = action.value if hasattr(action, "value") else action
    if str(action_val) not in ("T", "84"):
        return None

    try:
        ts_utc = datetime.fromtimestamp(record.ts_event / 1e9, tz=timezone.utc)
        price  = record.price    / DBN_PRICE_SCALE
        size   = int(record.size)
        if size <= 0 or price <= 0:
            return None

        side = getattr(record, "side", "N")
        side_val = side.value if hasattr(side, "value") else side
        if str(side_val) in ("B", "66"):    # 66 = ord('B')
            aggressor = 1
        elif str(side_val) in ("A", "65"):  # 65 = ord('A')
            aggressor = -1
        else:
            aggressor = 0

        lvl    = record.levels[0]
        bid    = lvl.bid_px / DBN_PRICE_SCALE
        ask    = lvl.ask_px / DBN_PRICE_SCALE
        bid_sz = int(lvl.bid_sz)
        ask_sz = int(lvl.ask_sz)

        # Fallback se bid/ask inválidos (sentinel Databento = INT64_MAX / 1e9 ≈ 9.2e9)
        if bid <= 0 or bid > 1_000_000:
            bid, bid_sz = price - 0.25, 1
        if ask <= 0 or ask > 1_000_000:
            ask, ask_sz = price + 0.25, 1

        return Tick(
            timestamp=ts_utc, price=price, volume=size,
            bid=bid, ask=ask, bid_sz=bid_sz, ask_sz=ask_sz,
            aggressor=aggressor, raw={},
        )
    except Exception as e:
        log.debug("Record ignorado: %s", e)
        return None


def build_instrument_filter(store, symbol: str) -> set[int]:
    """
    Devolve o conjunto de instrument_ids que correspondem ao símbolo pedido.
    Exclui spreads (contêm '-').
    """
    ids: set[int] = set()
    mappings = store.symbology.get("mappings", {})
    for sym, entries in mappings.items():
        if symbol in sym and "-" not in sym:
            for e in entries:
                try:
                    ids.add(int(e["symbol"]))
                except (ValueError, KeyError):
                    pass
    return ids


# ── Pipeline de inferência (sem auth / WebSocket / OrderManager) ──────────────

class ReplayPipeline:

    def __init__(self, write_replay_log: bool = True):
        cfg_path = MODELS_DIR / "pipeline_config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"Config não encontrado: {cfg_path}\n"
                "Gere os modelos: python model_training.py ..."
            )
        with open(cfg_path) as f:
            self.cfg = json.load(f)

        ts_str = datetime.now(ET_ZONE).strftime("%Y%m%d_%H%M%S")

        self.builder  = VolumeBarBuilder(self.cfg["volume_threshold"])
        self.features = RealTimeFeatures(
            self.cfg["primary_features"], self.cfg["meta_features"]
        )
        self.engine  = SignalEngine(self.cfg)
        self.tfilter = TimeFilter(self.cfg["blocked_hours_et"])
        self.audit   = AuditLog(LOGS_DIR / f"replay_signals_{ts_str}.csv")
        self.replay  = TickReplayLogger() if write_replay_log else None

        self.n_ticks    = 0
        self.n_bars     = 0
        self.n_signals  = 0
        self.n_acted    = 0
        self.n_blocked  = 0
        self.n_low_meta = 0

    async def on_tick(self, tick: Tick) -> None:
        self.n_ticks += 1
        if self.replay:
            self.replay.write(tick)

        bar = self.builder.push(tick)
        if bar is None:
            return

        self.n_bars += 1
        if self.replay:
            self.replay.flush()

        log.info(
            "[BAR] Vol bar #%d closed | O=%.2f H=%.2f L=%.2f C=%.2f "
            "V=%d OFI=%+.0f BuyVol=%d SellVol=%d",
            self.n_bars, bar.open, bar.high, bar.low, bar.close,
            bar.volume, bar.ofi_bar, bar.buy_vol, bar.sell_vol,
        )

        feat = self.features.update(bar)
        if feat is None:
            return  # aguardando MIN_BARS (25)

        Xp, Xm = feat
        sig = self.engine.predict(Xp, Xm, bar, self.tfilter)
        self.audit.write(sig, self.cfg["meta_threshold"])
        self.n_signals += 1

        if sig.acted:
            self.n_acted += 1
            direction = "LONG" if sig.direction == 1 else "SHORT"
            log.info(
                "SINAL APROVADO #%d | %s | close=%.2f | primary=%.3f | meta=%.3f | %dh ET",
                self.n_acted, direction, sig.bar_close,
                sig.primary_conf, sig.meta_conf, sig.hour_et,
            )
        elif sig.blocked:
            self.n_blocked += 1
        else:
            self.n_low_meta += 1

    def close(self):
        self.audit.close()
        if self.replay:
            self.replay.close()

    def summary(self) -> str:
        return (
            "\n" + "=" * 55 + "\n"
            f"  REPLAY CONCLUÍDO\n"
            f"  Ticks processados : {self.n_ticks:,}\n"
            f"  Volume bars       : {self.n_bars:,}\n"
            f"  Sinais avaliados  : {self.n_signals:,}\n"
            f"  ├─ Aprovados      : {self.n_acted:,}\n"
            f"  ├─ Horas bloq.    : {self.n_blocked:,}\n"
            f"  └─ Meta < thresh  : {self.n_low_meta:,}\n"
            + "=" * 55
        )


# ── Leitor de arquivo DBN ─────────────────────────────────────────────────────

async def replay_file(path: Path, pipeline: ReplayPipeline, symbol: str) -> int:
    try:
        import databento as dbn
    except ImportError:
        log.error("databento não instalado: pip install databento")
        return 0

    log.info("Lendo %s …", path.name)
    store      = dbn.DBNStore.from_file(str(path))
    schema     = getattr(store, "schema", "?")
    valid_ids  = build_instrument_filter(store, symbol)

    if not valid_ids:
        log.warning("  %s: símbolo '%s' não encontrado — pulando", path.name, symbol)
        return 0

    log.info("  schema=%s | %s instrument_ids: %s", schema, symbol, valid_ids)

    n = 0
    for record in store:
        if record.instrument_id not in valid_ids:
            continue

        tick = record_to_tick(record)
        if tick is None:
            continue

        await pipeline.on_tick(tick)
        n += 1

        if n % 50_000 == 0:
            log.info("  … %s ticks processados", f"{n:,}")

    log.info("  %s: %s ticks carregados", path.name, f"{n:,}")
    return n


# ── CLI ───────────────────────────────────────────────────────────────────────

async def _main():
    parser = argparse.ArgumentParser(
        description="Replay Buffer — injeta .dbn.zst no pipeline do live_executor"
    )
    parser.add_argument(
        "files", nargs="*",
        help="Arquivos .dbn.zst (padrão: todos em raw_data/)"
    )
    parser.add_argument(
        "--symbol", default="MNQM6",
        help="Símbolo a filtrar (padrão: MNQM6)"
    )
    parser.add_argument(
        "--no-replay-log", action="store_true",
        help="Não grava ticks_*.jsonl (mais rápido)"
    )
    args = parser.parse_args()

    if args.files:
        paths = sorted(Path(f) for f in args.files)
    else:
        paths = sorted(RAW_DATA_DIR.glob("*.dbn.zst"))

    if not paths:
        log.error(
            "Nenhum arquivo .dbn.zst em raw_data/\n"
            "  Transfira os arquivos Databento para raw_data/ e tente novamente."
        )
        sys.exit(1)

    missing = [p for p in paths if not p.exists()]
    if missing:
        for p in missing:
            log.error("Não encontrado: %s", p)
        sys.exit(1)

    pipeline = ReplayPipeline(write_replay_log=not args.no_replay_log)
    t0 = time.perf_counter()

    log.info("=" * 55)
    log.info("  Replay Buffer iniciado")
    log.info("  Símbolo      : %s", args.symbol)
    log.info("  Arquivos     : %d", len(paths))
    log.info("  Vol threshold: %d | Meta threshold: %.2f",
             pipeline.cfg["volume_threshold"], pipeline.cfg["meta_threshold"])
    log.info("  Horas bloq.  : %s", pipeline.cfg["blocked_hours_et"])
    log.info("=" * 55)

    total_ticks = 0
    for path in paths:
        total_ticks += await replay_file(path, pipeline, args.symbol)

    elapsed = time.perf_counter() - t0
    pipeline.close()

    print(pipeline.summary())
    log.info("Tempo total : %.1fs | %.0f ticks/s",
             elapsed, total_ticks / elapsed if elapsed > 0 else 0)
    log.info("AuditLog    : %s", LOGS_DIR)


if __name__ == "__main__":
    asyncio.run(_main())
