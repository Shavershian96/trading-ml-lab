"""
Trading ML Lab - Live Executor  (producao)
Tradovate WebSocket + XGBoost Meta-Labeled Strategy

Componentes:
  TradovateAuth      — OAuth2 com renovacao automatica de token
  MarketDataFeed     — WebSocket TBBO (trade + quote combinados)
  VolumeBarBuilder   — acumula ticks em Volume Bars (threshold configuravel)
  RealTimeFeatures   — OFI, vol_20, imbalance on-the-fly
  SignalEngine       — inferencia primary + meta XGBoost
  TimeFilter         — bloqueia 02h/04h/11h/16h/17h ET
  OrderManager       — REST Tradovate | PAPER por padrao | hard stop -$2190
  TelegramNotifier   — alertas de ordens e erros criticos no celular
  TickReplayLogger   — grava cada tick em JSONL para replay/debug
  AuditLog           — CSV auditavel de todos os sinais

Variaveis de ambiente necessarias (.env):
  TRADOVATE_USER, TRADOVATE_PASS, TRADOVATE_APP_ID
  TRADOVATE_APP_VER, TRADOVATE_CID, TRADOVATE_SEC
  TRADOVATE_ACCOUNT_ID
  TELEGRAM_TOKEN     (opcional — para alertas)
  TELEGRAM_CHAT_ID   (opcional)

Usage:
  python live_executor.py --symbol MNQM6           # paper mode
  python live_executor.py --symbol MNQM6 --live-trading
"""

import asyncio
import csv
import json
import logging
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import aiohttp
import numpy as np
import websockets
import xgboost as xgb

# ---------------------------------------------------------------------------
# PATHS & CONSTANTES
# ---------------------------------------------------------------------------

ET_ZONE      = ZoneInfo("America/New_York")
MODELS_DIR   = Path("models")
LOGS_DIR     = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)

TRADOVATE_DEMO_REST = "https://demo.tradovateapi.com/v1"
TRADOVATE_LIVE_REST = "https://live.tradovateapi.com/v1"
TRADOVATE_MD_WS     = "wss://md.tradovateapi.com/v1/websocket"   # mesmo URL demo/live

MAX_DAILY_LOSS_USD  = 2_190.0   # hard stop = max drawdown historico do backtest
HEARTBEAT_SEC       = 2.5
RECONNECT_MAX_SEC   = 60

# ---------------------------------------------------------------------------
# LOGGING (console + arquivo rotativo simples)
# ---------------------------------------------------------------------------

_log_path = LOGS_DIR / f"executor_{datetime.now(ET_ZONE).strftime('%Y%m%d')}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(_log_path, encoding="utf-8"),
    ],
)
log = logging.getLogger("executor")


# ---------------------------------------------------------------------------
# DATA CLASSES
# ---------------------------------------------------------------------------

@dataclass
class Tick:
    timestamp: datetime
    price:     float
    volume:    int
    bid:       float
    ask:       float
    bid_sz:    int
    ask_sz:    int
    aggressor: int      # +1 buyer, -1 seller, 0 neutral
    raw:       dict     # payload original para replay


@dataclass
class VolumeBar:
    open_time:   datetime
    close_time:  datetime
    open:        float
    high:        float
    low:         float
    close:       float
    volume:      int
    tick_count:  int
    vwap:        float
    mean_spread: float
    ofi_bar:     float
    buy_vol:     int
    sell_vol:    int


@dataclass
class Signal:
    timestamp:    datetime
    direction:    int     # +1 long / -1 short
    primary_conf: float
    meta_conf:    float
    bar_close:    float
    hour_et:      int
    blocked:      bool
    acted:        bool
    reject_reason: str


# ---------------------------------------------------------------------------
# 1. TELEGRAM NOTIFIER
# ---------------------------------------------------------------------------

class TelegramNotifier:
    """
    Envia mensagens via Telegram Bot API.
    Silencioso se TELEGRAM_TOKEN nao estiver configurado.
    """

    def __init__(self):
        self.token   = os.environ.get("TELEGRAM_TOKEN", "")
        self.chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
        self.enabled = bool(self.token and self.chat_id)
        if self.enabled:
            log.info("Telegram: alertas ativos para chat_id=%s", self.chat_id)
        else:
            log.info("Telegram: desativado (sem TELEGRAM_TOKEN/CHAT_ID)")

    async def send(self, text: str) -> None:
        if not self.enabled:
            return
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        try:
            async with aiohttp.ClientSession() as s:
                await s.post(url, json={"chat_id": self.chat_id, "text": text}, timeout=aiohttp.ClientTimeout(total=5))
        except Exception as e:
            log.warning("Telegram falhou: %s", e)

    async def order(self, sig: Signal, mode: str) -> None:
        direction = "LONG" if sig.direction == 1 else "SHORT"
        msg = (
            f"[{mode}] {direction} MNQ\n"
            f"Preco: {sig.bar_close:.2f}\n"
            f"Meta conf: {sig.meta_conf:.3f}\n"
            f"Hora: {sig.hour_et}h ET\n"
            f"{sig.timestamp.astimezone(ET_ZONE).strftime('%H:%M:%S ET')}"
        )
        await self.send(msg)

    async def alert(self, msg: str) -> None:
        await self.send(f"[ALERTA] {msg}")


# ---------------------------------------------------------------------------
# 2. TICK REPLAY LOGGER
# ---------------------------------------------------------------------------

class TickReplayLogger:
    """
    Grava cada tick processado em JSONL (um objeto JSON por linha).
    Permite replay exato de qualquer sessao para reproducao de bugs.

    Arquivo: logs/ticks_YYYYMMDD.jsonl
    Formato: {"ts": "...", "px": 21050.25, "vol": 2, "bid": 21050.0,
              "ask": 21050.25, "bid_sz": 5, "ask_sz": 3, "agg": 1, "raw": {...}}
    """

    def __init__(self):
        date_str  = datetime.now(ET_ZONE).strftime("%Y%m%d")
        self.path = LOGS_DIR / f"ticks_{date_str}.jsonl"
        self._fh  = open(self.path, "a", encoding="utf-8")
        log.info("TickReplayLogger: %s", self.path)

    def write(self, tick: Tick) -> None:
        record = {
            "ts":     tick.timestamp.isoformat(),
            "px":     tick.price,
            "vol":    tick.volume,
            "bid":    tick.bid,
            "ask":    tick.ask,
            "bid_sz": tick.bid_sz,
            "ask_sz": tick.ask_sz,
            "agg":    tick.aggressor,
            "raw":    tick.raw,
        }
        self._fh.write(json.dumps(record) + "\n")
        # Flush a cada 100 bytes acumulados sera feito pelo OS; forcamos a cada bar no executor

    def flush(self) -> None:
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    @staticmethod
    def replay(path: str):
        """
        Gerador que relê um arquivo .jsonl e yield Tick objetos.
        Uso: for tick in TickReplayLogger.replay('logs/ticks_20260412.jsonl'): ...
        """
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                yield Tick(
                    timestamp = datetime.fromisoformat(d["ts"]),
                    price     = d["px"],
                    volume    = d["vol"],
                    bid       = d["bid"],
                    ask       = d["ask"],
                    bid_sz    = d["bid_sz"],
                    ask_sz    = d["ask_sz"],
                    aggressor = d["agg"],
                    raw       = d.get("raw", {}),
                )


# ---------------------------------------------------------------------------
# 3. TRADOVATE AUTH
# ---------------------------------------------------------------------------

class TradovateAuth:
    """
    Token OAuth2 com renovacao transparente.

    A Tradovate exige renovacao antes do expiry.
    Fazemos renovacao proativa 60s antes do limite.
    """

    def __init__(self, live: bool):
        self.base   = TRADOVATE_LIVE_REST if live else TRADOVATE_DEMO_REST
        self._token: str | None     = None
        self._exp:   datetime | None = None

    async def get_token(self) -> str:
        now = datetime.now(timezone.utc)
        if self._token and self._exp and (self._exp - now).total_seconds() > 60:
            return self._token
        await self._fetch()
        return self._token

    async def _fetch(self) -> None:
        body = {
            "name":       _env("TRADOVATE_USER"),
            "password":   _env("TRADOVATE_PASS"),
            "appId":      _env("TRADOVATE_APP_ID"),
            "appVersion": os.environ.get("TRADOVATE_APP_VER", "1.0"),
            "cid":        int(_env("TRADOVATE_CID")),
            "sec":        _env("TRADOVATE_SEC"),
        }
        async with aiohttp.ClientSession() as s:
            async with s.post(f"{self.base}/auth/accesstokenrequest", json=body) as r:
                r.raise_for_status()
                data = await r.json()

        self._token = data["accessToken"]
        exp_ms      = data.get("expirationTime", 0)
        self._exp   = datetime.fromtimestamp(exp_ms / 1000, tz=timezone.utc)
        log.info("[AUTH] Token obtained | expira %s ET",
                 self._exp.astimezone(ET_ZONE).strftime("%H:%M:%S"))


# ---------------------------------------------------------------------------
# 4. VOLUME BAR BUILDER  (OFI on-the-fly)
# ---------------------------------------------------------------------------

class VolumeBarBuilder:
    """
    Cont, Kukanov & Stoikov (2014) OFI calculado incrementalmente.

    A cada tick:
      delta_bid = variacao do volume no melhor bid (ajustada por mudanca de preco)
      delta_ask = variacao do volume no melhor ask (ajustada por mudanca de preco)
      OFI_tick  = delta_bid - delta_ask

    OFI_bar = soma de OFI_tick dentro da barra.
    """

    def __init__(self, threshold: int):
        self.threshold = threshold
        self._reset()

    def _reset(self):
        self._ticks:    list[Tick] = []
        self._cum_vol:  int   = 0
        self._ofi_acc:  float = 0.0
        self._buy_vol:  int   = 0
        self._sell_vol: int   = 0
        self._pb: float | None = None   # prev bid price
        self._pa: float | None = None   # prev ask price
        self._pbs: int  | None = None   # prev bid size
        self._pas: int  | None = None   # prev ask size

    def _ofi(self, t: Tick) -> float:
        if self._pb is None:
            self._pb, self._pa, self._pbs, self._pas = t.bid, t.ask, t.bid_sz, t.ask_sz
            return 0.0
        if   t.bid > self._pb: db = float(t.bid_sz)
        elif t.bid < self._pb: db = -float(self._pbs)
        else:                  db = float(t.bid_sz - self._pbs)
        if   t.ask < self._pa: da = float(t.ask_sz)
        elif t.ask > self._pa: da = -float(self._pas)
        else:                  da = float(self._pas - t.ask_sz)
        self._pb, self._pa, self._pbs, self._pas = t.bid, t.ask, t.bid_sz, t.ask_sz
        return db - da

    def push(self, tick: Tick) -> VolumeBar | None:
        self._ofi_acc += self._ofi(tick)
        self._ticks.append(tick)
        self._cum_vol += tick.volume
        if tick.aggressor == 1:  self._buy_vol  += tick.volume
        if tick.aggressor == -1: self._sell_vol += tick.volume
        if self._cum_vol < self.threshold:
            return None

        px  = [t.price  for t in self._ticks]
        vol = [t.volume for t in self._ticks]
        sp  = [t.ask - t.bid for t in self._ticks]
        bar = VolumeBar(
            open_time   = self._ticks[0].timestamp,
            close_time  = self._ticks[-1].timestamp,
            open        = px[0],  high = max(px), low = min(px), close = px[-1],
            volume      = self._cum_vol,
            tick_count  = len(self._ticks),
            vwap        = sum(p * v for p, v in zip(px, vol)) / self._cum_vol,
            mean_spread = sum(sp) / len(sp),
            ofi_bar     = self._ofi_acc,
            buy_vol     = self._buy_vol,
            sell_vol    = self._sell_vol,
        )
        self._reset()
        return bar


# ---------------------------------------------------------------------------
# 5. REAL-TIME FEATURES
# ---------------------------------------------------------------------------

class RealTimeFeatures:
    MIN_BARS = 25

    def __init__(self, p_feats: list[str], m_feats: list[str]):
        self.p_feats = p_feats
        self.m_feats = m_feats
        self._bars:    deque[VolumeBar] = deque(maxlen=50)
        self._returns: deque[float]     = deque(maxlen=50)

    def update(self, bar: VolumeBar) -> tuple[np.ndarray, np.ndarray] | None:
        lr = float(np.log(bar.close / self._bars[-1].close)) if self._bars else 0.0
        self._bars.append(bar)
        self._returns.append(lr)
        if len(self._bars) < self.MIN_BARS:
            return None
        return self._vectors(bar, lr)

    def _vectors(self, bar: VolumeBar, lr: float):
        rets     = np.array(self._returns)
        vol_20   = float(np.std(rets[-20:],    ddof=1)) if len(rets) >= 20 else np.nan
        vol_prev = float(np.std(rets[-40:-20], ddof=1)) if len(rets) >= 40 else vol_20
        vol_ratio = (vol_20 / vol_prev) if vol_prev and vol_prev > 0 else 1.0

        ofi_norm     = (bar.ofi_bar   / bar.volume) if bar.volume else 0.0
        vol_imb      = ((bar.buy_vol - bar.sell_vol) / bar.volume) if bar.volume else 0.0
        vol_imb_lag1 = 0.0
        if len(self._bars) >= 2:
            p = self._bars[-2]
            vol_imb_lag1 = ((p.buy_vol - p.sell_vol) / p.volume) if p.volume else 0.0

        ofi_cumsum_10 = float(sum(
            (b.ofi_bar / b.volume if b.volume else 0.0)
            for b in list(self._bars)[-10:]
        ))

        fm = {
            "log_return":    lr,
            "hl_range":      (bar.high - bar.low) / bar.close if bar.close else 0.0,
            "vol_20":        vol_20,
            "vol_ratio":     vol_ratio,
            "tick_imbalance":(bar.tick_count / bar.volume) if bar.volume else 0.0,
            "spread_norm":   (bar.mean_spread / bar.close)  if bar.close  else 0.0,
            "vwap_dev":      ((bar.close - bar.vwap) / bar.vwap) if bar.vwap else 0.0,
            "bar_direction": float(np.sign(rets[-2])) if len(rets) >= 2 else 0.0,
            "ofi_norm":      ofi_norm,
            "ofi_cumsum_10": ofi_cumsum_10,
            "vol_imb":       vol_imb,
            "vol_imb_lag1":  vol_imb_lag1,
            "buy_sell_ratio":float(np.log(bar.buy_vol / (bar.sell_vol + 1) + 1e-9)),
        }
        Xp = np.array([fm.get(f, 0.0) for f in self.p_feats], dtype=np.float32)
        Xm = np.array([fm.get(f, 0.0) for f in self.m_feats], dtype=np.float32)
        return Xp, Xm


# ---------------------------------------------------------------------------
# 6. TIME FILTER
# ---------------------------------------------------------------------------

class TimeFilter:
    def __init__(self, blocked: list[int]):
        self._blocked = set(blocked)

    def check(self, dt_utc: datetime) -> tuple[bool, int]:
        h = dt_utc.astimezone(ET_ZONE).hour
        return h in self._blocked, h


# ---------------------------------------------------------------------------
# 7. SIGNAL ENGINE
# ---------------------------------------------------------------------------

class SignalEngine:
    def __init__(self, cfg: dict):
        self.threshold  = cfg["meta_threshold"]
        self.le_classes = cfg["label_classes"]   # [-1, 1]

        self.primary = xgb.XGBClassifier()
        self.primary.load_model(str(MODELS_DIR / "primary_model.json"))

        self.meta = xgb.XGBClassifier()
        self.meta.load_model(str(MODELS_DIR / "meta_model.json"))

        log.info("Modelos carregados | threshold=%.2f", self.threshold)

    def predict(self, Xp: np.ndarray, Xm: np.ndarray,
                bar: VolumeBar, tf: TimeFilter) -> Signal:
        blocked, hour_et = tf.check(bar.close_time)

        p_prob = self.primary.predict_proba(Xp.reshape(1, -1))[0]
        p_cls  = int(np.argmax(p_prob))
        p_conf = float(p_prob[p_cls])
        direction = int(self.le_classes[p_cls])

        m_conf = float(self.meta.predict_proba(Xm.reshape(1, -1))[0, 1])

        reject = ""
        acted  = False
        if blocked:
            reject = f"hora {hour_et}h ET bloqueada"
        elif m_conf < self.threshold:
            reject = f"meta={m_conf:.3f} < {self.threshold}"
        else:
            acted = True

        return Signal(
            timestamp     = bar.close_time,
            direction     = direction,
            primary_conf  = p_conf,
            meta_conf     = m_conf,
            bar_close     = bar.close,
            hour_et       = hour_et,
            blocked       = blocked,
            acted         = acted,
            reject_reason = reject,
        )


# ---------------------------------------------------------------------------
# 8. ORDER MANAGER  (hard stop diario embutido)
# ---------------------------------------------------------------------------

class OrderManager:
    """
    Gestao de risco em tres camadas:
      1. PAPER / LIVE mode
      2. Uma posicao por vez (max 1 contrato)
      3. Hard stop: se daily P&L <= -MAX_DAILY_LOSS_USD, trava ate meia-noite ET
    """

    def __init__(self, auth: TradovateAuth, live: bool,
                 symbol: str, account_id: int,
                 telegram: "TelegramNotifier",
                 max_daily_loss: float = MAX_DAILY_LOSS_USD):
        self.auth           = auth
        self.live           = live
        self.symbol         = symbol
        self.account_id     = account_id
        self.telegram       = telegram
        self.max_daily_loss = max_daily_loss
        self.base           = TRADOVATE_LIVE_REST if live else TRADOVATE_DEMO_REST
        self._position:     int   = 0
        self._daily_pnl:    float = 0.0
        self._day:          int   = -1
        self._locked:       bool  = False

    def _check_day(self):
        today = datetime.now(ET_ZONE).date().toordinal()
        if today != self._day:
            if self._locked:
                log.info("Novo dia ET: hard stop removido")
            self._daily_pnl = 0.0
            self._locked    = False
            self._day       = today

    def register_pnl(self, pnl: float):
        """Chamado externamente quando uma posicao e fechada."""
        self._check_day()
        self._daily_pnl += pnl
        log.info("P&L do dia: $%.2f", self._daily_pnl)
        if self._daily_pnl <= -self.max_daily_loss and not self._locked:
            self._locked = True
            msg = f"HARD STOP ativado: P&L diario = ${self._daily_pnl:.2f} <= -${self.max_daily_loss:.0f}"
            log.warning(msg)
            asyncio.create_task(self.telegram.alert(msg))

    async def execute(self, sig: Signal) -> bool:
        self._check_day()

        if self._locked:
            log.warning("Hard stop ativo: ordem bloqueada ate meia-noite ET")
            return False
        if self._position != 0:
            log.info("Posicao aberta (%+d): aguardando fechamento", self._position)
            return False

        mode   = "LIVE" if self.live else "PAPER"
        action = "Buy" if sig.direction == 1 else "Sell"
        log.info("[%s] %s 1 %s @ %.2f | primary=%.3f meta=%.3f %dh ET",
                 mode, action, self.symbol, sig.bar_close,
                 sig.primary_conf, sig.meta_conf, sig.hour_et)

        await self.telegram.order(sig, mode)

        if not self.live:
            self._position = sig.direction
            return True

        # ── Ordem real ────────────────────────────────────────────────────
        token   = await self.auth.get_token()
        headers = {"Authorization": f"Bearer {token}",
                   "Content-Type":  "application/json"}
        body    = {
            "accountSpec": str(self.account_id),
            "accountId":   self.account_id,
            "action":      action,
            "symbol":      self.symbol,
            "orderQty":    1,
            "orderType":   "Market",
            "isAutomated": True,
        }
        async with aiohttp.ClientSession(headers=headers) as s:
            async with s.post(f"{self.base}/order/placeorder", json=body) as r:
                if r.status == 200:
                    data = await r.json()
                    log.info("Ordem enviada: orderId=%s", data.get("orderId"))
                    self._position = sig.direction
                    return True
                else:
                    err = await r.text()
                    log.error("Erro na ordem %s: %s", r.status, err)
                    await self.telegram.alert(f"Erro ordem: {r.status} {err[:100]}")
                    return False

    async def close_position(self, exit_price: float = 0.0) -> None:
        if self._position == 0:
            return
        action = "Sell" if self._position > 0 else "Buy"
        log.info("Fechando posicao: %s 1 %s", action, self.symbol)
        if not self.live:
            self._position = 0
            return
        token   = await self.auth.get_token()
        headers = {"Authorization": f"Bearer {token}",
                   "Content-Type":  "application/json"}
        body    = {
            "accountSpec": str(self.account_id),
            "accountId":   self.account_id,
            "action":      action,
            "symbol":      self.symbol,
            "orderQty":    1,
            "orderType":   "Market",
            "isAutomated": True,
        }
        async with aiohttp.ClientSession(headers=headers) as s:
            async with s.post(f"{self.base}/order/placeorder", json=body) as r:
                if r.status == 200:
                    self._position = 0
                else:
                    log.error("Erro ao fechar posicao: %s", await r.text())


# ---------------------------------------------------------------------------
# 9. AUDIT LOG
# ---------------------------------------------------------------------------

class AuditLog:
    FIELDS = ["ts_utc","ts_et","direction","bar_close","primary_conf",
              "meta_conf","hour_et","blocked","acted","reject_reason","threshold"]

    def __init__(self, path: Path):
        new  = not path.exists()
        self._f = open(path, "a", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=self.FIELDS)
        if new:
            self._w.writeheader()
        log.info("AuditLog: %s", path)

    def write(self, s: Signal, thr: float) -> None:
        et = s.timestamp.astimezone(ET_ZONE)
        self._w.writerow({
            "ts_utc":       s.timestamp.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "ts_et":        et.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "direction":    s.direction,
            "bar_close":    f"{s.bar_close:.4f}",
            "primary_conf": f"{s.primary_conf:.4f}",
            "meta_conf":    f"{s.meta_conf:.4f}",
            "hour_et":      s.hour_et,
            "blocked":      int(s.blocked),
            "acted":        int(s.acted),
            "reject_reason":s.reject_reason,
            "threshold":    thr,
        })
        self._f.flush()

    def close(self):
        self._f.close()


# ---------------------------------------------------------------------------
# 10. TRADOVATE MARKET DATA FEED
# ---------------------------------------------------------------------------

class MarketDataFeed:
    """
    WebSocket Tradovate Market Data.

    Protocolo (framing estilo SockJS/SignalR simplificado):
      Entrada 'o'         — conexao aberta
      Entrada 'h'         — ping do servidor (nao requer resposta)
      Entrada 'a[{...}]'  — array de mensagens JSON
      Entrada 'c'         — conexao fechada pelo servidor
      Saida   '[]'        — heartbeat (a cada 2.5s)

    Sequencia de subscribe:
      1. Enviar: authorize\\n{id}\\n\\n{token}
      2. Enviar: md/subscribeTrade\\n{id}\\n\\n{"symbol":"MNQM6"}
      3. Enviar: md/subscribeQuote\\n{id}\\n\\n{"symbol":"MNQM6"}

    Formato de evento trade (campo 'e' == 'trade'):
      {
        "e": "trade",
        "d": {
          "name":         "MNQM6",
          "contractId":   12345,
          "t":            1713960000000,  // timestamp ms
          "p":            21050.25,       // price
          "s":            2,              // size (contracts)
          "side":         "Buy",          // aggressor: Buy | Sell
          "bp":           21050.0,        // best bid price
          "bs":           5,              // best bid size
          "ap":           21050.25,       // best ask price
          "as":           3               // best ask size
        }
      }

    Formato de evento quote (campo 'e' == 'quote'):
      {
        "e": "quote",
        "d": {
          "name":         "MNQM6",
          "contractId":   12345,
          "entries": {
            "Bid": {"price": 21050.0,   "size": 5},
            "Ask": {"price": 21050.25,  "size": 3}
          }
        }
      }

    NOTA: O executor registra cada mensagem raw no arquivo de replay.
    Se o formato mudar, veja os arquivos logs/ticks_*.jsonl para diagnosticar.
    """

    def __init__(self, auth: TradovateAuth, symbol: str):
        self.auth    = auth
        self.symbol  = symbol
        self._mid    = 1
        self._cbs:   list = []
        # Cache do ultimo quote para hibridizar trade + quote
        self._last_bid:    float = 0.0
        self._last_ask:    float = 0.0
        self._last_bid_sz: int   = 0
        self._last_ask_sz: int   = 0

    def on_tick(self, cb) -> None:
        self._cbs.append(cb)

    def _nid(self) -> int:
        i = self._mid; self._mid += 1; return i

    def _parse(self, msg: dict) -> Tick | None:
        """
        Converte mensagem Tradovate em Tick.
        Loga raw automaticamente — se algo nao bater, veja os .jsonl.
        """
        e = msg.get("e", "")
        d = msg.get("d", {})

        if e == "quote":
            # Atualiza cache de bid/ask para enriquecer o proximo trade
            entries = d.get("entries", {})
            bid_e   = entries.get("Bid", {})
            ask_e   = entries.get("Ask", {})
            self._last_bid    = float(bid_e.get("price", self._last_bid))
            self._last_ask    = float(ask_e.get("price", self._last_ask))
            self._last_bid_sz = int(bid_e.get("size",  self._last_bid_sz))
            self._last_ask_sz = int(ask_e.get("size",  self._last_ask_sz))
            return None   # quote sozinho nao gera tick

        if e == "trade":
            ts_ms     = d.get("t", 0)
            price     = float(d.get("p", 0))
            size      = int(d.get("s", 0))
            side_str  = d.get("side", "")
            aggressor = 1 if side_str == "Buy" else (-1 if side_str == "Sell" else 0)

            # Usa bid/ask do proprio trade se disponivel, senao usa cache do quote
            bid    = float(d.get("bp", self._last_bid))
            ask    = float(d.get("ap", self._last_ask))
            bid_sz = int(d.get("bs",  self._last_bid_sz))
            ask_sz = int(d.get("as",  self._last_ask_sz))

            return Tick(
                timestamp = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc),
                price     = price,
                volume    = size,
                bid       = bid,
                ask       = ask,
                bid_sz    = bid_sz,
                ask_sz    = ask_sz,
                aggressor = aggressor,
                raw       = msg,
            )

        # Evento desconhecido — loga para diagnostico
        if e not in ("", "dom", "histogram"):
            log.debug("Evento desconhecido: e=%s | d=%s", e, str(d)[:120])
        return None

    async def _subscribe(self, ws) -> None:
        token = await self.auth.get_token()
        await ws.send(f"authorize\n{self._nid()}\n\n{token}")
        log.info("MD: autorizado")
        await asyncio.sleep(0.5)
        sym_json = json.dumps({"symbol": self.symbol})
        await ws.send(f"md/subscribeTrade\n{self._nid()}\n\n{sym_json}")
        await ws.send(f"md/subscribeQuote\n{self._nid()}\n\n{sym_json}")
        log.info("MD: subscrito em trade+quote para %s", self.symbol)

    async def _heartbeat(self, ws, stop: asyncio.Event):
        while not stop.is_set():
            await asyncio.sleep(HEARTBEAT_SEC)
            try:
                await ws.send("[]")
            except Exception:
                break

    async def run(self, stop: asyncio.Event):
        backoff = 1
        while not stop.is_set():
            try:
                async with websockets.connect(
                    TRADOVATE_MD_WS,
                    ping_interval=None,
                    max_size=2**20,
                ) as ws:
                    log.info("[WS] Connected to Tradovate")
                    backoff = 1
                    await self._subscribe(ws)
                    hb = asyncio.create_task(self._heartbeat(ws, stop))
                    try:
                        async for raw in ws:
                            if stop.is_set():
                                break
                            if not raw or raw[0] != "a":
                                continue
                            try:
                                msgs = json.loads(raw[1:])
                            except json.JSONDecodeError:
                                continue
                            for msg in msgs:
                                tick = self._parse(msg)
                                if tick:
                                    for cb in self._cbs:
                                        await cb(tick)
                    finally:
                        hb.cancel()
            except (websockets.ConnectionClosed, ConnectionError, OSError) as exc:
                log.warning("WebSocket desconectado: %s — reconectando em %ds", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, RECONNECT_MAX_SEC)
            except Exception as exc:
                log.exception("Erro inesperado no feed: %s", exc)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, RECONNECT_MAX_SEC)


# ---------------------------------------------------------------------------
# 11. LIVE EXECUTOR  (orquestrador)
# ---------------------------------------------------------------------------

class LiveExecutor:

    def __init__(self, symbol: str, live: bool):
        self.live   = live
        self.symbol = symbol
        self._stop  = asyncio.Event()

        cfg_path = MODELS_DIR / "pipeline_config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"Config nao encontrado: {cfg_path}\n"
                "Gere os modelos primeiro:\n"
                "  python model_training.py --input mnq_dataset.parquet --save-models"
            )
        with open(cfg_path) as f:
            self.cfg = json.load(f)

        ts_str = datetime.now(ET_ZONE).strftime("%Y%m%d_%H%M%S")

        self.telegram = TelegramNotifier()
        self.replay   = TickReplayLogger()
        self.audit    = AuditLog(LOGS_DIR / f"signals_{ts_str}.csv")
        self.auth     = TradovateAuth(live=live)
        self.feed     = MarketDataFeed(self.auth, symbol)
        self.builder  = VolumeBarBuilder(self.cfg["volume_threshold"])
        self.features = RealTimeFeatures(self.cfg["primary_features"],
                                          self.cfg["meta_features"])
        self.engine   = SignalEngine(self.cfg)
        self.tfilter  = TimeFilter(self.cfg["blocked_hours_et"])
        self.orders   = OrderManager(
            auth=self.auth, live=live, symbol=symbol,
            account_id=int(os.environ.get("TRADOVATE_ACCOUNT_ID", "0")),
            telegram=self.telegram,
        )

        self._bar_count = 0
        self.feed.on_tick(self._on_tick)

    async def _on_tick(self, tick: Tick) -> None:
        # 1. Salva para replay
        self.replay.write(tick)

        # 2. Acumula na Volume Bar
        bar = self.builder.push(tick)
        if bar is None:
            return

        # Flush replay a cada bar completa (garante dados coerentes no disco)
        self.replay.flush()

        self._bar_count += 1
        log.info("[BAR] Vol bar #%d closed | O=%.2f H=%.2f L=%.2f C=%.2f V=%d OFI=%+.0f BuyVol=%d SellVol=%d",
                 self._bar_count, bar.open, bar.high, bar.low, bar.close,
                 bar.volume, bar.ofi_bar, bar.buy_vol, bar.sell_vol)

        # 3. Calcula features
        feat = self.features.update(bar)
        if feat is None:
            return
        Xp, Xm = feat

        # 4. Inferencia
        sig = self.engine.predict(Xp, Xm, bar, self.tfilter)

        # 5. Auditoria (todo sinal, aprovado ou nao)
        self.audit.write(sig, self.cfg["meta_threshold"])

        if sig.acted:
            log.info("SINAL APROVADO | dir=%+d meta=%.3f close=%.2f",
                     sig.direction, sig.meta_conf, sig.bar_close)
            await self.orders.execute(sig)
        else:
            log.debug("Sinal rejeitado: %s", sig.reject_reason)

    async def run(self) -> None:
        mode = "LIVE TRADING" if self.live else "PAPER MODE"
        log.info("=" * 55)
        log.info("  Live Executor iniciado | %s | %s", self.symbol, mode)
        log.info("  Blocked hours ET: %s", self.cfg["blocked_hours_et"])
        log.info("  Volume threshold: %d | Meta threshold: %.2f",
                 self.cfg["volume_threshold"], self.cfg["meta_threshold"])
        log.info("  Hard stop diario: -$%.0f", MAX_DAILY_LOSS_USD)
        log.info("=" * 55)

        await self.telegram.send(
            f"[{mode}] Executor iniciado: {self.symbol}"
        )
        try:
            await self.feed.run(self._stop)
        except (KeyboardInterrupt, asyncio.CancelledError):
            log.info("Encerramento solicitado")
        except Exception as e:
            log.exception("Erro fatal: %s", e)
            await self.telegram.alert(f"ERRO FATAL: {e}")
        finally:
            self._stop.set()
            await self.orders.close_position()
            self.audit.close()
            self.replay.close()
            log.info("Executor encerrado. Logs: %s", LOGS_DIR)


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def _env(key: str) -> str:
    v = os.environ.get(key, "")
    if not v:
        raise EnvironmentError(f"Variavel de ambiente nao definida: {key}")
    return v


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

async def _main():
    import argparse
    p = argparse.ArgumentParser(description="MNQ Live Executor — Tradovate")
    p.add_argument("--symbol",       default="MNQM6")
    p.add_argument("--live-trading", action="store_true")
    args = p.parse_args()

    if args.live_trading:
        print("\n" + "=" * 55)
        print("  ATENCAO: LIVE TRADING ATIVADO")
        print("  Ordens REAIS serao enviadas para a Tradovate.")
        print("  Digite exatamente para confirmar:")
        print("  CONFIRMO LIVE TRADING")
        print("=" * 55)
        r = input("  > ").strip()
        if r != "CONFIRMO LIVE TRADING":
            print("Confirmacao incorreta. Abortando.")
            return

    executor = LiveExecutor(symbol=args.symbol, live=args.live_trading)
    await executor.run()


if __name__ == "__main__":
    asyncio.run(_main())
