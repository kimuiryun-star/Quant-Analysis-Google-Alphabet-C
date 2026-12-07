"""
GOOG 적립식·거치식·리밸런싱 백테스트

사용 예:
    python backtest.py                       # Yahoo Finance에서 최신 데이터 받아서 실행
    python backtest.py --csv data/prices.csv # 저장된 CSV로 실행 (오프라인)
    python backtest.py --monthly 500 --periods 3 5 10
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TICKERS = ["GOOG", "SPY", "QQQ"]


# ---------------------------------------------------------------- data
def load_prices(csv: str | None, tickers: list[str]) -> pd.DataFrame:
    """월말 수정종가(배당·분할 반영) DataFrame. index = 'YYYY-MM' 문자열."""
    if csv:
        px = pd.read_csv(csv, index_col=0)
        px.index = px.index.astype(str).str[:7]
        return px[tickers].dropna()

    import yfinance as yf  # 필요할 때만 import

    raw = yf.download(tickers, period="max", interval="1mo",
                      auto_adjust=True, progress=False)["Close"]
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(tickers[0])
    raw.index = pd.to_datetime(raw.index).strftime("%Y-%m")
    px = raw[~raw.index.duplicated(keep="last")][tickers].dropna()
    return px


# ---------------------------------------------------------------- metrics
def max_drawdown(values) -> float:
    v = np.asarray(values, dtype=float)
    return float((v / np.maximum.accumulate(v) - 1).min())


def irr_annual(cashflows: list[float]) -> float:
    """월별 현금흐름의 IRR(이분법) → 연환산."""
    def npv(r):
        return sum(c / (1 + r) ** t for t, c in enumerate(cashflows))

    lo, hi = -0.2, 0.2
    for _ in range(200):
        mid = (lo + hi) / 2
        if npv(lo) * npv(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (1 + mid) ** 12 - 1


# ---------------------------------------------------------------- engine
@dataclass
class Strategy:
    name: str
    weights: dict[str, float]
    mode: str = "dca"            # "dca" = 매달 적립, "lump" = 첫 달 일괄투자
    rebalance: bool = False      # True면 매년 12월 말 목표 비중으로 리밸런싱


@dataclass
class Result:
    invested: float
    final: float
    profit_pct: float
    annualized: float            # 거치식 CAGR, 적립식 IRR
    mdd: float                   # 시간가중 수익률 기준 최대낙폭
    curve: pd.DataFrame          # month, value, invested


def run(px: pd.DataFrame, start: str, s: Strategy, monthly: float) -> Result:
    p = px.loc[start:]
    n = len(p)
    total = monthly * n
    shares = {k: 0.0 for k in s.weights}
    vals, inv_hist, cfs, twr = [], [], [], [1.0]
    invested = 0.0

    for i, (month, row) in enumerate(p.iterrows()):
        if i > 0:  # 입금 전 가격 변화로 시간가중 수익률 누적
            prev = sum(shares[k] * p.iloc[i - 1][k] for k in shares)
            now = sum(shares[k] * row[k] for k in shares)
            twr.append(twr[-1] * (now / prev if prev else 1))

        add = total if (s.mode == "lump" and i == 0) else (monthly if s.mode == "dca" else 0)
        for k, w in s.weights.items():
            shares[k] += add * w / row[k]
        invested += add

        if s.rebalance and month.endswith("-12") and i > 0:
            v = sum(shares[k] * row[k] for k in shares)
            for k, w in s.weights.items():
                shares[k] = v * w / row[k]

        vals.append(sum(shares[k] * row[k] for k in shares))
        inv_hist.append(invested)
        cfs.append(-add)

    final = vals[-1]
    cfs[-1] += final
    years = (n - 1) / 12
    ann = (final / invested) ** (1 / years) - 1 if s.mode == "lump" else irr_annual(cfs)
    curve = pd.DataFrame({"month": p.index, "value": vals, "invested": inv_hist})
    return Result(invested, final, final / invested - 1, ann, max_drawdown(twr), curve)


def risk_stats(px: pd.DataFrame, start: str) -> pd.DataFrame:
    rows = []
    for t in px.columns:
        s = px[t].loc[start:]
        r = s.pct_change().dropna()
        yrs = len(r) / 12
        cagr = (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1
        vol = r.std() * math.sqrt(12)
        rows.append(dict(ticker=t, cagr=cagr, vol=vol, sharpe_rf0=cagr / vol,
                         mdd=max_drawdown((1 + r).cumprod()), worst_month=r.min(),
                         up_month_ratio=(r > 0).mean(),
                         from_peak=px[t].iloc[-1] / px[t].max() - 1))
    return pd.DataFrame(rows)


def rolling_dca(px: pd.DataFrame, ticker: str, months: int, monthly: float) -> pd.Series:
    """모든 시작 시점에 대해 months개월 적립했을 때의 누적 수익률 분포."""
    out = {}
    for i in range(len(px) - months + 1):
        sub = px[ticker].iloc[i:i + months]
        shares = (monthly / sub).sum()
        out[sub.index[0]] = shares * sub.iloc[-1] / (monthly * months) - 1
    return pd.Series(out)


# ---------------------------------------------------------------- main
STRATEGIES = [
    Strategy("GOOG lump sum", {"GOOG": 1}, "lump"),
    Strategy("GOOG DCA", {"GOOG": 1}),
    Strategy("SPY DCA", {"SPY": 1}),
    Strategy("QQQ DCA", {"QQQ": 1}),
    Strategy("GOOG50/SPY50 DCA, no rebal", {"GOOG": .5, "SPY": .5}),
    Strategy("GOOG50/SPY50 DCA, annual rebal", {"GOOG": .5, "SPY": .5}, rebalance=True),
    Strategy("GOOG30/QQQ70 DCA, annual rebal", {"GOOG": .3, "QQQ": .7}, rebalance=True),
]
CHART = ["GOOG DCA", "SPY DCA", "QQQ DCA", "GOOG50/SPY50 DCA, annual rebal"]


def plot_growth(curves: dict[str, pd.DataFrame], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    first = None
    for name, c in curves.items():
        x = pd.to_datetime(c["month"])
        ax.plot(x, c["value"], lw=2.4 if name == "GOOG DCA" else 1.6, label=name)
        first = (x, c["invested"])
    ax.plot(*first, ls="--", color="gray", lw=1.3, label="Invested")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"${v/1e6:.1f}M" if v >= 1e6 else f"${v/1e3:.0f}k"))
    ax.set_title(title)
    ax.grid(alpha=.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", help="month,GOOG,SPY,QQQ 형식 CSV (없으면 yfinance로 다운로드)")
    ap.add_argument("--monthly", type=float, default=1000, help="월 적립액 (USD, 기본 1000)")
    ap.add_argument("--periods", type=int, nargs="+", default=[5, 10, 20], help="백테스트 기간(년)")
    ap.add_argument("--out", default="output", help="결과 저장 폴더")
    a = ap.parse_args()

    px = load_prices(a.csv, TICKERS)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    px.to_csv(out / "prices.csv", float_format="%.4f")
    last = px.index[-1]
    print(f"데이터: {px.index[0]} ~ {last} ({len(px)}개월)\n")

    rows = []
    for yrs in a.periods:
        if yrs * 12 >= len(px):
            print(f"[건너뜀] {yrs}년: 데이터가 부족합니다.")
            continue
        start = px.index[-1 - yrs * 12]
        curves = {}
        for s in STRATEGIES:
            r = run(px, start, s, a.monthly)
            rows.append(dict(period=f"{yrs}y", start=start, strategy=s.name,
                             invested=r.invested, final=r.final, profit_pct=r.profit_pct,
                             annualized=r.annualized, mdd=r.mdd))
            if s.name in CHART:
                curves[s.name] = r.curve
        plot_growth(curves, f"${a.monthly:,.0f}/month DCA, {start} ~ {last} ({yrs}y)",
                    out / f"growth_{yrs}y.png")

    res = pd.DataFrame(rows)
    res.to_csv(out / "backtest_results.csv", index=False)

    risk_start = px.index[-1 - max(a.periods) * 12] if max(a.periods) * 12 < len(px) else px.index[0]
    risk = risk_stats(px, risk_start)
    risk.to_csv(out / "risk_stats.csv", index=False)

    pd.set_option("display.width", 160)
    fmt = res.copy()
    for c in ["invested", "final"]:
        fmt[c] = fmt[c].map(lambda v: f"${v:,.0f}")
    for c in ["profit_pct", "annualized", "mdd"]:
        fmt[c] = fmt[c].map(lambda v: f"{v:.1%}")
    print(fmt.to_string(index=False))

    print(f"\n위험 지표 ({risk_start} ~ {last}, 월간)")
    rf = risk.copy()
    for c in ["cagr", "vol", "mdd", "worst_month", "up_month_ratio", "from_peak"]:
        rf[c] = rf[c].map(lambda v: f"{v:.1%}")
    rf["sharpe_rf0"] = rf["sharpe_rf0"].map(lambda v: f"{v:.2f}")
    print(rf.to_string(index=False))

    print("\n5년 롤링 적립식 누적수익률 (모든 시작 시점)")
    for t in TICKERS:
        d = rolling_dca(px, t, 61, a.monthly)
        print(f"  {t:5s} 최저 {d.min():7.1%}  중앙값 {d.median():7.1%}  최고 {d.max():7.1%}  손실 확률 {(d < 0).mean():.1%}")

    print(f"\n결과 저장: {out.resolve()}")


if __name__ == "__main__":
    main()
