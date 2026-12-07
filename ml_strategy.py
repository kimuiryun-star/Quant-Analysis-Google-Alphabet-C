"""
머신러닝으로 GOOG 다음 달 상승/하락을 예측하고, 그 예측이 실제 투자에 도움이 되는지 검증

- 특징(feature): 모멘텀, 변동성, 낙폭, 이동평균 괴리, SPY 대비 상대강도 등 (모두 그 달 말까지의 정보만 사용)
- 타깃: 다음 달 GOOG 수익률 > 0
- 검증: 워크포워드(walk-forward). 매달 그때까지의 데이터로만 다시 학습하고 다음 달 1개만 예측
- 모델: 로지스틱 회귀, 랜덤포레스트, 그래디언트 부스팅 + 기준선(항상 상승, 10개월 이동평균 규칙)
- 전략 비교: 단순 적립식 vs ML 신호로 매수 시점 조절한 적립식, 보유/현금 전환(타이밍) vs 계속 보유

사용 예:
    python ml_strategy.py --csv data/prices.csv
    python ml_strategy.py               # yfinance로 최신 데이터 다운로드
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backtest import TICKERS, irr_annual, load_prices, max_drawdown

SEED = 42


# ---------------------------------------------------------------- features
def make_features(px: pd.DataFrame) -> pd.DataFrame:
    g, s, q = px["GOOG"], px["SPY"], px["QQQ"]
    r = g.pct_change()
    f = pd.DataFrame(index=px.index)
    for k in (1, 3, 6, 12):
        f[f"goog_ret_{k}m"] = g.pct_change(k)
    f["goog_vol_12m"] = r.rolling(12).std() * math.sqrt(12)
    f["goog_dd_12m"] = g / g.rolling(12).max() - 1              # 12개월 고점 대비
    f["goog_sma10_gap"] = g / g.rolling(10).mean() - 1          # 10개월 이동평균 괴리
    f["rel_spy_3m"] = g.pct_change(3) - s.pct_change(3)         # SPY 대비 상대강도
    f["rel_spy_12m"] = g.pct_change(12) - s.pct_change(12)
    f["spy_ret_1m"] = s.pct_change(1)
    f["spy_ret_12m"] = s.pct_change(12)
    f["spy_sma10_gap"] = s / s.rolling(10).mean() - 1
    f["qqq_ret_3m"] = q.pct_change(3)
    f["goog_up_ratio_12m"] = (r > 0).rolling(12).mean()
    return f


def make_dataset(px: pd.DataFrame):
    X = make_features(px)
    next_ret = px["GOOG"].pct_change().shift(-1)                # t달 말 → t+1달 말 수익률
    y = (next_ret > 0).astype(float).where(next_ret.notna())
    data = X.join(next_ret.rename("next_ret")).join(y.rename("y")).dropna(subset=list(X.columns))
    return data, list(X.columns)


# ---------------------------------------------------------------- models
def models() -> dict:
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)),
        "random_forest": RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=5,
                                                random_state=SEED, n_jobs=-1),
        "grad_boost": GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05,
                                                 subsample=0.8, random_state=SEED),
    }


def walk_forward(data: pd.DataFrame, feats: list[str], min_train: int, refit_every: int) -> pd.DataFrame:
    """각 달 t에 대해 t-1달까지 결과가 확정된 데이터로만 학습하고 t달 말 시점의 다음 달 상승확률을 예측."""
    labeled = data.dropna(subset=["y"])
    preds = {name: {} for name in models()}
    fitted = {}
    idx = list(data.index)
    for i in range(min_train, len(idx)):
        t = idx[i]
        train = labeled.loc[: idx[i - 1]]                        # t달 말 기준 결과를 아는 행만
        if (i - min_train) % refit_every == 0 or not fitted:
            fitted = {n: m.fit(train[feats], train["y"]) for n, m in models().items()}
        x = data.loc[[t], feats]
        for n, m in fitted.items():
            preds[n][t] = m.predict_proba(x)[0, 1]
    out = pd.DataFrame(preds)
    out["base_always_up"] = 1.0
    out["base_sma10"] = (data.loc[out.index, "goog_sma10_gap"] > 0).astype(float)  # 이동평균 위면 상승 예측
    return out.join(data[["next_ret", "y"]])


def classification_report(pred: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    ev = pred.dropna(subset=["y"])
    rows = []
    for c in cols:
        p = ev[c]
        hit = (p > 0.5).astype(float)
        auc = roc_auc_score(ev["y"], p) if p.nunique() > 1 else float("nan")
        rows.append(dict(model=c, accuracy=accuracy_score(ev["y"], hit),
                         balanced_accuracy=balanced_accuracy_score(ev["y"], hit), auc=auc,
                         pred_up_ratio=hit.mean()))
    df = pd.DataFrame(rows)
    df.attrs["base_rate"] = ev["y"].mean()
    df.attrs["n"] = len(ev)
    return df


# ---------------------------------------------------------------- strategies
def timing_strategy(pred: pd.DataFrame, col: str, threshold: float) -> pd.Series:
    """신호가 threshold 초과면 다음 달 GOOG 보유, 아니면 현금(수익 0). 월 수익률 시리즈."""
    ev = pred.dropna(subset=["next_ret"])
    hold = ev[col] > threshold
    return ev["next_ret"].where(hold, 0.0)


def ml_dca(pred: pd.DataFrame, prices: pd.Series, col: str, threshold: float, monthly: float):
    """매달 monthly 적립. 신호가 좋으면 모아둔 현금까지 전부 매수, 나쁘면 현금으로 대기.
    총 투자금은 단순 적립식과 같다. 마지막 달 남은 현금은 그대로 평가액에 포함."""
    months = pred.index
    shares = cash = 0.0
    cfs, vals = [], []
    for t in months:
        cash += monthly
        if pred.loc[t, col] > threshold:
            shares += cash / prices[t]
            cash = 0.0
        cfs.append(-monthly)
        vals.append(shares * prices[t] + cash)
    cfs[-1] += vals[-1]
    return vals[-1], irr_annual(cfs), pd.Series(vals, index=months)


def plain_dca(prices: pd.Series, months, monthly: float):
    shares = 0.0
    cfs, vals = [], []
    for t in months:
        shares += monthly / prices[t]
        cfs.append(-monthly)
        vals.append(shares * prices[t])
    cfs[-1] += vals[-1]
    return vals[-1], irr_annual(cfs), pd.Series(vals, index=months)


def perf(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    yrs = len(r) / 12
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * math.sqrt(12)
    return dict(cagr=cagr, vol=vol, sharpe_rf0=cagr / vol if vol else float("nan"),
                mdd=max_drawdown(np.r_[1.0, eq.values]), months_invested=(r != 0).mean())


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", help="month,GOOG,SPY,QQQ 형식 CSV (없으면 yfinance로 다운로드)")
    ap.add_argument("--min-train", type=int, default=72, help="첫 학습에 쓸 최소 개월 수 (기본 72)")
    ap.add_argument("--refit-every", type=int, default=1, help="몇 달마다 재학습할지 (기본 1)")
    ap.add_argument("--threshold", type=float, default=0.5, help="상승 확률이 이 값보다 크면 매수 (기본 0.5)")
    ap.add_argument("--monthly", type=float, default=1000)
    ap.add_argument("--out", default="output")
    a = ap.parse_args()

    px = load_prices(a.csv, TICKERS)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    data, feats = make_dataset(px)
    pred = walk_forward(data, feats, a.min_train, a.refit_every)
    pred.to_csv(out / "ml_predictions.csv", float_format="%.4f")
    ml_cols = list(models())
    all_cols = ml_cols + ["base_always_up", "base_sma10"]

    # 1) 예측 성능
    rep = classification_report(pred, all_cols)
    rep.to_csv(out / "ml_classification.csv", index=False)
    ev_start, ev_end = pred.dropna(subset=["y"]).index[[0, -1]]
    print(f"검증 구간(표본 밖): {ev_start} ~ {ev_end}, {rep.attrs['n']}개월")
    print(f"실제 상승한 달 비율(기준선): {rep.attrs['base_rate']:.1%}\n")
    print(rep.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # 2) 타이밍 전략: 신호 있을 때만 보유
    rows = []
    rets = {}
    for c in all_cols:
        r = timing_strategy(pred, c, a.threshold)
        rets[c] = r
        rows.append(dict(strategy=f"timing_{c}", **perf(r)))
    timing = pd.DataFrame(rows)
    timing.to_csv(out / "ml_timing.csv", index=False)
    print(f"\n[타이밍] 상승확률 > {a.threshold}일 때만 GOOG 보유, 아니면 현금 (timing_base_always_up = 계속 보유)")
    print(timing.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # 3) 적립식: 같은 돈을 넣되 신호로 매수 시점만 조절
    g = px["GOOG"]
    months = pred.index
    fin0, irr0, curve0 = plain_dca(g, months, a.monthly)
    rows = [dict(strategy="plain DCA", invested=a.monthly * len(months), final=fin0, irr=irr0)]
    curves = {"plain DCA": curve0}
    for c in ml_cols + ["base_sma10"]:
        fin, irr, cv = ml_dca(pred, g, c, a.threshold, a.monthly)
        rows.append(dict(strategy=f"signal DCA ({c})", invested=a.monthly * len(months), final=fin, irr=irr))
        curves[f"signal DCA ({c})"] = cv
    dca = pd.DataFrame(rows)
    dca.to_csv(out / "ml_dca.csv", index=False)
    print(f"\n[적립식] 매달 ${a.monthly:,.0f}, {months[0]} ~ {months[-1]}")
    print(dca.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

    # 4) 그림: 타이밍 누적수익, 특징 중요도
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for c in all_cols:
        eq = (1 + rets[c]).cumprod()
        label = "buy & hold" if c == "base_always_up" else c
        ax.plot(pd.to_datetime(eq.index), eq.values, lw=2.4 if c == "base_always_up" else 1.4, label=label)
    ax.set_yscale("log")
    ax.set_title(f"GOOG timing: hold when P(up) > {a.threshold}, else cash (out-of-sample)")
    ax.grid(alpha=.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "ml_timing.png", dpi=150)
    plt.close(fig)

    labeled = data.dropna(subset=["y"])
    split = int(len(labeled) * 0.7)
    tr, te = labeled.iloc[:split], labeled.iloc[split:]
    rf = models()["random_forest"].fit(tr[feats], tr["y"])
    imp = permutation_importance(rf, te[feats], te["y"], scoring="roc_auc", n_repeats=30, random_state=SEED)
    imp_df = pd.DataFrame({"feature": feats, "importance": imp.importances_mean, "std": imp.importances_std}) \
        .sort_values("importance")
    imp_df.to_csv(out / "ml_feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp_df["feature"], imp_df["importance"], xerr=imp_df["std"], color="#4C72B0")
    ax.axvline(0, color="gray", lw=1)
    ax.set_title(f"Permutation importance (random forest, AUC drop)\ntrain {tr.index[0]}~{tr.index[-1]}, test {te.index[0]}~{te.index[-1]}")
    fig.tight_layout()
    fig.savefig(out / "ml_feature_importance.png", dpi=150)
    plt.close(fig)

    # 5) 다음 달 예측 (참고용)
    last = pred.index[-1]
    print(f"\n{last} 말 기준 다음 달 GOOG 상승 확률 (참고용):")
    for c in ml_cols:
        print(f"  {c:14s} {pred.loc[last, c]:.1%}")
    print(f"\n결과 저장: {out.resolve()}")


if __name__ == "__main__":
    main()
