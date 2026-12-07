# GOOG 적립식·리밸런싱 백테스트

구글(Alphabet Class C, `GOOG`)을 매달 일정 금액씩 사는 **적립식(DCA)** 투자를
일시 투자(거치식), S&P500(`SPY`)·나스닥100(`QQQ`) 적립, 그리고 **연 1회 리밸런싱** 포트폴리오와 비교합니다.

![10년 적립식 평가금액 추이](output/growth_10y.png)

## 실행

```bash
pip install -r requirements.txt

python backtest.py                         # Yahoo Finance에서 최신 월간 데이터 다운로드 후 실행
python backtest.py --csv data/prices.csv   # 저장된 데이터로 실행 (인터넷 불필요)
python backtest.py --monthly 500 --periods 3 5 10 --out my_output
```

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--csv` | 없음 | `month,GOOG,SPY,QQQ` 형식 CSV. 없으면 `yfinance`로 다운로드 |
| `--monthly` | `1000` | 월 적립액 (USD) |
| `--periods` | `5 10 20` | 백테스트 기간 (년, 마지막 달 기준 역산) |
| `--out` | `output` | 결과 저장 폴더 |

## 비교하는 전략

| 전략 | 설명 |
|---|---|
| GOOG lump sum | 적립식과 같은 총액을 첫 달에 한 번에 투자 |
| GOOG / SPY / QQQ DCA | 매달 말 종가에 같은 금액 매수 |
| GOOG50/SPY50 DCA, no rebal | 매달 반반씩 매수, 비중 조정 없음 |
| GOOG50/SPY50 DCA, annual rebal | 매년 12월 말 50:50으로 되돌림 |
| GOOG30/QQQ70 DCA, annual rebal | 매년 12월 말 30:70으로 되돌림 |

전략은 `backtest.py`의 `STRATEGIES` 리스트에 한 줄 추가로 늘릴 수 있습니다.
다른 종목을 넣으려면 `TICKERS`에도 추가하세요.

```python
Strategy("TSLA30/SPY70 DCA, annual rebal", {"TSLA": .3, "SPY": .7}, rebalance=True)
```

## 지표

- **annualized** — 거치식은 CAGR, 적립식은 매달 넣은 돈의 시점을 반영한 **IRR**(내부수익률)
- **mdd** — 최대낙폭. 입금 효과를 뺀 시간가중 수익률 기준, 월말 종가 기준
- **sharpe_rf0** — 연수익률 ÷ 연변동성 (무위험수익률 0 가정)
- **rolling 5y DCA** — 가능한 모든 시작 달에서 5년 적립했을 때의 누적수익률 분포

## 결과 (2026년 12월 기준 데이터, 월 $1,000)

| 기간 | GOOG 적립 | SPY 적립 | QQQ 적립 | GOOG50/SPY50 리밸런싱 |
|---|---|---|---|---|
| 5년 | $109k (IRR 23.8%) | $88k (15.1%) | $94k (17.7%) | $100k (20.2%) |
| 10년 | $382k (21.9%) | $253k (14.2%) | $306k (17.8%) | $321k (18.7%) |
| 20년 | $2.49M (20.0%) | $1.07M (13.2%) | $1.84M (17.6%) | $1.74M (17.2%) |

- GOOG는 수익률이 가장 높지만 변동성(연 28%)이 SPY의 약 2배, 20년 최대낙폭 -59%
- 위험 대비 성과(수익/변동성)는 QQQ 0.83 > SPY 0.69 > GOOG 0.62
- 50:50 리밸런싱은 수익률을 크게 바꾸기보다 낙폭을 줄이는 효과 (10년 MDD -40% → -29%)

전체 결과는 `output/backtest_results.csv`, `output/risk_stats.csv`에 저장됩니다.

## 한계

- 데이터: Yahoo Finance 월간 수정종가(배당·분할 반영). 2014년 이전 GOOG는 분할 전 구글 주가를 조정한 값
- 수수료·환율(원/달러)·세금(해외주식 양도소득세 등) 미반영
- 월말 종가만 쓰므로 실제 장중 낙폭은 더 클 수 있음
- 이미 성공한 종목을 사후에 고른 **생존/선택 편향**이 있음

> 교육·연구 목적의 코드입니다. 투자 권유가 아니며, 과거 수익률은 미래를 보장하지 않습니다.
