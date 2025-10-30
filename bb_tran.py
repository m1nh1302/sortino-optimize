from backtesting import Backtest, Strategy
from backtesting.lib import crossover
import pandas as pd
import numpy as np
from joblib import load
from itertools import product
import matplotlib.pyplot as plt

RISK_FREE_ANNUAL = 0.0  # thường để 0 cho crypto

def _rf_per_period(rf_ann: float, ppy: int) -> float:
    return rf_ann / ppy

def downside_dev_per_period(returns: pd.Series, rf_ann: float, ppy: int) -> float:
    """Downside deviation (per-period)"""
    if returns.empty:
        return np.nan
    rf_p = _rf_per_period(rf_ann, ppy)
    downside = np.clip(returns - rf_p, a_max=0, a_min=None)
    return float(np.sqrt((downside**2).mean()))

def sortino_from_equity(stats, rf_ann: float, ppy: int) -> float:
    """Tính Sortino ratio annualized từ equity curve của Backtesting.py"""
    eq = stats['_equity_curve']['Equity']
    rets = eq.pct_change().dropna()
    if rets.empty:
        return np.nan
    mu_p   = rets.mean()
    mu_ann = (1 + mu_p) ** ppy - 1
    dd_p   = downside_dev_per_period(rets, rf_ann, ppy)
    if not np.isfinite(dd_p) or dd_p <= 0:
        return np.nan
    dd_ann = dd_p * np.sqrt(ppy)
    return float((mu_ann - rf_ann) / dd_ann)

def infer_ppy(idx):
    """Tự suy ra số periods mỗi năm từ khoảng cách trung vị giữa các bar."""
    if len(idx) < 3:
        return 252  # fallback cho daily
    dt = idx.to_series().diff().dropna().median()
    sec = max(1.0, dt.total_seconds())
    # ví dụ 1h → ~8760 bar/năm, 15m → ~35040, 4h → ~2190, v.v.
    ppy = int(round(365 * 24 * 3600 / sec))
    return max(48, min(ppy, 500_000))

def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()

def _tr(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    a = (high - low).abs()
    b = (high - prev_close).abs()
    c = (low - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)

def _atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int) -> pd.Series:
    tr = _tr(high, low, close)
    # Wilder’s smoothing (EMA với alpha=1/n gần đúng)
    return tr.ewm(alpha=1/n, adjust=False).mean()

def _adx(high: pd.Series, low: pd.Series, close: pd.Series, n: int) -> pd.Series:
    up_move   = high.diff()
    down_move = -low.diff()
    plus_dm  = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_dm  = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=high.index)

    tr_n = _tr(high, low, close).ewm(alpha=1/n, adjust=False).mean()
    pdi  = 100 * (plus_dm.ewm(alpha=1/n, adjust=False).mean()  / tr_n).replace([np.inf, -np.inf], np.nan)
    mdi  = 100 * (minus_dm.ewm(alpha=1/n, adjust=False).mean() / tr_n).replace([np.inf, -np.inf], np.nan)

    dx = ( (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan) ) * 100
    adx = dx.ewm(alpha=1/n, adjust=False).mean()
    return adx.fillna(0.0)

def _roc(close: pd.Series, n: int) -> pd.Series:
    return close.pct_change(n)

class bb_tran(Strategy):
    # === các tham số để optimize ===
    adx_period: int = 14   # sẽ được grid-search
    mom_n: int     = 20    # số bar momentum (ROC)
    atr_mult: float = 2.0  # stop ATR multiplier

    # === cố định/tuỳ chỉnh thêm nếu muốn ===
    adx_threshold: float = 20.0   # chỉ trade khi trend tương đối rõ
    atr_period: int = 14

    def init(self):
        h, l, c = pd.Series(self.data.High), pd.Series(self.data.Low), pd.Series(self.data.Close)

        # Chỉ báo
        self.adx = self.I(lambda hh, ll, cc, n: _adx(pd.Series(hh), pd.Series(ll), pd.Series(cc), int(n)).values,
                          self.data.High, self.data.Low, self.data.Close, self.adx_period)

        self.mom = self.I(lambda cc, n: _roc(pd.Series(cc), int(n)).values,
                          self.data.Close, self.mom_n)

        self.atr = self.I(lambda hh, ll, cc, n: _atr(pd.Series(hh), pd.Series(ll), pd.Series(cc), int(n)).values,
                          self.data.High, self.data.Low, self.data.Close, self.atr_period)

        # lưu stop đang theo dõi (trailing)
        self._trail_stop = None

    def next(self):
        price = float(self.data.Close[-1])
        adx_v = float(self.adx[-1])
        mom_v = float(self.mom[-1])
        atr_v = float(self.atr[-1])

        # Tín hiệu vào lệnh: momentum dương + ADX trên ngưỡng
        entry_long = (mom_v > 0) and (adx_v >= self.adx_threshold)

        if not self.position:
            if entry_long:
                self.buy()
                # khởi tạo stop theo ATR
                self._trail_stop = price - self.atr_mult * atr_v
        else:
            # Cập nhật trailing stop (chỉ kéo lên, không hạ xuống)
            new_stop = price - self.atr_mult * atr_v
            if self._trail_stop is None:
                self._trail_stop = new_stop
            else:
                self._trail_stop = max(self._trail_stop, new_stop)

            # Điều kiện thoát: chạm trailing stop HOẶC momentum âm HOẶC ADX tụt dưới ngưỡng
            exit_cond = (price <= self._trail_stop) or (mom_v <= 0) or (adx_v < self.adx_threshold)
            if exit_cond:
                self.position.close()
                self._trail_stop = None

def manual_optimize_sortino(bt, ppy, rf_ann,
                            adx_period_seq=range(7, 31, 2),
                            mom_n_seq=range(10, 61, 5),
                            atr_mult_seq=(1.0, 1.5, 2.0, 2.5),
                            top_k=10,
                            min_trades=None,
                            max_dd=None):
    """
    Grid-search thủ công tối ưu theo Sortino (annualized) dùng bt.run().
    Trả về: best_stats (Series), best_params (dict), res (DataFrame).
    Có thể đặt ràng buộc: min_trades (>=), max_dd (>=, ví dụ -50).
    """
    rows = []
    best_score = -np.inf
    best_stats = None
    best_params = None

    for adx_p, mom_n, atr_m in product(adx_period_seq, mom_n_seq, atr_mult_seq):
        try:
            stats = bt.run(adx_period=adx_p, mom_n=mom_n, atr_mult=atr_m)

            # ràng buộc (nếu có)
            if (min_trades is not None and stats['# Trades'] < min_trades) or \
               (max_dd is not None and stats['Max. Drawdown [%]'] < max_dd):
                score = -np.inf
            else:
                score = sortino_from_equity(stats, rf_ann, ppy)

            rows.append({
                "adx_period": adx_p,
                "mom_n": mom_n,
                "atr_mult": atr_m,
                "Sortino": score,
                "Return_%": stats['Return [%]'],
                "Sharpe": stats.get('Sharpe Ratio', np.nan),
                "MaxDD_%": stats['Max. Drawdown [%]'],
                "Trades": stats['# Trades'],
                "WinRate_%": stats['Win Rate [%]'],
            })

            if np.isfinite(score) and score > best_score:
                best_score = score
                best_stats = stats
                best_params = {"adx_period": adx_p, "mom_n": mom_n, "atr_mult": atr_m}

        except Exception as e:
            rows.append({
                "adx_period": adx_p, "mom_n": mom_n, "atr_mult": atr_m,
                "error": str(e), "Sortino": np.nan, "Return_%": np.nan,
                "Sharpe": np.nan, "MaxDD_%": np.nan, "Trades": np.nan, "WinRate_%": np.nan
            })

    res = pd.DataFrame(rows).sort_values(["Sortino","Return_%"], ascending=[False, False])
    print("\n=== Top kết quả theo Sortino ===")
    print(res.head(top_k))
    return best_stats, best_params, res

# ===== Load data (sửa: dùng load() thay vì joblib.load) =====
datas = load('/home/dmin/CODE/BACKTEST/data/1h.joblib')

df = datas['ETHUSDT'].copy()
df.columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
df.set_index('Date', inplace=True)
df.index = pd.to_datetime(df.index, utc=True)
df = df[['Open', 'High', 'Low', 'Close', 'Volume']].sort_index()
df = df[~df.index.duplicated(keep='last')].dropna()

# ===== SPLIT 70/30 (chronological) =====
split_idx = int(len(df) * 0.7)
df_train = df.iloc[:split_idx].copy()
df_test  = df.iloc[split_idx:].copy()

print(f"[INFO] Train bars: {len(df_train)} | Test bars: {len(df_test)} | "
      f"Start: {df_train.index[0]} → Split: {df_test.index[0]} → End: {df_test.index[-1]}")

ppy = infer_ppy(df.index)          # cùng khung thời gian → dùng chung ppy
print(f"[INFO] inferred periods-per-year: {ppy}")

# ===== BACKTEST OBJECTS =====
bt_train = Backtest(
    df_train, bb_tran,
    cash=1_000_000, commission=.0004, exclusive_orders=True
)

bt_test = Backtest(
    df_test, bb_tran,
    cash=1_000_000, commission=.0004, exclusive_orders=True
)

# ===== QUICK BASELINE =====
stats_tr_base = bt_train.run()
print("\n=== TRAIN BASELINE ===")
print(stats_tr_base[['Return [%]','Max. Drawdown [%]','# Trades']])
print("Sortino (train baseline):", sortino_from_equity(stats_tr_base, RISK_FREE_ANNUAL, ppy))

# ===== MANUAL GRID-SEARCH (Sortino on TRAIN) =====
best_stats, best_params, res_tbl = manual_optimize_sortino(
    bt_train, ppy, RISK_FREE_ANNUAL,
    adx_period_seq=range(7, 31, 2),
    mom_n_seq=range(10, 61, 5),
    atr_mult_seq=(1.0, 1.5, 2.0, 2.5),
    top_k=10,
    # ràng buộc tùy chọn để tránh config quá “mỏng”:
    min_trades=30,      # yêu cầu ít nhất 30 lệnh
    max_dd=-70          # MaxDD >= -70% (đỡ cực đoan)
)

print("\n=== BEST ON TRAIN (by Sortino) ===")
print(best_params)
print(best_stats[['Return [%]','Max. Drawdown [%]','# Trades']])
print("Best Sortino (train):", sortino_from_equity(best_stats, RISK_FREE_ANNUAL, ppy))

# ===== EVALUATE ON TEST (OOS) =====
stats_test = bt_test.run(**best_params)
print("\n=== TEST PERFORMANCE (out-of-sample) ===")
print(stats_test[['Return [%]','Max. Drawdown [%]','# Trades']])
print("Sortino (test):", sortino_from_equity(stats_test, RISK_FREE_ANNUAL, ppy))

# ===== SAVE GRID RESULTS =====
res_tbl.to_csv("opt_sortino_results_train.csv", index=False)
print("Saved -> opt_sortino_results_train.csv")
equity_curve = stats_test['_equity_curve'][['Equity']]
equity_curve.plot(title='Equity Curve - TEST Set', figsize=(10,5))
plt.xlabel("Time")
plt.ylabel("Equity ($)")
plt.grid(True)
plt.tight_layout()
plt.show()

# hoặc dùng built-in Backtesting plot (interactive)
bt_test.plot(resample=False, open_browser=False)

# Sau khi manual_optimize_sortino xong:
print("\n=== TEST 10 BEST CONFIGURATIONS (OOS EVALUATION) ===")

# lấy 10 config tốt nhất từ bảng res_tbl
top_n = 10
top_params = res_tbl.head(top_n)[["adx_period", "mom_n", "atr_mult"]].to_dict(orient="records")

results_test = []

for i, params in enumerate(top_params, 1):
    try:
        stats_t = bt_test.run(**params)
        sortino_t = sortino_from_equity(stats_t, RISK_FREE_ANNUAL, ppy)
        results_test.append({
            "Rank": i,
            "adx_period": params["adx_period"],
            "mom_n": params["mom_n"],
            "atr_mult": params["atr_mult"],
            "Return_%": stats_t["Return [%]"],
            "MaxDD_%": stats_t["Max. Drawdown [%]"],
            "Trades": stats_t["# Trades"],
            "WinRate_%": stats_t["Win Rate [%]"],
            "Sortino_test": sortino_t
        })
        print(f"[{i}/{top_n}] done:", params, "→ Sortino_test:", round(sortino_t, 3))
    except Exception as e:
        print(f"[{i}/{top_n}] ERROR:", params, e)

# gộp kết quả test của top 10
res_test10 = pd.DataFrame(results_test).sort_values("Sortino_test", ascending=False)
print("\n=== TOP 10 PERFORMANCE ON TEST ===")
print(res_test10)

# lưu CSV
res_test10.to_csv("opt_sortino_top10_test.csv", index=False)
print("Saved -> opt_sortino_top10_test.csv")

# Plot equity của best test config (Top 1)
best_params_test = res_test10.iloc[0][["adx_period","mom_n","atr_mult"]].to_dict()
stats_best_test = bt_test.run(**best_params_test)

equity_curve = stats_best_test["_equity_curve"][["Equity"]]
equity_curve.plot(title=f"Equity Curve - TEST (Best Config {best_params_test})",
                  figsize=(10,5), grid=True)
plt.xlabel("Time")
plt.ylabel("Equity ($)")
plt.tight_layout()
plt.show()