# -*- coding: utf-8 -*-
"""
Модель Монте-Карло для выбора лучшего из трёх инвестиционных портфелей.
Исходные данные: отчёт Portfolio Visualizer (Asset Allocation Report от 22.11.2026).
Зависимости: numpy, pandas, matplotlib.  Запуск: python monte_carlo_model.py
"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# 1. ИСХОДНЫЕ ДАННЫЕ ИЗ ОТЧЁТА (стр. 2-3 и 17)
# ----------------------------------------------------------------------------
ASSETS = ["US Stock Market", "US Large Cap Value", "Total US Bond Market", "Gold"]
CAGR = np.array([0.1104, 0.1044, 0.0489, 0.0589])   # годовая геометрическая доходность
VOL  = np.array([0.1538, 0.1482, 0.0425, 0.1546])   # годовое стандартное отклонение
CORR = np.array([[ 1.00,  0.93, 0.17,  0.00],
                 [ 0.93,  1.00, 0.16, -0.01],
                 [ 0.17,  0.16, 1.00,  0.20],
                 [ 0.00, -0.01, 0.20,  1.00]])      # корреляции по месячным доходностям
WEIGHTS = np.array([[0.25, 0.10, 0.50, 0.15],       # Портфель 1
                    [0.40, 0.20, 0.30, 0.10],       # Портфель 2
                    [0.50, 0.30, 0.10, 0.10]])      # Портфель 3
NAMES = ["Портфель 1", "Портфель 2", "Портфель 3"]
SITE = {  # показатели сайта за 1987-2026 для проверки модели
    "CAGR": [0.0761, 0.0902, 0.1011], "Vol": [0.0658, 0.0941, 0.1208],
    "MDD": [-0.1646, -0.3064, -0.4148], "Sharpe": [0.68, 0.64, 0.61],
    "Sortino": [1.03, 0.94, 0.88]}

# ----------------------------------------------------------------------------
# 2. ДОПУЩЕНИЯ МОДЕЛИ
# ----------------------------------------------------------------------------
INIT = 10_000          # начальный капитал, $
N_SIM = 10_000         # число сценариев
HORIZONS = [5, 10, 20] # горизонты, лет
MAIN_H = 10            # основной горизонт
RF = 0.031             # безрисковая ставка (восстановлена из коэффициентов Шарпа отчёта)
INFL = 0.0284          # инфляция (из отношения номинальной и реальной доходности отчёта)
SEED = 2026
REBAL = 12             # ребалансировка раз в 12 месяцев (в январе)
BLOCK = 36             # длина блока бутстрапа, месяцев (сохраняет затяжные просадки)
OUT = "out"
os.makedirs(OUT, exist_ok=True)

# месячные параметры нормального распределения простых доходностей
g_m = (1 + CAGR) ** (1 / 12) - 1          # месячная геометрическая доходность
s_m = VOL / np.sqrt(12)                   # месячная волатильность
mu_m = g_m + s_m ** 2 / 2                 # арифметическая средняя (чтобы геом. = CAGR)
COV = np.outer(s_m, s_m) * CORR
CHOL = np.linalg.cholesky(COV)            # разложение Холецкого


def simulate_assets(n, months, rng):
    """Коррелированные месячные доходности активов, форма (n, months, 4)."""
    z = rng.standard_normal((n, months, 4))
    return mu_m + z @ CHOL.T


def portfolio_paths(r, w, init=INIT, rebal=REBAL):
    """Стоимость портфеля по месяцам с ребалансировкой раз в год."""
    n, months, _ = r.shape
    hold = np.tile(w * init, (n, 1))
    val = np.empty((n, months + 1)); val[:, 0] = init
    for t in range(months):
        if t > 0 and t % rebal == 0:
            hold = val[:, t, None] * w          # возврат к целевым весам
        hold = hold * (1 + r[:, t, :])
        val[:, t + 1] = hold.sum(axis=1)
    return val


def path_metrics(val):
    """Показатели каждого сценария: капитал, CAGR, просадка, Шарп, Сортино."""
    n, m1 = val.shape; months = m1 - 1; years = months / 12
    ret = val[:, 1:] / val[:, :-1] - 1
    term = val[:, -1]
    cagr = (term / val[:, 0]) ** (1 / years) - 1
    peak = np.maximum.accumulate(val, axis=1)
    dd = val / peak - 1
    mdd = dd.min(axis=1)
    ex = ret - RF / 12
    sharpe = ex.mean(1) / ex.std(1, ddof=1) * np.sqrt(12)
    down = np.sqrt((np.minimum(ex, 0) ** 2).mean(1))
    sortino = ex.mean(1) * 12 / (down * np.sqrt(12))
    under = (dd < 0); streak = np.zeros(n); longest = np.zeros(n)
    for t in range(months + 1):
        streak = np.where(under[:, t], streak + 1, 0)
        longest = np.maximum(longest, streak)
    vol = ret.std(1, ddof=1) * np.sqrt(12)
    return dict(term=term, cagr=cagr, mdd=mdd, sharpe=sharpe, sortino=sortino,
                under=longest, vol=vol)


def summarize(m, years):
    """Сводные показатели по трём критериям."""
    q = lambda x, p: float(np.percentile(x, p))
    return {
        "median_capital": q(m["term"], 50), "mean_capital": float(m["term"].mean()),
        "p5_capital": q(m["term"], 5), "p25_capital": q(m["term"], 25),
        "p75_capital": q(m["term"], 75), "p95_capital": q(m["term"], 95),
        "prob_loss": float((m["term"] < INIT).mean()),
        "prob_real_loss": float((m["term"] < INIT * (1 + INFL) ** years).mean()),
        "median_cagr": q(m["cagr"], 50),
        "mean_mdd": float(m["mdd"].mean()), "median_mdd": q(m["mdd"], 50),
        "p95_mdd": q(m["mdd"], 5),                     # 95-й перцентиль глубины (худшие 5%)
        "prob_mdd20": float((m["mdd"] < -0.20).mean()),
        "prob_mdd30": float((m["mdd"] < -0.30).mean()),
        "median_under": q(m["under"], 50),
        "median_sharpe": q(m["sharpe"], 50), "median_sortino": q(m["sortino"], 50),
        "median_calmar": q(m["cagr"] / -m["mdd"], 50),
    }


def run_horizon(years, seed=SEED, source="normal", hist=None):
    rng = np.random.default_rng(seed)
    months = years * 12
    if source == "normal":
        r = simulate_assets(N_SIM, months, rng)
        paths = [portfolio_paths(r, w) for w in WEIGHTS]
    else:  # бутстрап реальных месячных доходностей портфелей (блоки по 36 месяцев)
        paths = bootstrap_paths(hist, months, N_SIM, rng)
    mets = [path_metrics(p) for p in paths]
    return paths, mets


def bootstrap_paths(hist, months, n, rng, block=BLOCK):
    """Блочный бутстрап: случайные блоки реальных месяцев (одни и те же для 3 портфелей)."""
    H = hist.shape[0]; nb = int(np.ceil(months / block))
    starts = rng.integers(0, H - block + 1, size=(n, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :months]
    out = []
    for j in range(hist.shape[1]):
        ret = hist[idx, j]
        out.append(INIT * np.concatenate([np.ones((n, 1)), np.cumprod(1 + ret, axis=1)], axis=1))
    return out


# ----------------------------------------------------------------------------
# 3. ПРОВЕРКА МОДЕЛИ НА ДАННЫХ САЙТА
# ----------------------------------------------------------------------------
def _val_rows(model, mets):
    rows = []
    for j, m in enumerate(mets):
        rows.append({
            "Модель": model, "Портфель": NAMES[j],
            "CAGR модель (медиана)": np.median(m["cagr"]), "CAGR сайт": SITE["CAGR"][j],
            "Волатильность модель": np.median(m["vol"]), "Волатильность сайт": SITE["Vol"][j],
            "Просадка модель (медиана)": np.median(m["mdd"]), "Просадка сайт": SITE["MDD"][j],
            "Перцентиль сайта по просадке, %": float((m["mdd"] > SITE["MDD"][j]).mean() * 100),
            "Шарп модель": np.median(m["sharpe"]), "Шарп сайт": SITE["Sharpe"][j],
            "Сортино модель": np.median(m["sortino"]), "Сортино сайт": SITE["Sortino"][j]})
    return rows


def validate(hist=None):
    """Модель воспроизводит те же 39,75 лет (477 месяцев), что и отчёт."""
    rng = np.random.default_rng(SEED + 1)
    r = simulate_assets(N_SIM, 477, rng)
    mets = [path_metrics(portfolio_paths(r, w)) for w in WEIGHTS]
    rows = _val_rows("А: нормальная", mets)
    if hist is not None:
        pb = bootstrap_paths(hist, 477, N_SIM, np.random.default_rng(SEED + 2))
        rows += _val_rows("Б: бутстрап", [path_metrics(p) for p in pb])
    return pd.DataFrame(rows), mets


# ----------------------------------------------------------------------------
# 4. МНОГОКРИТЕРИАЛЬНЫЙ ВЫБОР
# ----------------------------------------------------------------------------
PROFILES = {"Консервативный": (0.20, 0.50, 0.30),   # (капитал, просадки, эффективность)
            "Умеренный":      (1/3, 1/3, 1/3),
            "Агрессивный":    (0.60, 0.20, 0.20)}


def criteria_table(summ):
    """Три показателя выбора: медиана капитала, 95-я перц. просадки, медиана Шарпа."""
    return pd.DataFrame({
        "K1 капитал": [s["median_capital"] for s in summ],
        "K2 просадка": [s["p95_mdd"] for s in summ],       # отрицательное; больше = лучше
        "K3 Шарп": [s["median_sharpe"] for s in summ]}, index=NAMES)


def normalize(df):
    return (df - df.min()) / (df.max() - df.min())        # 1 = лучший, 0 = худший


def scores(df, w):
    return normalize(df).values @ np.array(w)


def stability(df, n=100_000, seed=7):
    rng = np.random.default_rng(seed)
    W = rng.dirichlet([1, 1, 1], size=n)
    S = normalize(df).values @ W.T
    return np.bincount(S.argmax(axis=0), minlength=3) / n


# ----------------------------------------------------------------------------
# 5. ГРАФИКИ
# ----------------------------------------------------------------------------
COL = ["#2E75B6", "#404040", "#2CA02C"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def fan_chart(paths, years, fname):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    x = np.arange(paths[0].shape[1]) / 12
    for j, ax in enumerate(axs):
        p = np.percentile(paths[j], [5, 25, 50, 75, 95], axis=0)
        ax.fill_between(x, p[0], p[4], color=COL[j], alpha=.15, label="5–95%")
        ax.fill_between(x, p[1], p[3], color=COL[j], alpha=.30, label="25–75%")
        ax.plot(x, p[2], color=COL[j], lw=2, label="медиана")
        ax.set_title(NAMES[j]); ax.set_xlabel("лет"); ax.grid(alpha=.3)
        ax.set_yscale("log")
    axs[0].set_ylabel("Капитал, $ (лог. шкала)"); axs[0].legend(loc="upper left")
    fig.tight_layout(); fig.savefig(f"{OUT}/{fname}", dpi=160); plt.close(fig)


def hist_capital(mets, fname):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    hi = np.percentile(np.concatenate([m["term"] for m in mets]), 99)
    bins = np.linspace(0, hi, 70)
    for j, m in enumerate(mets):
        ax.hist(m["term"], bins=bins, alpha=.5, color=COL[j], label=NAMES[j], density=True)
        ax.axvline(np.median(m["term"]), color=COL[j], ls="--")
    ax.set_xlabel("Итоговый капитал, $"); ax.set_ylabel("Плотность"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/{fname}", dpi=160); plt.close(fig)


def hist_mdd(mets, fname):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bins = np.linspace(-0.8, 0, 70)
    for j, m in enumerate(mets):
        ax.hist(m["mdd"], bins=bins, alpha=.5, color=COL[j], label=NAMES[j], density=True)
        ax.axvline(np.percentile(m["mdd"], 5), color=COL[j], ls="--")
    ax.set_xlabel("Максимальная просадка в сценарии"); ax.set_ylabel("Плотность")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/{fname}", dpi=160); plt.close(fig)


def hist_sharpe(mets, fname):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bins = np.linspace(-0.5, 2.0, 70)
    for j, m in enumerate(mets):
        ax.hist(m["sharpe"], bins=bins, alpha=.5, color=COL[j], label=NAMES[j], density=True)
        ax.axvline(np.median(m["sharpe"]), color=COL[j], ls="--")
    ax.set_xlabel("Коэффициент Шарпа в сценарии"); ax.set_ylabel("Плотность"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/{fname}", dpi=160); plt.close(fig)


def validation_chart(mets, fname):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for j, ax in enumerate(axs):
        m = mets[j]
        ax.hist(m["mdd"], bins=60, color=COL[j], alpha=.6, density=True)
        ax.axvline(SITE["MDD"][j], color="red", lw=2, label="сайт")
        ax.axvline(np.median(m["mdd"]), color="black", ls="--", label="медиана модели")
        ax.set_title(NAMES[j]); ax.set_xlabel("Макс. просадка за 39,75 лет"); ax.grid(alpha=.3)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axs[0].legend(); fig.tight_layout(); fig.savefig(f"{OUT}/{fname}", dpi=160); plt.close(fig)


def weight_chart(df, fname):
    """Оценки портфелей в зависимости от веса критерия «капитал» (остальное делится поровну)."""
    wc = np.linspace(0, 1, 101); N = normalize(df).values
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for j in range(3):
        y = [N[j] @ np.array([w, (1 - w) / 2, (1 - w) / 2]) for w in wc]
        ax.plot(wc, y, color=COL[j], lw=2, label=NAMES[j])
    ax.set_xlabel("Вес критерия «итоговый капитал»"); ax.set_ylabel("Интегральная оценка")
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(f"{OUT}/{fname}", dpi=160); plt.close(fig)


def scores_chart(res, fname):
    fig, ax = plt.subplots(figsize=(9, 4.2)); x = np.arange(3); wd = .25
    for j in range(3):
        ax.bar(x + (j - 1) * wd, [res[p][j] for p in PROFILES], wd, color=COL[j], label=NAMES[j])
    ax.set_xticks(x); ax.set_xticklabels(list(PROFILES)); ax.set_ylabel("Интегральная оценка")
    ax.legend(); ax.grid(alpha=.3, axis="y"); fig.tight_layout(); fig.savefig(f"{OUT}/{fname}", dpi=160); plt.close(fig)


# ----------------------------------------------------------------------------
# 6. ОСНОВНОЙ ЗАПУСК
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    results = {}
    # 6.1 проверка модели
    hist = pd.read_csv("portfolio_monthly_returns.csv")[["P1", "P2", "P3"]].values \
        if os.path.exists("portfolio_monthly_returns.csv") else None
    val_df, val_mets = validate(hist)
    val_df.to_csv(f"{OUT}/validation.csv", index=False)
    validation_chart(val_mets, "fig_validation.png")
    # 6.2 симуляция на разных горизонтах
    store = {}
    for h in HORIZONS:
        paths, mets = run_horizon(h)
        store[h] = (paths, mets)
        summ = [summarize(m, h) for m in mets]
        results[f"normal_{h}"] = summ
        crit = criteria_table(summ)
        results[f"criteria_{h}"] = crit.to_dict()
        results[f"profiles_{h}"] = {k: scores(crit, w).tolist() for k, w in PROFILES.items()}
        results[f"stability_{h}"] = stability(crit).tolist()
        # парные вероятности
        T = [m["term"] for m in mets]
        results[f"pairs_{h}"] = {"P3>P1": float((T[2] > T[0]).mean()), "P3>P2": float((T[2] > T[1]).mean()),
                                 "P2>P1": float((T[1] > T[0]).mean())}
    paths, mets = store[MAIN_H]
    fan_chart(paths, MAIN_H, "fig_fan.png")
    hist_capital(mets, "fig_capital.png"); hist_mdd(mets, "fig_mdd.png"); hist_sharpe(mets, "fig_sharpe.png")
    crit = criteria_table(results[f"normal_{MAIN_H}"])
    weight_chart(crit, "fig_weights.png")
    scores_chart(results[f"profiles_{MAIN_H}"], "fig_scores.png")
    # 6.3 робастность: бутстрап реальных месячных доходностей портфелей из отчёта
    if hist is not None:
        for h in HORIZONS:
            _, mets_b = run_horizon(h, seed=SEED + 5, source="bootstrap", hist=hist)
            summ_b = [summarize(m, h) for m in mets_b]
            results[f"boot_{h}"] = summ_b
            cb = criteria_table(summ_b)
            results[f"boot_criteria_{h}"] = cb.to_dict()
            results[f"boot_profiles_{h}"] = {k: scores(cb, w).tolist() for k, w in PROFILES.items()}
            results[f"boot_stability_{h}"] = stability(cb).tolist()
    json.dump(results, open(f"{OUT}/results.json", "w"), ensure_ascii=False, indent=1)
    print(val_df.round(4).to_string())
    print(criteria_table(results[f"normal_{MAIN_H}"]))
    print(results[f"profiles_{MAIN_H}"], results[f"stability_{MAIN_H}"])
