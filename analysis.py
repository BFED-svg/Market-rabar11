import numpy as np
import pandas as pd
from scipy.stats import norm

from config import (MIN_SESSION_FRACTION, MOMENTUM_BARS, NEAR_EXPIRY_DAYS, TIMEFRAMES,
                    VOL_W_IMPLIED, VOL_W_IMPLIED_PROXY)

RISK_FREE = 0.045
DEFAULT_IV = 0.22
IV_MIN, IV_MAX = 0.05, 1.5          # відсікає сміттєві IV з неліквідних страйків
FALLBACK_T = 1.0 / 252.0
MIN_T = 0.25 / 365.0                # 0DTE: не менше чверті доби, щоб гамма не вибухала


def _r(x, nd=1):
    if x is None:
        return None
    try:
        if np.isnan(x):
            return None
    except TypeError:
        pass
    return round(float(x), nd)


def _bs_gamma(S, K, T, r, sigma):
    """Гамма Блека-Шоулза; працює з масивами (broadcast)."""
    S, K, T, sigma = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (S, K, T, sigma)))
    out = np.zeros(S.shape)
    valid = (S > 0) & (K > 0) & (T > 0) & (sigma > 0)
    if valid.any():
        s, k, t, v = S[valid], K[valid], T[valid], sigma[valid]
        d1 = (np.log(s / k) + (r + 0.5 * v ** 2) * t) / (v * np.sqrt(t))
        out[valid] = norm.pdf(d1) / (s * v * np.sqrt(t))
    return out


def _years_to_expiry(exp, now: pd.Timestamp) -> float:
    """Реальний час до експірації (раніше скрізь було 1/252)."""
    try:
        d = pd.to_datetime(str(exp))
        if pd.isna(d):
            return FALLBACK_T
        if d.tzinfo is not None:
            d = d.tz_convert("UTC").tz_localize(None)
        expiry = d.normalize() + pd.Timedelta(hours=21)   # ≈ закриття США в UTC
        return max((expiry - now).total_seconds() / 86400.0 / 365.0, MIN_T)
    except Exception:
        return FALLBACK_T


# ───────────────────── Профіль сесії: POC, Value Area, VWAP ─────────────────────

def _session_profile(candles: pd.DataFrame, bins: int = 40, va_pct: float = 0.70) -> dict:
    empty = {"poc": None, "vah": None, "val": None, "vwap": None, "vwap_series": None, "volume_based": False}
    if candles is None or candles.empty:
        return empty

    key = candles["Session"] if "Session" in candles.columns else candles["Time"].dt.date
    s = candles[key == key.iloc[-1]]
    if len(s) < 12:                       # занадто мало свічок у новій сесії — беремо все вікно
        s = candles
    lo, hi = float(s["Low"].min()), float(s["High"].max())
    if not hi > lo:
        return empty

    vol = s["Volume"].fillna(0).astype(float).to_numpy()
    volume_based = bool(vol.sum() > 0)    # індекси (напр. ^GDAXI) не мають обсягу -> рахуємо за часом (TPO)
    weights = vol if volume_based else np.ones(len(s))

    edges = np.linspace(lo, hi, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    hist = np.zeros(bins)
    # Обсяг свічки розподіляється по всьому її діапазону Low-High, а не скидається в бін Close
    for l, h, w in zip(s["Low"].to_numpy(float), s["High"].to_numpy(float), weights):
        mask = (centers >= l) & (centers <= h)
        if not mask.any():
            mask = np.zeros(bins, dtype=bool)
            mask[int(np.argmin(np.abs(centers - (l + h) / 2)))] = True
        hist[mask] += w / mask.sum()

    poc_i = int(hist.argmax())
    total, acc = hist.sum(), hist[poc_i]
    lo_i = hi_i = poc_i
    while acc < va_pct * total and (lo_i > 0 or hi_i < bins - 1):
        up = hist[hi_i + 1] if hi_i < bins - 1 else -1.0
        dn = hist[lo_i - 1] if lo_i > 0 else -1.0
        if up >= dn:
            hi_i += 1
            acc += hist[hi_i]
        else:
            lo_i -= 1
            acc += hist[lo_i]

    vwap, vwap_series = None, None
    if volume_based:
        tp = ((s["High"] + s["Low"] + s["Close"]) / 3).astype(float)
        cum_v = np.cumsum(vol)
        cum_pv = np.cumsum(tp.to_numpy() * vol)
        with np.errstate(divide="ignore", invalid="ignore"):
            series = np.where(cum_v > 0, cum_pv / cum_v, np.nan)
        vwap_series = pd.DataFrame({"Time": s["Time"].to_numpy(), "VWAP": series}).dropna()
        vwap = float(vwap_series["VWAP"].iloc[-1]) if not vwap_series.empty else None

    return {"poc": float(centers[poc_i]), "vah": float(edges[hi_i + 1]), "val": float(edges[lo_i]),
            "vwap": vwap, "vwap_series": vwap_series, "volume_based": volume_based}


# ───────────────────── Опціонний блок: стіни, Max Pain, GEX, Gamma Flip ─────────────────────

def _empty_options() -> dict:
    return {"has_options": False, "call_wall": None, "put_wall": None, "max_pain": None, "net_gex_m": 0.0,
            "gamma_flip": None, "pcr": None, "strikes_chart": pd.DataFrame(), "gex_chart": pd.DataFrame()}


def _options_block(opt_df, etf_spot, ratio, iv_proxy, now) -> dict:
    res = _empty_options()
    if opt_df is None or opt_df.empty or etf_spot <= 0:
        return res

    df = opt_df[(opt_df["strike"] >= etf_spot * 0.92) & (opt_df["strike"] <= etf_spot * 1.08)].copy()
    if df.empty or (df["oi"].sum() + df["volume"].sum()) <= 0:
        return res

    res["has_options"] = True
    df["index_strike"] = df["strike"] * ratio
    df["interest"] = df["oi"] + df["volume"]

    t_by_exp = {e: _years_to_expiry(e, now) for e in df["exp"].unique()}
    # Для стін/GEX беремо лише найближчі експірації: дальні мають великий OI, але майже не впливають на сьогоднішній рух
    nearest_exp = min(t_by_exp, key=t_by_exp.get)
    keep = [e for e, t in t_by_exp.items() if e == nearest_exp or t * 365.0 <= NEAR_EXPIRY_DAYS]
    df = df[df["exp"].isin(keep)].copy()
    K = df["strike"].to_numpy(float)
    oi = df["oi"].to_numpy(float)
    sign = np.where(df["type"] == "C", 1.0, -1.0)
    iv_raw = pd.to_numeric(df["iv"], errors="coerce") if "iv" in df.columns else pd.Series(np.nan, index=df.index)
    iv = iv_raw.fillna(iv_proxy).clip(IV_MIN, IV_MAX).to_numpy(float)
    T = df["exp"].map(t_by_exp).to_numpy(float)

    # GEX у $ на 1% руху; дилерська конвенція: коли — плюс, путі — мінус
    gamma_now = _bs_gamma(etf_spot, K, T, RISK_FREE, iv)
    gex_rows = sign * gamma_now * oi * 100 * (etf_spot ** 2) * 0.01
    res["net_gex_m"] = float(gex_rows.sum() / 1e6)

    by_strike = pd.DataFrame({"strike": K, "gex": gex_rows}).groupby("strike", as_index=False).sum()
    res["gex_chart"] = pd.DataFrame({"index_strike": by_strike["strike"] * ratio,
                                     "net_gex_m": by_strike["gex"] / 1e6}).sort_values("index_strike")

    # Gamma Flip: ціна, де сумарний GEX міняє знак (гамма перераховується для кожної гіпотетичної ціни)
    grid = np.linspace(etf_spot * 0.94, etf_spot * 1.06, 49)
    G = _bs_gamma(grid[:, None], K[None, :], T[None, :], RISK_FREE, iv[None, :])
    total = (G * (sign * oi * 100)[None, :] * (grid[:, None] ** 2) * 0.01).sum(axis=1)
    sg = np.sign(total)
    cross = np.where(sg[:-1] * sg[1:] < 0)[0]
    if len(cross):
        roots = [grid[i] - total[i] * (grid[i + 1] - grid[i]) / (total[i + 1] - total[i]) for i in cross]
        res["gamma_flip"] = float(min(roots, key=lambda x: abs(x - etf_spot)) * ratio)

    calls, puts = df[df["type"] == "C"], df[df["type"] == "P"]

    def _wall(side, above: bool):
        if side.empty or side["interest"].sum() <= 0:
            return None
        part = side[side["strike"] >= etf_spot] if above else side[side["strike"] <= etf_spot]
        if part.empty or part["interest"].sum() <= 0:    # немає страйків з потрібного боку — глобальний максимум
            part = side
        agg = part.groupby("index_strike", as_index=False)["interest"].sum()   # сума по всіх врахованих експіраціях
        return float(agg.loc[agg["interest"].idxmax(), "index_strike"])

    res["call_wall"] = _wall(calls, above=True)      # спротив — над ціною
    res["put_wall"] = _wall(puts, above=False)       # підтримка — під ціною

    near = df[df["exp"] == nearest_exp]                         # Max Pain має сенс лише для однієї експірації
    n_calls, n_puts = near[near["type"] == "C"], near[near["type"] == "P"]
    strikes = np.sort(near["strike"].unique())
    if len(strikes) and near["oi"].sum() > 0:
        c_k, c_oi = n_calls["strike"].to_numpy(float), n_calls["oi"].to_numpy(float)
        p_k, p_oi = n_puts["strike"].to_numpy(float), n_puts["oi"].to_numpy(float)
        pains = [np.sum(np.maximum(0.0, s - c_k) * c_oi) + np.sum(np.maximum(0.0, p_k - s) * p_oi) for s in strikes]
        res["max_pain"] = float(strikes[int(np.argmin(pains))] * ratio)

    call_oi, put_oi = float(calls["oi"].sum()), float(puts["oi"].sum())
    res["pcr"] = (put_oi / call_oi) if call_oi > 0 else None

    piv = df.pivot_table(index="index_strike", columns="type", values="interest", aggfunc="sum", fill_value=0).reset_index()
    for col in ("C", "P"):
        if col not in piv.columns:
            piv[col] = 0
    res["strikes_chart"] = piv.sort_values("index_strike")
    return res


# ───────────────────── Волатильність, час сесії, імпульс ─────────────────────

def _session_key(candles: pd.DataFrame) -> pd.Series:
    return candles["Session"] if "Session" in candles.columns else candles["Time"].dt.date


def _hhmm(t: str) -> tuple:
    h, m = t.split(":")
    return int(h), int(m)


def _session_minutes(cfg: dict):
    sess = cfg.get("session")
    if not sess:
        return None
    (h1, m1), (h2, m2) = _hhmm(sess[0]), _hhmm(sess[1])
    return (h2 * 60 + m2) - (h1 * 60 + m1)


def _local(now: pd.Timestamp, tz: str) -> pd.Timestamp:
    return now.tz_localize("UTC").tz_convert(tz)


def _session_fraction(cfg: dict, now: pd.Timestamp) -> float:
    """Яка частка біржової сесії ще попереду. Поза сесією — 1.0 (попереду вся наступна)."""
    sess, tz = cfg.get("session"), cfg.get("tz")
    if not sess or not tz:
        return 1.0
    loc = _local(now, tz)
    if loc.weekday() >= 5:
        return 1.0
    (h1, m1), (h2, m2) = _hhmm(sess[0]), _hhmm(sess[1])
    start, end = loc.replace(hour=h1, minute=m1, second=0, microsecond=0), loc.replace(hour=h2, minute=m2, second=0, microsecond=0)
    if loc < start or loc >= end:
        return 1.0
    return float(np.clip((end - loc) / (end - start), MIN_SESSION_FRACTION, 1.0))


def _us_cash_open(now: pd.Timestamp) -> bool:
    loc = _local(now, "America/New_York")
    return loc.weekday() < 5 and (9, 30) <= (loc.hour, loc.minute) < (16, 0)


def _reference_price(candles: pd.DataFrame, price: float) -> tuple:
    """Якір для денного діапазону: закриття попередньої сесії (інакше — початок доступного вікна)."""
    if candles is None or candles.empty:
        return price, "поточна ціна"
    key = _session_key(candles)
    prior = candles[key != key.iloc[-1]]
    if not prior.empty:
        return float(prior["Close"].iloc[-1]), "закриття попередньої сесії"
    return float(candles["Open"].iloc[0]), "початок доступних даних"


def _realized_sigma_day(candles, tf_minutes, session_minutes):
    """σ сесії з внутрішньоденних прибутковостей (нічні гепи виключені)."""
    if candles is None or len(candles) < 30 or not tf_minutes or not session_minutes:
        return None
    close = candles["Close"].astype(float).to_numpy()
    key = _session_key(candles).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.diff(np.log(close))
    r = r[(key[1:] == key[:-1]) & np.isfinite(r)]
    if len(r) < 25:
        return None
    return float(r.std(ddof=1) * np.sqrt(session_minutes / tf_minutes))


def _expected_move(price, candles, vol, cfg, tf_minutes):
    """Очікуваний рух сесії = суміш імпліцитної (VIX-подібний індекс) та реалізованої σ."""
    implied = float(vol["value"]) / 100.0 / np.sqrt(252) if vol.get("ok") and vol.get("value") else None
    realized = _realized_sigma_day(candles, tf_minutes, _session_minutes(cfg))
    proxy = bool(cfg.get("vol_is_proxy"))
    if implied is not None and realized is not None:
        w = VOL_W_IMPLIED_PROXY if proxy else VOL_W_IMPLIED
        sigma, src = w * implied + (1 - w) * realized, f"{cfg.get('vol_name', 'індекс волатильності')} + реалізована"
    elif implied is not None:
        sigma, src = implied, cfg.get("vol_name", "індекс волатильності")
    elif realized is not None:
        sigma, src = realized, "реалізована волатильність"
    else:
        return None
    ref, ref_label = _reference_price(candles, price)
    return {"pct": sigma * 100, "points": ref * sigma, "low": ref * (1 - sigma), "high": ref * (1 + sigma),
            "sigma": sigma, "ref": ref, "ref_label": ref_label, "source": src, "proxy": proxy,
            "implied_pct": None if implied is None else implied * 100,
            "realized_pct": None if realized is None else realized * 100}


def _momentum(candles: pd.DataFrame, n: int = MOMENTUM_BARS) -> float:
    if candles is None or len(candles) < n + 1:
        return 0.0
    c = candles["Close"].astype(float).to_numpy()
    return float(c[-1] / c[-n - 1] - 1.0)


def _touch_prob(dist: float, sigma_pts):
    """Ймовірність, що ціна хоч раз торкнеться рівня за залишок сесії (випадкове блукання без дрейфу)."""
    if not sigma_pts or sigma_pts <= 0:
        return None
    return float(min(1.0, 2.0 * (1.0 - norm.cdf(abs(dist) / sigma_pts))))


# ───────────────────── Прозора оцінка контексту ─────────────────────

def _bias(price, prof, opt, cot, mom_pct, sigma) -> dict:
    comps = []

    def add(name, score, detail):
        comps.append({"name": name, "score": int(score), "detail": detail})

    def vs(name, ref, label):
        if ref:
            d = (price - ref) / ref
            if abs(d) < 0.0003:
                add(name, 0, f"ціна на рівні {label} ({ref:,.1f})")
            else:
                add(name, 1 if d > 0 else -1, f"ціна {'вище' if d > 0 else 'нижче'} {label} ({ref:,.1f}) на {abs(d) * 100:.2f}%")

    vs("Ціна vs VWAP", prof["vwap"], "VWAP")
    vs("Ціна vs POC", prof["poc"], "POC")
    vs("Ціна vs Gamma Flip", opt["gamma_flip"], "Gamma Flip")

    vah, val = prof["vah"], prof["val"]
    if vah is not None and val is not None:
        if price > vah:
            add("Зона цінності (VA)", 1, f"ціна вище VAH ({vah:,.1f}) — прийняття вищих цін")
        elif price < val:
            add("Зона цінності (VA)", -1, f"ціна нижче VAL ({val:,.1f}) — прийняття нижчих цін")
        else:
            add("Зона цінності (VA)", 0, f"ціна всередині зони цінності ({val:,.1f} — {vah:,.1f})")

    thr = 0.1 * sigma if sigma else 0.0005
    if abs(mom_pct) > thr:
        add("Імпульс", 1 if mom_pct > 0 else -1, f"{mom_pct * 100:+.2f}% за {MOMENTUM_BARS} свічок")
    else:
        add("Імпульс", 0, f"{mom_pct * 100:+.2f}% за {MOMENTUM_BARS} свічок — імпульсу немає")

    if opt["has_options"]:
        cw, pw = opt["call_wall"], opt["put_wall"]
        if cw and 0 <= (cw - price) / price <= 0.003:
            add("Опціонні стіни", -1, f"ціна біля Call Wall {cw:,.1f} (спротив)")
        elif pw and 0 <= (price - pw) / price <= 0.003:
            add("Опціонні стіни", 1, f"ціна біля Put Wall {pw:,.1f} (підтримка)")
        else:
            add("Опціонні стіни", 0, "ціна далеко від стін")

    if cot and cot.get("ok"):
        wow = f", за тиждень {cot['delta']:+,d}" if cot.get("delta") is not None else ""
        add("Позиції фондів (COT)", 1 if cot["net_inst"] > 0 else -1, f"net {cot['net_inst']:+,d}{wow}")

    score, mx = sum(c["score"] for c in comps), len(comps)
    ratio = score / mx if mx else 0
    label = "Бичачий ухил" if ratio >= 0.5 else "Ведмежий ухил" if ratio <= -0.5 else "Нейтральний / змішаний"
    return {"label": label, "score": score, "max": mx, "components": comps}


# ───────────────────── Сценарій дня ─────────────────────

def _forecast(price, prof, opt, expected, bias, mom_pct, cfg, now) -> dict:
    """Напрямок + ціль + ймовірність дотику + рівень скасування. Ціль обмежена реалістичним рухом (σ)."""
    frac = _session_fraction(cfg, now)
    sigma = expected["sigma"] if expected else None
    sig_day = sigma * price if sigma else None
    sig_rem = sig_day * np.sqrt(frac) if sig_day else None

    vwap, poc, vah, val = prof["vwap"], prof["poc"], prof["vah"], prof["val"]
    cw, pw, mp = opt["call_wall"], opt["put_wall"], opt["max_pain"]
    proxy = bool(cfg.get("opt_proxy"))
    notes, scenarios = [], []
    direction, target = "range", None

    def clamp_rem(x):
        return float(np.clip(x, price - sig_rem, price + sig_rem)) if sig_rem else x

    def side_votes():
        votes, ref = [], vwap if vwap is not None else poc
        if ref is not None and abs(price - ref) / price > 0.0003:
            votes.append(1 if price > ref else -1)
        if abs(mom_pct) > (0.1 * sigma if sigma else 0.0005):
            votes.append(1 if mom_pct > 0 else -1)
        return votes

    if not opt["has_options"]:
        regime = "Опціонні дані недоступні"
        if poc is not None:
            target = clamp_rem(poc)
            scenarios.append({"name": "Базовий", "level": target, "text": "повернення до об'ємного магніту (POC)"})
    elif opt["net_gex_m"] >= 0:
        regime = "Позитивна гамма (Флет / Повернення до середніх)"
        anchors = [x for x in (mp, poc, vwap) if x is not None and (sig_day is None or abs(x - price) <= 2 * sig_day)]
        target = float(np.mean(anchors)) if anchors else (poc if poc is not None else price)
        if cw is not None and target > cw:
            target = cw
        elif pw is not None and target < pw:
            target = pw
        target = clamp_rem(target)
        scenarios.append({"name": "Базовий", "level": target, "text": "повернення до магніту (середнє Max Pain / POC / VWAP)"})
        if pw and cw:
            scenarios.append({"name": "Діапазон", "level": None, "text": f"відбої між Put Wall {pw:,.1f} і Call Wall {cw:,.1f}"})
    else:
        regime = "Негативна гамма (Висока волатильність / Імпульсні пробої)"
        votes = side_votes()
        if len(votes) >= 2 and len(set(votes)) == 1:       # напрямок задають VWAP-сторона і імпульс одночасно
            up = votes[0] > 0
            wall = cw if (up and cw and cw > price) else pw if (not up and pw and pw < price) else None
            far = price + sig_day if up else price - sig_day
            target = wall if wall is not None else (price + (sig_rem or 0) * (1 if up else -1))
            if sig_day:                                    # стіна далі за 1σ дня — урізаємо до 1σ
                target = min(target, far) if up else max(target, far)
            scenarios.append({"name": "Базовий", "level": target,
                              "text": f"імпульс {'вгору' if up else 'вниз'} до {'Call' if up else 'Put'} Wall" if wall is not None else f"імпульс {'вгору' if up else 'вниз'} на ~1σ"})
            opp = pw if up else cw
            if opp is not None and ((up and opp < price) or (not up and opp > price)):
                scenarios.append({"name": "Альтернативний", "level": opp, "text": "зрив імпульсу й розворот до протилежної стіни"})
        else:
            notes.append("Негативна гамма, але напрям не визначено: VWAP і імпульс не збігаються.")
            ref = vwap if vwap is not None else poc
            target = ref if ref is not None else price
            if cw is not None and cw > price:
                scenarios.append({"name": "Пробій вгору", "level": cw, "text": "імпульс до Call Wall після закріплення вище"})
            if pw is not None and pw < price:
                scenarios.append({"name": "Пробій вниз", "level": pw, "text": "імпульс до Put Wall після закріплення нижче"})

    target = float(target) if target is not None else float(price)
    dead = 0.15 * sig_rem if sig_rem else price * 0.0004
    if regime.startswith("Негативна") and not any(s["name"] == "Базовий" for s in scenarios):
        direction = "range"
    else:
        direction = "range" if abs(target - price) <= dead else ("up" if target > price else "down")

    p_touch = _touch_prob(target - price, sig_rem) if direction != "range" else None

    inv = None
    if direction == "up":
        below = [x for x in (vwap, val, pw) if x is not None and x < price]
        inv = max(below) if below else (price - 0.5 * sig_rem if sig_rem else None)
    elif direction == "down":
        above = [x for x in (vwap, vah, cw) if x is not None and x > price]
        inv = min(above) if above else (price + 0.5 * sig_rem if sig_rem else None)

    pts = 0
    if opt["has_options"] and not proxy:
        pts += 1
    if direction == "range":
        pts += 1 if (opt["has_options"] and opt["net_gex_m"] >= 0) else 0
        pts += 1 if (val is not None and vah is not None and val <= price <= vah) else 0
    else:
        pts += 1 if ((direction == "up" and "Бичачий" in bias["label"]) or (direction == "down" and "Ведмежий" in bias["label"])) else 0
        pts += 1 if (p_touch is not None and p_touch >= 0.5) else 0
    conf = "низька" if pts <= 1 else "помірна" if pts == 2 else "підвищена"
    if proxy:
        conf = "низька" if conf == "низька" else "помірна"
        notes.append("Опціони беруться з ETF EWG, а не з Eurex: стіни/GEX для DE40 — лише груба оцінка.")

    dir_txt = {"up": "вгору", "down": "вниз", "range": "у діапазоні навколо"}[direction]
    parts = [f"{regime}."]
    if opt["has_options"] is False:
        parts.append(f"Орієнтир — об'ємний магніт (POC) {target:,.1f}.")
    else:
        parts.append(f"Сценарій: {dir_txt} {target:,.1f}.")
    if p_touch is not None:
        parts.append(f"Ймовірність дотику цілі за залишок сесії ≈ {p_touch * 100:.0f}% (за поточною волатильністю).")
    if inv is not None:
        parts.append(f"Сценарій скасовується {'нижче' if direction == 'up' else 'вище'} {inv:,.1f}.")
    if opt["gamma_flip"]:
        parts.append(f"Ціна {'вище' if price > opt['gamma_flip'] else 'нижче'} Gamma Flip ({opt['gamma_flip']:,.1f}).")

    for sc in scenarios:
        sc["level"] = None if sc["level"] is None else float(sc["level"])
    return {"regime": regime, "direction": direction, "target": float(target), "touch_prob": p_touch,
            "invalidation": None if inv is None else float(inv),
            "confidence": conf, "scenarios": scenarios, "notes": notes, "summary": " ".join(parts),
            "session_fraction": float(frac), "sigma_rem_points": None if sig_rem is None else float(sig_rem)}


# ───────────────────── Головна функція ─────────────────────

def analyze_market_data(bundle: dict, now: pd.Timestamp = None) -> dict:
    now = now if now is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    candles = bundle["candles"]
    opt_df = bundle["options_df"]
    current_price = float(bundle["current_price"])
    etf_spot = float(bundle["etf_spot"])
    vol = bundle.get("volatility") or {}
    cfg = bundle.get("config") or {}
    tf_minutes = TIMEFRAMES.get(bundle.get("interval"), {}).get("minutes")

    if current_price <= 0 and etf_spot > 0:
        current_price = etf_spot

    prof = _session_profile(candles)

    if etf_spot <= 0 and opt_df is not None and not opt_df.empty:
        etf_spot = float(opt_df["strike"].median())
    ratio = (current_price / etf_spot) if (current_price > 0 and etf_spot > 0) else 1.0

    # IV для рядків без власної IV (Nasdaq API її не дає): беремо індекс волатильності, а не константу
    iv_proxy = float(vol["value"]) / 100.0 if vol.get("ok") and vol.get("value") else DEFAULT_IV
    opt = _options_block(opt_df, etf_spot, ratio, iv_proxy, now)

    expected = _expected_move(current_price, candles, vol, cfg, tf_minutes) if current_price > 0 else None
    mom = _momentum(candles)
    bias = _bias(current_price, prof, opt, bundle.get("cot"), mom, expected["sigma"] if expected else None)
    fc = _forecast(current_price, prof, opt, expected, bias, mom, cfg, now)

    return {
        "current_price": _r(current_price),
        "has_options": opt["has_options"],
        "call_wall": _r(opt["call_wall"]),
        "put_wall": _r(opt["put_wall"]),
        "max_pain": _r(opt["max_pain"]),
        "gamma_flip": _r(opt["gamma_flip"]),
        "pcr": _r(opt["pcr"], 2),
        "poc_price": _r(prof["poc"]),
        "vah": _r(prof["vah"]),
        "val": _r(prof["val"]),
        "vwap": _r(prof["vwap"]),
        "vwap_series": prof["vwap_series"],
        "profile_volume_based": prof["volume_based"],
        "net_gex_m": round(opt["net_gex_m"], 1),
        "expected_move": expected,
        "target_price": _r(fc["target"]),
        "regime": fc["regime"],
        "summary": fc["summary"],
        "forecast": fc,
        "opt_proxy": bool(cfg.get("opt_proxy")),
        "etf_stale": not _us_cash_open(now),     # ціна ETF — із закриття США, рівні приблизні
        "bias": bias,
        "strikes_chart": opt["strikes_chart"],
        "gex_chart": opt["gex_chart"],
    }
