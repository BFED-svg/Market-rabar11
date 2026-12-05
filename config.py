# ───────────── Оновлення та кеш ─────────────
REFRESH_INTERVAL_SECONDS = 300   # ринкові дані: свічки та опціони
MACRO_TTL_SECONDS = 1800         # макро: CNN, FRED, COT, календар, Polymarket (змінюються повільно)

# ───────────── Відображення ─────────────
DISPLAY_TZ = "Europe/Kyiv"       # у цій часовій зоні показуються свічки та календар
DISPLAY_TZ_LABEL = "Київ"
CANDLES_TAIL = 160               # скільки останніх свічок малювати

# Таймфрейми: ключ -> параметри yfinance (interval, period) та тривалість свічки в хвилинах
TIMEFRAMES = {
    "1m":  {"yf": "1m",  "period": "2d",  "minutes": 1},
    "5m":  {"yf": "5m",  "period": "5d",  "minutes": 5},
    "15m": {"yf": "15m", "period": "5d",  "minutes": 15},
    "30m": {"yf": "30m", "period": "1mo", "minutes": 30},
    "1h":  {"yf": "60m", "period": "1mo", "minutes": 60},
}
DEFAULT_TF = "5m"

# ───────────── Прогноз ─────────────
OPTION_EXPIRIES = 3              # скільки найближчих експірацій брати з ланцюжка опціонів
NEAR_EXPIRY_DAYS = 7.5           # для стін/GEX враховуються експірації не далі за стільки днів
VOL_W_IMPLIED = 0.5              # вага імпліцитної σ у суміші з реалізованою (для проксі-індексу волатильності — нижче)
VOL_W_IMPLIED_PROXY = 0.3
MIN_SESSION_FRACTION = 0.15      # нижня межа частки сесії, що залишилась (щоб σ не «схлопувалась» перед закриттям)
MOMENTUM_BARS = 12               # вікно імпульсу (кількість свічок)

# vol_is_proxy=True означає, що індекс волатильності не рідний для активу (наближення)
ASSETS = {
    "US100": {
        "name": "US100 (Nasdaq-100)",
        "short": "US100",
        "flag": "🇺🇸",
        "etf": "QQQ",
        "futures": "NQ=F",
        "cftc_code": "209742",
        "vol_fred": "VXNCLS",
        "vol_name": "VXN (Nasdaq Vol)",
        "vol_is_proxy": False,
        "currency": "USD",
        "tz": "America/New_York", "session": ("09:30", "16:00"),
        "opt_proxy": False,
        "keywords": ["nasdaq", "qqq", "ndx", "tech", "fed", "rate"],
    },
    "US30": {
        "name": "US30 (Dow Jones 30)",
        "short": "US30",
        "flag": "🇺🇸",
        "etf": "DIA",
        "futures": "YM=F",
        "cftc_code": "124603",
        "vol_fred": "VXDCLS",
        "vol_name": "VXD (Dow Vol)",
        "vol_is_proxy": False,
        "currency": "USD",
        "tz": "America/New_York", "session": ("09:30", "16:00"),
        "opt_proxy": False,
        "keywords": ["dow", "djia", "dia", "us30", "fed", "rate"],
    },
    "DE40": {
        "name": "DE40 (DAX 40 Germany)",
        "short": "DE40",
        "flag": "🇩🇪",
        "etf": "EWG",
        "futures": "^GDAXI",
        "cftc_code": None,
        "vol_fred": "VIXCLS",
        "vol_name": "VIX (Global Vol)",
        "vol_is_proxy": True,
        "currency": "EUR",
        "tz": "Europe/Berlin", "session": ("09:00", "17:30"),
        # Опціони беруться з американського ETF EWG, а не з Eurex (ODAX): це слабкий проксі позиціонування DAX
        "opt_proxy": True,
        "keywords": ["dax", "germany", "ecb", "europe", "euro", "de40"],
    },
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
}
