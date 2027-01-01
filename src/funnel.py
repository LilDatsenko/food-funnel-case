"""Расчёты для кейса о приложении с едой: воронка продаж и A/A/B-тест."""
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.stats import chisquare, norm

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
URL = "https://code.s3.yandex.net/datasets/logs_exp.csv"
START, END = pd.Timestamp("2019-08-01"), pd.Timestamp("2019-08-08")  # семь полных суток по Москве
STEPS = {"MainScreenAppear": "главный экран", "OffersScreenAppear": "предложения",
         "CartScreenAppear": "корзина", "PaymentScreenSuccessful": "оплата"}
MAIN, OFFERS, CART, PAYMENT = STEPS
CONTROLS, TEST = (246, 247), 248


def download(data_dir=DATA_DIR):
    """Скачивает учебный датасет Яндекс Практикума, если его ещё нет."""
    data_dir.mkdir(exist_ok=True)
    path = data_dir / "logs_exp.csv"
    if not path.exists():
        with urlopen(URL, timeout=120) as response:
            path.write_bytes(response.read())


def load(data_dir=DATA_DIR):
    raw = pd.read_csv(data_dir / "logs_exp.csv", sep="\t")
    raw.columns = ["event", "user_id", "timestamp", "group"]
    return raw


def prepare(raw):
    """Убирает полные дубли и переводит время из UTC в московское (+3 часа)."""
    e = raw.drop_duplicates().reset_index(drop=True)
    e["time"] = pd.to_datetime(e["timestamp"], unit="s") + pd.Timedelta(hours=3)
    return e


def full_days(events, start=START, end=END):
    """Оставляет только сутки, за которые данные полные. Конец не включается."""
    return events[(events["time"] >= start) & (events["time"] < end)]


def user_table(events):
    """Одна строка — один пользователь: группа, дни в приложении, сколько раз видел каждый экран."""
    counts = events.pivot_table(index="user_id", columns="event", values="time", aggfunc="size", fill_value=0)
    u = counts.reindex(columns=list(STEPS), fill_value=0)
    by_user = events.groupby("user_id")
    u.insert(0, "group", by_user["group"].first())
    u["days"] = events["time"].dt.normalize().groupby(events["user_id"]).nunique()
    return u


def funnel(users):
    """Сколько пользователей видели каждый экран, доля от всех и от предыдущего шага."""
    n = pd.Series({name: int((users[step] > 0).sum()) for step, name in STEPS.items()})
    return pd.DataFrame({"пользователей": n, "от всех": n / len(users), "от предыдущего шага": n / n.shift(),
                         "потеряно": (n.shift() - n)})


def srm(users):
    """Проверка размеров групп: p-value хи-квадрат при ожидаемом делении поровну."""
    return chisquare(users["group"].value_counts()).pvalue


def metrics(users, cap=0.99):
    """Метрики теста на пользователя. Число оплат ограничено сверху квантилем cap."""
    m = pd.DataFrame({f"дошли: {name}": (users[step] > 0).astype(float) for step, name in STEPS.items()})
    m["оплат на пользователя"] = users[PAYMENT].clip(upper=users[PAYMENT].quantile(cap)).astype(float)
    return m


def compare(a, b, level=0.95):
    """Разница средних a − b с доверительным интервалом и p-value (нормальное приближение)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    half = norm.ppf((1 + level) / 2) * se
    return {"a": a.mean(), "b": b.mean(), "diff": diff, "low": diff - half, "high": diff + half,
            "p": 2 * norm.sf(abs(diff) / se)}


def holm(p_values):
    """Поправка Холма на число проверок."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1)
    return out


def _z(alpha, power):
    return norm.ppf(1 - alpha / 2) + norm.ppf(power)


def min_effect(p, n_test, n_control, alpha=0.05, power=0.8):
    """Наименьшая разница долей, которую тест заметит с вероятностью power."""
    return _z(alpha, power) * np.sqrt(p * (1 - p) * (1 / n_test + 1 / n_control))


def users_needed(p, effect, ratio=2, alpha=0.05, power=0.8):
    """Сколько людей нужно в тестовой группе, если контроль в ratio раз больше."""
    return int(np.ceil(_z(alpha, power) ** 2 * p * (1 - p) * (1 + 1 / ratio) / effect**2))
