"""Загрузка зафиксированной версии данных о доставке."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "food_delivery_orders_dataset.csv"
URL = ("https://raw.githubusercontent.com/tomashovegor/project-practice-case-4/"
       f"9dd13f5fffe7c76851e8d88efd80db4b5b70ff13/{CSV.name}")
DIGEST = "5a4a90925ce3c4fa86ccb49abe864075c0180a07d986437a4ec3968cd4bf1a7b"


def load_orders():
    """Проверяем CSV с учетом преобразования переводов строк Git в Windows."""
    if CSV.exists():
        data = CSV.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
    if sha256(data.replace(b"\r\n", b"\n")).hexdigest() != DIGEST:
        raise ValueError(f"Контрольная сумма не совпадает. Проверьте источник {CSV}")
    if not CSV.exists():
        CSV.write_bytes(data)
    return pd.read_csv(CSV)


if __name__ == "__main__":
    print(load_orders().shape)
