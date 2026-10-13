import subprocess
import sys
from datetime import date
from pathlib import Path

from app.scripts.seed_demo_data import PRODUCTS, generate_sales_rows


def test_demo_data_is_the_same_on_every_run():
    script = (
        "from datetime import date; from app.scripts.seed_demo_data import *; "
        "print([generate_sales_rows(s, date(2026, 1, 1), 60) for s in PRODUCTS] )"
    )
    root = Path(__file__).resolve().parents[2]
    outputs = {
        subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True, cwd=root).stdout
        for _ in range(2)
    }
    assert len(outputs) == 1


def test_products_do_not_share_a_series():
    series = [[r["temperature_celsius"] for r in generate_sales_rows(s, date(2026, 1, 1), 30)] for s in PRODUCTS]
    assert len({tuple(s) for s in series}) == len(PRODUCTS)
