"""Seeds realistic demo data so the app isn't a blank slate on first login.

Creates a handful of products spanning different demand patterns (grocery
with weekly seasonality + promos, electronics with rare big promo spikes,
weather-sensitive beverages, mildly trending stationery) plus several months
of daily sales history for each, with promotions/holidays/price changes/
weather baked in so the feature engineering pipeline (lag/rolling/business
drivers) actually has signal to learn from.

This does NOT create forecasts or recommendations -- those come from
actually running a training job through the real pipeline (POST
/api/v1/training/jobs, or the "Run training job" button in the UI), which is
the point: this script gets you real history to train against, not faked
predictions.

Usage:
    python -m app.scripts.seed_demo_data --email you@example.com
    python -m app.scripts.seed_demo_data --email you@example.com --reset
"""
from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from datetime import date, timedelta

from sqlalchemy import select

from app.db.session import SessionLocal
from app.models.product import Product
from app.models.sales_record import SalesRecord
from app.models.user import User

# fixed calendar holidays that fall inside the seeded window get a demand bump,
# matching the same dates app.features.time_features flags as is_holiday so
# the seeded is_holiday column and the engineered feature agree.
HOLIDAY_MMDD = {"01-01", "07-04", "09-01", "11-11", "12-25"}

WEATHER_CONDITIONS = ["clear", "cloudy", "rain", "snow"]


@dataclass
class ProductSpec:
    sku: str
    name: str
    category: str
    brand: str
    supplier: str
    unit: str
    purchase_price: float
    selling_price: float
    current_stock: int
    min_stock: int
    max_stock: int
    lead_time_days: int
    base_demand: float
    weekend_multiplier: float = 1.0
    trend_per_day: float = 0.0
    promo_probability: float = 0.06
    promo_discount_pct: float = 15.0
    promo_uplift_pct: float = 30.0
    holiday_uplift_pct: float = 20.0
    noise_std: float = 4.0
    weather_sensitive: bool = False
    price_step_every_days: int = 45
    price_step_pct: float = 2.0
    seed_offset: int = 0


PRODUCTS: list[ProductSpec] = [
    ProductSpec(
        sku="SKU-MILK-1L",
        name="Whole Milk 1L",
        category="Dairy",
        brand="Meadow Fresh",
        supplier="Regional Dairy Co-op",
        unit="units",
        purchase_price=1.20,
        selling_price=2.85,
        current_stock=40,  # deliberately low -> should read CRITICAL/WARNING once forecasted
        min_stock=20,
        max_stock=400,
        lead_time_days=5,
        base_demand=45,
        weekend_multiplier=1.25,
        trend_per_day=0.01,
        promo_probability=0.08,
        noise_std=5.0,
        seed_offset=1,
    ),
    ProductSpec(
        sku="SKU-EGGS-12CT",
        name="Organic Eggs (12ct)",
        category="Dairy",
        brand="Sunrise Farms",
        supplier="Regional Dairy Co-op",
        unit="cartons",
        purchase_price=2.10,
        selling_price=4.49,
        current_stock=150,
        min_stock=15,
        max_stock=300,
        lead_time_days=6,
        base_demand=28,
        weekend_multiplier=1.15,
        trend_per_day=0.0,
        promo_probability=0.06,
        noise_std=3.5,
        seed_offset=2,
    ),
    ProductSpec(
        sku="SKU-MOUSE-WL",
        name="Wireless Mouse",
        category="Electronics",
        brand="ClickTech",
        supplier="Pacific Electronics Import",
        unit="units",
        purchase_price=6.50,
        selling_price=15.99,
        current_stock=500,  # deliberately high -> should read OVERSTOCKED
        min_stock=10,
        max_stock=200,
        lead_time_days=14,
        base_demand=8,
        weekend_multiplier=0.9,
        trend_per_day=0.02,
        promo_probability=0.03,
        promo_discount_pct=25.0,
        promo_uplift_pct=90.0,  # electronics promos spike hard (Black-Friday-style)
        noise_std=2.0,
        seed_offset=3,
    ),
    ProductSpec(
        sku="SKU-NB-A5",
        name="Notebook A5",
        category="Stationery",
        brand="PageWorks",
        supplier="Continental Paper Goods",
        unit="units",
        purchase_price=0.80,
        selling_price=2.25,
        current_stock=90,
        min_stock=20,
        max_stock=250,
        lead_time_days=10,
        base_demand=12,
        weekend_multiplier=0.85,
        trend_per_day=0.015,
        promo_probability=0.04,
        noise_std=2.5,
        seed_offset=4,
    ),
    ProductSpec(
        sku="SKU-WATER-500",
        name="Bottled Water 500ml",
        category="Beverages",
        brand="Clearspring",
        supplier="Continental Beverage Distribution",
        unit="units",
        purchase_price=0.25,
        selling_price=0.99,
        current_stock=200,
        min_stock=50,
        max_stock=800,
        lead_time_days=4,
        base_demand=65,
        weekend_multiplier=1.2,
        trend_per_day=0.0,
        promo_probability=0.05,
        noise_std=8.0,
        weather_sensitive=True,
        seed_offset=5,
    ),
]


def _seasonal_temperature(day_index: int, day_of_year: int) -> float:
    # smooth annual cycle (peak ~day 200 / mid-July in the northern hemisphere) + daily noise
    seasonal = 18 + 12 * math.sin((day_of_year - 100) / 365 * 2 * math.pi)
    return round(seasonal + random.gauss(0, 3), 1)


def _weather_for_temp(temp_c: float) -> str:
    if temp_c > 25:
        return random.choices(["clear", "cloudy"], weights=[0.75, 0.25])[0]
    if temp_c < 5:
        return random.choices(["snow", "cloudy", "clear"], weights=[0.4, 0.4, 0.2])[0]
    return random.choices(WEATHER_CONDITIONS, weights=[0.4, 0.3, 0.25, 0.05])[0]


def generate_sales_rows(spec: ProductSpec, start_date: date, days: int) -> list[dict]:
    rng = random.Random(hash(spec.sku) ^ spec.seed_offset)
    price = spec.selling_price
    rows = []

    for i in range(days):
        day = start_date + timedelta(days=i)
        is_weekend = day.weekday() >= 5
        is_holiday = day.strftime("%m-%d") in HOLIDAY_MMDD

        # occasional price step (both directions) so price_delta has real signal
        if i > 0 and i % spec.price_step_every_days == 0:
            direction = rng.choice([1, -1])
            price = round(price * (1 + direction * spec.price_step_pct / 100), 2)

        is_promo = rng.random() < spec.promo_probability
        discount = spec.promo_discount_pct if is_promo else 0.0

        demand = spec.base_demand + spec.trend_per_day * i
        if is_weekend:
            demand *= spec.weekend_multiplier
        if is_promo:
            demand *= 1 + spec.promo_uplift_pct / 100
        if is_holiday:
            demand *= 1 + spec.holiday_uplift_pct / 100

        temp_c = _seasonal_temperature(i, day.timetuple().tm_yday)
        weather = _weather_for_temp(temp_c)
        if spec.weather_sensitive and temp_c > 24:
            demand *= 1 + min((temp_c - 24) * 0.04, 0.6)

        demand += rng.gauss(0, spec.noise_std)
        quantity = max(0, round(demand))

        rows.append(
            {
                "record_date": day,
                "quantity_sold": quantity,
                "unit_price": price,
                "is_promotion": is_promo,
                "discount_percentage": discount,
                "is_holiday": is_holiday,
                "weather_condition": weather,
                "temperature_celsius": temp_c,
            }
        )

    return rows


def seed(email: str, days: int, reset: bool) -> None:
    db = SessionLocal()
    try:
        user = db.scalar(select(User).where(User.email == email))
        if user is None:
            raise SystemExit(
                f"No user found for '{email}'. Register that account through the app first, "
                "then re-run this script."
            )

        end_date = date.today()
        start_date = end_date - timedelta(days=days)

        for spec in PRODUCTS:
            product = db.scalar(select(Product).where(Product.sku == spec.sku))

            if product is not None and product.user_id != user.id:
                print(f"skip {spec.sku}: already exists under a different user")
                continue

            if product is not None and reset:
                db.query(SalesRecord).filter(SalesRecord.product_id == product.id).delete()
                db.delete(product)
                db.flush()
                product = None

            if product is None:
                product = Product(
                    user_id=user.id,
                    sku=spec.sku,
                    name=spec.name,
                    category=spec.category,
                    brand=spec.brand,
                    supplier=spec.supplier,
                    purchase_price=spec.purchase_price,
                    selling_price=spec.selling_price,
                    current_stock=spec.current_stock,
                    min_stock=spec.min_stock,
                    max_stock=spec.max_stock,
                    lead_time_days=spec.lead_time_days,
                    unit=spec.unit,
                )
                db.add(product)
                db.flush()
                print(f"created product {spec.sku} ({product.id})")
            else:
                existing_dates = set(
                    db.scalars(
                        select(SalesRecord.record_date).where(SalesRecord.product_id == product.id)
                    ).all()
                )
                print(f"product {spec.sku} already exists with {len(existing_dates)} sales rows -- use --reset to regenerate")
                continue

            rows = generate_sales_rows(spec, start_date, days)
            for row in rows:
                db.add(SalesRecord(product_id=product.id, **row))
            db.commit()
            print(f"  seeded {len(rows)} days of sales history for {spec.sku}")

        print("\nDone. Next steps in the app:")
        print("  1. Log in and open a product page")
        print("  2. Click 'Run training job' to benchmark models against this history")
        print("  3. Once it completes, click 'Generate recommendation' to get safety stock / ROP / ROQ")
        print("  4. Check /forecasts for the SHAP breakdown, /simulation for what-if scenarios")

    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--email", required=True, help="Existing account email to seed products under")
    parser.add_argument("--days", type=int, default=150, help="Days of sales history per product (default 150)")
    parser.add_argument("--reset", action="store_true", help="Delete and regenerate any already-seeded products")
    args = parser.parse_args()

    seed(email=args.email, days=args.days, reset=args.reset)
