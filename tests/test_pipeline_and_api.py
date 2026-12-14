from __future__ import annotations

import unittest
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from src.features import CarFeatureBuilder


class TestFeatureEngineeringAndAPI(unittest.TestCase):
    def test_feature_builder_parses_engine_and_electric_correctly(self) -> None:
        raw = pd.DataFrame(
            [
                {
                    "brand": "Audi",
                    "model": "Q3 45 S line",
                    "model_year": 2021,
                    "milage": "19,500 mi.",
                    "fuel_type": "Gasoline",
                    "engine": "2.0L I4 16V GDI DOHC Turbo",
                    "transmission": "8-Speed Automatic",
                    "accident": "None reported",
                    "clean_title": "Yes",
                    "ext_col": "Glacier White Metallic",
                },
                {
                    "brand": "Tesla",
                    "model": "Model X Long Range",
                    "model_year": 2020,
                    "milage": "34,000 mi.",
                    "fuel_type": None,
                    "engine": "534.0HP Electric Motor Electric Fuel System",
                    "transmission": "A/T",
                    "accident": "None reported",
                    "clean_title": "Yes",
                    "ext_col": "Black",
                },
            ]
        )
        builder = CarFeatureBuilder()
        out = builder.fit_transform(raw)

        # V/I cylinder code regex recovers 4 cylinders from '2.0L I4 16V GDI DOHC Turbo'
        self.assertEqual(out.loc[0, "cylinders"], 4.0)
        self.assertEqual(out.loc[0, "engine_size"], 2.0)
        self.assertEqual(out.loc[0, "is_turbo"], 1.0)
        self.assertEqual(out.loc[0, "gear_count"], 8.0)

        # Electric vehicle gets fuel_type='Electric' and 0 displacement/cylinders
        self.assertEqual(out.loc[1, "fuel_type"], "Electric")
        self.assertEqual(out.loc[1, "is_electric"], 1.0)
        self.assertEqual(out.loc[1, "engine_size"], 0.0)
        self.assertEqual(out.loc[1, "cylinders"], 0.0)

    def test_fastapi_endpoints_and_prediction_sanity(self) -> None:
        with TestClient(app) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertTrue(health.json()["model_loaded"])

            panel = client.get("/")
            self.assertEqual(panel.status_code, 200)
            self.assertIn("CarPrice", panel.text)

            meta = client.get("/api/metadata")
            self.assertEqual(meta.status_code, 200)
            meta_json = meta.json()
            self.assertGreater(len(meta_json["benchmarks"]), 0)
            self.assertGreater(len(meta_json["feature_importances"]), 0)

            newer_car = {
                "brand": "Ford",
                "model": "F-150 XLT",
                "model_year": 2022,
                "milage": 18000,
                "fuel_type": "Gasoline",
                "transmission": "Automatic",
                "horsepower": 325,
                "engine_size": 2.7,
                "cylinders": 6,
                "is_turbo": True,
                "accident": "None",
                "clean_title": "Yes",
                "ext_col": "Silver",
            }
            older_high_mile_car = {
                **newer_car,
                "model_year": 2013,
                "milage": 145000,
                "accident": "Reported",
            }

            res_new = client.post("/api/predict", json=newer_car)
            res_old = client.post("/api/predict", json=older_high_mile_car)
            self.assertEqual(res_new.status_code, 200)
            self.assertEqual(res_old.status_code, 200)

            p_new = res_new.json()
            p_old = res_old.json()
            self.assertLess(p_new["price_low"], p_new["predicted_price"])
            self.assertGreater(p_new["price_high"], p_new["predicted_price"])
            # Economic monotonicity sanity check: newer low-mileage clean car > older high-mileage accident car
            self.assertGreater(p_new["predicted_price"], p_old["predicted_price"])

            # Validation boundary check
            bad_res = client.post("/api/predict", json={**newer_car, "milage": -50})
            self.assertEqual(bad_res.status_code, 422)


if __name__ == "__main__":
    unittest.main()
