import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBRegressor

# --------------------------------------------------------------------------
# 1. Sentetik Çoklu Kolon Veri Seti Oluşturma (30 Bitmiş Kolon)
# --------------------------------------------------------------------------
def generate_multi_column_dataset(n_columns: int = 30, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    all_rows = []

    for col_id in range(1, n_columns + 1):
        length_mm = float(rng.choice([100.0, 150.0, 250.0]))
        id_mm = float(rng.choice([2.1, 4.6]))
        particle_um = float(rng.choice([2.7, 3.5, 5.0]))
        # Kolon boyutuna ve partiküle göre yaklaşık ömür (enjeksiyon)
        base_life = int(
            (length_mm / 150.0) * (id_mm / 4.6) * (particle_um / 3.5) * rng.uniform(220, 420)
        )
        i = np.arange(base_life)
        wear = (i / base_life) ** rng.uniform(1.2, 1.8)

        ph = rng.choice([2.8, 3.0, 7.0, 7.8], base_life, p=[0.1, 0.5, 0.3, 0.1])
        temp_c = rng.choice([30.0, 40.0, 45.0], base_life, p=[0.25, 0.55, 0.2])
        matrix_factor = rng.choice([1.0, 1.5, 2.5], base_life, p=[0.6, 0.25, 0.15])

        plate_count = 12000 * (1 - 0.38 * wear) + rng.normal(0, 150, base_life)
        tailing = 1.08 + 0.82 * wear + rng.normal(0, 0.02, base_life)
        dp_rel = 0.45 * wear + rng.normal(0, 0.015, base_life)

        s_n = np.clip((plate_count / 12000 - 0.65) / 0.35, 0, 1)
        s_t = np.clip((2.0 - tailing) / 0.92, 0, 1)
        s_p = np.clip(1.0 - dp_rel / 0.50, 0, 1)
        ch = 100 * (0.45 * s_n + 0.30 * s_t + 0.25 * s_p)

        df_col = pd.DataFrame({
            "column_id": col_id,
            "inj_no": i + 1,
            "length_mm": length_mm,
            "id_mm": id_mm,
            "particle_um": particle_um,
            "ph": ph,
            "temp_c": temp_c,
            "matrix_factor": matrix_factor,
            "S_N": s_n,
            "S_T": s_t,
            "dP_rel": dp_rel,
            "CH": ch,
            "RUL": (base_life - (i + 1)),
        })

        # Kayan pencere (trend) özellikleri
        df_col["CH_roll_mean_5"] = df_col["CH"].rolling(5, min_periods=1).mean()
        df_col["CH_diff_5"] = df_col["CH"].diff(5).fillna(0)
        df_col["dP_roll_mean_5"] = df_col["dP_rel"].rolling(5, min_periods=1).mean()
        all_rows.append(df_col)

    return pd.concat(all_rows, ignore_index=True)


# --------------------------------------------------------------------------
# 2. Model Eğitimi ve Kolon Bazlı Doğrulama
# --------------------------------------------------------------------------
if __name__ == "__main__":
    data = generate_multi_column_dataset(n_columns=30)

    FEATURES = [
        "length_mm", "id_mm", "particle_um",
        "ph", "temp_c", "matrix_factor",
        "S_N", "S_T", "dP_rel", "CH",
        "CH_roll_mean_5", "CH_diff_5", "dP_roll_mean_5",
    ]
    X = data[FEATURES]
    y = data["RUL"].clip(upper=250)  # Üst sınır (cap) ile daha stabil öğrenme
    groups = data["column_id"]

    # Aynı kolonun verileri hem eğitimde hem testte olmasın (veri sızıntısını önler)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    models = {
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42
        ),
    }

    best_name, best_model, best_r2 = None, None, -np.inf
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        print(f"{name:14s} -> Test R²: {r2:.3f} | MAE: {mae:.1f} enjeksiyon")
        if r2 > best_r2:
            best_name, best_model, best_r2 = name, model, r2

    joblib.dump({"model": best_model, "features": FEATURES, "name": best_name}, "rul_model.joblib")
    print(f"\nEn iyi model ({best_name}) kaydedildi -> rul_model.joblib")