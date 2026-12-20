from __future__ import annotations

import math
import os
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(page_title="HPLC Kolon Ömür Tahmini", layout="wide")


# --------------------------------------------------------------------------
# 1. Veri Modelleri, Viskozite ve Hesaplama Motoru
# --------------------------------------------------------------------------
@dataclass
class ColumnProfile:
    name: str
    length_mm: float = 150.0
    id_mm: float = 4.6
    particle_um: float = 5.0
    phase: str = "C18"
    ph_min: float = 2.0
    ph_max: float = 8.0
    p_max_bar: float = 400.0
    t_max_c: float = 60.0
    porosity: float = 0.68

    @property
    def v0_ml(self) -> float:
        return math.pi * (self.id_mm / 2) ** 2 * self.length_mm * self.porosity / 1000


@dataclass
class HealthConfig:
    n_floor: float = 0.65
    tf_limit: float = 2.0
    dp_limit: float = 0.50
    weights: tuple[float, float, float] = (0.45, 0.30, 0.25)
    critical_ch: float = 30.0
    baseline_runs: int = 5


def estimate_viscosity_cp(organic_pct: float, temp_c: float, solvent: str = "ACN") -> float:
    """
    Su-ACN veya Su-MeOH karışımları için yaklaşık dinamik viskozite (cP) tahmini.
    Sıcaklık düzeltmesi Arrhenius benzeri yaklaşık üstel faktörle yapılır.
    """
    x = np.clip(organic_pct / 100.0, 0.0, 1.0)
    if solvent == "MeOH":
        eta_25 = 0.89 + 2.85 * x - 3.20 * (x ** 2)
        eta_25 = max(0.54, eta_25)
    else:
        eta_25 = 0.89 + 0.65 * x - 1.20 * (x ** 2)
        eta_25 = max(0.34, eta_25)

    temp_factor = math.exp(-0.018 * (temp_c - 25.0))
    return float(eta_25 * temp_factor)


def k_ph(ph: float, col: ColumnProfile, margin: float = 0.5) -> float:
    lo, hi = col.ph_min + margin, col.ph_max - margin
    if lo <= ph <= hi:
        return 1.0
    d = (lo - ph) if ph < lo else (ph - hi)
    return 1.0 + (math.exp(1.5 * d) - 1.0)


def k_temp(t: float, col: ColumnProfile) -> float:
    t_ref = 0.7 * col.t_max_c
    return 1.0 if t <= t_ref else math.exp((t - t_ref) / 10.0)


def k_pressure(p: float, col: ColumnProfile) -> float:
    r = p / col.p_max_bar
    return 1.0 if r <= 0.8 else 1.0 + 100.0 * (r - 0.8) ** 2


def k_stress(row: pd.Series, col: ColumnProfile) -> tuple[float, float, float, float, float]:
    mf = row.get("matrix_factor", 1.0)
    if pd.isna(mf):
        mf = 1.0
    kp = k_ph(row["ph"], col)
    kt = k_temp(row["temp_c"], col)
    kpr = k_pressure(row["pressure_bar"], col)
    total = kp * kt * kpr * float(mf)
    return kp, kt, kpr, float(mf), total


def _clip01(x):
    return np.clip(x, 0.0, 1.0)


def compute_health(
    df: pd.DataFrame,
    col: ColumnProfile,
    cfg: HealthConfig,
    use_viscosity: bool = True,
    default_solvent: str = "ACN",
    default_org_pct: float = 50.0,
) -> pd.DataFrame:
    df = df.copy().reset_index(drop=True)
    if "matrix_factor" in df.columns:
        df["matrix_factor"] = pd.to_numeric(df["matrix_factor"], errors="coerce").fillna(1.0)
    else:
        df["matrix_factor"] = 1.0

    if "organic_pct" in df.columns:
        df["organic_pct"] = pd.to_numeric(df["organic_pct"], errors="coerce").fillna(default_org_pct)
    else:
        df["organic_pct"] = default_org_pct

    df["viscosity_cp"] = df.apply(
        lambda r: estimate_viscosity_cp(r["organic_pct"], r["temp_c"], default_solvent), axis=1
    )

    base = df.iloc[: cfg.baseline_runs]
    n0, tf0 = base["plate_count"].mean(), base["tailing"].mean()
    p0, f0, eta0 = base["pressure_bar"].mean(), base["flow_ml_min"].mean(), base["viscosity_cp"].mean()

    df["vol_ml"] = df["flow_ml_min"] * df["run_time_min"]
    df["col_volumes"] = df["vol_ml"] / col.v0_ml
    df["cum_col_volumes"] = df["col_volumes"].cumsum()

    stress_cols = df.apply(lambda r: k_stress(r, col), axis=1, result_type="expand")
    df[["k_ph", "k_temp", "k_press", "k_mat", "k_stress"]] = stress_cols
    df["eff_col_volumes"] = (df["col_volumes"] * df["k_stress"]).cumsum()

    df["S_N"] = _clip01((df["plate_count"] / n0 - cfg.n_floor) / (1 - cfg.n_floor))
    df["S_T"] = _clip01((cfg.tf_limit - df["tailing"]) / max(cfg.tf_limit - tf0, 1e-6))

    p_norm = df["pressure_bar"] * (f0 / df["flow_ml_min"])
    if use_viscosity:
        p_norm = p_norm * (eta0 / df["viscosity_cp"])

    df["p_norm_bar"] = p_norm
    df["dP_rel"] = p_norm / p0 - 1.0
    df["S_P"] = _clip01(1.0 - df["dP_rel"] / cfg.dp_limit)

    w_n, w_t, w_p = cfg.weights
    df["CH"] = 100 * (w_n * df["S_N"] + w_t * df["S_T"] + w_p * df["S_P"])
    return df


def predict_rul(df: pd.DataFrame, cfg: HealthConfig, window: int = 30) -> dict:
    d = df.tail(window)
    x, y = d["eff_col_volumes"].to_numpy(), d["CH"].to_numpy()
    now_x = x[-1]
    if len(d) < 8:
        return {"status": "Yetersiz veri (en az 8 enjeksiyon gerekli)", "rul_injections": None}
    if y[-1] <= cfg.critical_ch:
        return {"status": "Eşik aşıldı - kolonu değiştirin", "rul_injections": 0}

    candidates = {}
    a, b = np.polyfit(x, y, 1)
    if a < 0:
        candidates["linear"] = ((cfg.critical_ch - b) / a, np.polyval([a, b], x), (a, b))
    if (y > 0).all():
        k, lnA = np.polyfit(x, np.log(y), 1)
        if k < 0:
            candidates["exponential"] = (
                (math.log(cfg.critical_ch) - lnA) / k,
                np.exp(lnA + k * x),
                (k, lnA),
            )
    if not candidates:
        return {"status": "Belirgin bir düşüş trendi yok", "rul_injections": None}

    def r2(pred):
        ss_res, ss_tot = ((y - pred) ** 2).sum(), ((y - y.mean()) ** 2).sum()
        return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    model = max(candidates, key=lambda m: r2(candidates[m][1]))
    x_crit, _, params = candidates[model]
    rul_eff_cv = max(x_crit - now_x, 0.0)
    avg_eff_per_inj = d["eff_col_volumes"].diff().mean()
    rul_inj = int(rul_eff_cv / avg_eff_per_inj) if avg_eff_per_inj > 0 else None
    return {
        "status": "OK",
        "model": model,
        "r2": round(r2(candidates[model][1]), 3),
        "x_crit": x_crit,
        "params": params,
        "rul_eff_column_volumes": round(rul_eff_cv, 1),
        "rul_injections": rul_inj,
    }


def predict_rul_ml(
    df: pd.DataFrame,
    col: ColumnProfile,
    cfg: HealthConfig,
    model_path: str = "rul_model.joblib",
) -> dict:
    if not os.path.exists(model_path):
        return {"status": "Model dosyası bulunamadı (rul_model.joblib)"}

    bundle = joblib.load(model_path)
    model, features, name = bundle["model"], bundle["features"], bundle["name"]

    # Sağlık indeksi kritik eşiğin altındaysa 0 döndür
    if df.iloc[-1]["CH"] <= cfg.critical_ch:
        return {"status": "OK", "name": name, "rul_injections": 0}

    d = df.copy()
    d["length_mm"] = col.length_mm
    d["id_mm"] = col.id_mm
    d["particle_um"] = col.particle_um
    d["CH_roll_mean_5"] = d["CH"].rolling(5, min_periods=1).mean()
    d["CH_diff_5"] = d["CH"].diff(5).fillna(0)
    d["dP_roll_mean_5"] = d["dP_rel"].rolling(5, min_periods=1).mean()

    x_last = d[features].iloc[[-1]]
    pred = float(model.predict(x_last)[0])
    return {"status": "OK", "name": name, "rul_injections": max(0, int(round(pred)))}


def diagnose(df: pd.DataFrame, col: ColumnProfile, window: int = 10) -> list[str]:
    msgs = []
    if len(df) < 2 * window:
        return msgs
    recent, prev = df.tail(window), df.iloc[-2 * window : -window]
    dn = recent["plate_count"].mean() / prev["plate_count"].mean() - 1
    dtf = recent["tailing"].mean() - prev["tailing"].mean()
    dp = recent["dP_rel"].mean() - prev["dP_rel"].mean()

    if dp > 0.10 and abs(dn) < 0.03:
        msgs.append(
            "**Frit tıkanıklığı şüphesi:** Viskozite düzeltmesi sonrası bile basınç hızla artıyor, N sabit. "
            "Ters yıkama, frit değişimi veya numune filtrasyonunu kontrol edin."
        )
    if dn < -0.05 and dtf > 0.1:
        msgs.append(
            "**Kimyasal bozulma şüphesi:** N düşüyor ve Tf artıyor "
            "(silanol açığa çıkması veya dolgu çökmesi)."
        )
    if dn < -0.08 and dp < -0.05:
        msgs.append("**Kanal/boşluk oluşumu şüphesi:** N düşerken basınç da düşüyor.")
    if df.iloc[-1]["pressure_bar"] / col.p_max_bar > 0.8:
        msgs.append("**Basınç uyarısı:** Güncel basınç, P_max limitinin %80'inin üzerinde.")
    return msgs


REQUIRED_FIELDS = {
    "plate_count": ["plate_count", "n", "theoretical plates", "usp plate count", "plaka"],
    "tailing": ["tailing", "tf", "asymmetry", "usp tailing", "kuyruklanma"],
    "pressure_bar": ["pressure_bar", "pressure", "basinc", "basınç", "p_bar"],
    "flow_ml_min": ["flow_ml_min", "flow", "flow rate", "akis", "akış"],
    "run_time_min": ["run_time_min", "run time", "duration", "sure", "süre"],
    "ph": ["ph", "mobile phase ph"],
    "temp_c": ["temp_c", "temp", "temperature", "sicaklik", "sıcaklık"],
}


def auto_match_column(csv_cols: list[str], aliases: list[str]) -> str | None:
    lower_map = {c.lower().strip(): c for c in csv_cols}
    for alias in aliases:
        if alias in lower_map:
            return lower_map[alias]
    for c in csv_cols:
        cl = c.lower()
        if any(a in cl for a in aliases):
            return c
    return None


def synthetic_runs(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    i = np.arange(n)
    wear = (i / n) ** 1.6
    return pd.DataFrame(
        {
            "plate_count": 12000 * (1 - 0.45 * wear) + rng.normal(0, 150, n),
            "tailing": 1.1 + 0.9 * wear + rng.normal(0, 0.02, n),
            "pressure_bar": 150 * (1 + 0.25 * wear) + rng.normal(0, 1.5, n),
            "flow_ml_min": 1.0,
            "run_time_min": 15.0,
            "ph": rng.choice([3.0, 7.0, 7.8], n, p=[0.6, 0.3, 0.1]),
            "temp_c": rng.choice([30.0, 40.0, 45.0], n, p=[0.3, 0.5, 0.2]),
            "organic_pct": rng.choice([30.0, 50.0, 70.0], n, p=[0.2, 0.6, 0.2]),
            "matrix_factor": rng.choice([1.0, 2.5], n, p=[0.7, 0.3]),
        }
    )


# --------------------------------------------------------------------------
# 2. Arayüz (Sidebar)
# --------------------------------------------------------------------------
st.title("HPLC Kolon Sağlığı ve Ömür (RUL) Takip Paneli")

with st.sidebar:
    st.header("1. Veri Kaynağı")
    uploaded_file = st.file_uploader("Geçmiş enjeksiyon CSV dosyası yükleyin", type=["csv"])

    st.header("2. Kolon Profili")
    col_name = st.text_input("Kolon Adı", "C18-150x4.6-5um")
    phase = st.selectbox("Dolgu Maddesi (Phase)", ["C18", "C8", "Phenyl-Hexyl", "HILIC", "Amino", "CN"])
    length_mm = st.number_input("Uzunluk (mm)", min_value=10.0, value=150.0, step=10.0)
    id_mm = st.number_input("İç Çap (mm)", min_value=0.5, value=4.6, step=0.1)
    particle_um = st.number_input("Partikül Boyutu (µm)", min_value=1.0, value=5.0, step=0.5)
    ph_min, ph_max = st.slider("Güvenli pH Aralığı", 0.0, 14.0, (2.0, 8.0), step=0.5)
    p_max_bar = st.number_input("Maks. Basınç (bar)", min_value=50.0, value=400.0, step=50.0)
    t_max_c = st.number_input("Maks. Sıcaklık (°C)", min_value=20.0, value=60.0, step=5.0)

    st.header("3. Mobil Faz & Viskozite")
    use_viscosity = st.checkbox("Basınç için viskozite düzeltmesi yap", value=True)
    default_solvent = st.selectbox("Organik Çözücü", ["ACN", "MeOH"])
    default_org_pct = st.slider("Varsayılan Organik Oranı (%)", 0.0, 100.0, 50.0, step=5.0)

    st.header("4. Sağlık & RUL Ayarları")
    critical_ch = st.slider("Kritik Değişim Eşiği (CH %)", 10.0, 60.0, 30.0, step=5.0)
    window_size = st.slider("RUL Trend Penceresi (son enjeksiyon)", 10, 100, 30, step=5)

column = ColumnProfile(
    name=col_name,
    length_mm=length_mm,
    id_mm=id_mm,
    particle_um=particle_um,
    phase=phase,
    ph_min=ph_min,
    ph_max=ph_max,
    p_max_bar=p_max_bar,
    t_max_c=t_max_c,
)
cfg = HealthConfig(critical_ch=critical_ch)

# Veri yükleme ve sütun eşleştirme (mapping)
if uploaded_file is not None:
    raw_uploaded = pd.read_csv(uploaded_file)
    csv_cols = list(raw_uploaded.columns)

    with st.expander("Sütun Eşleştirme (CSV başlıklarınız farklıysa buradan seçin)", expanded=False):
        mapping = {}
        cols_ui = st.columns(3)
        for idx, (req_key, aliases) in enumerate(REQUIRED_FIELDS.items()):
            guess = auto_match_column(csv_cols, aliases)
            default_idx = csv_cols.index(guess) if guess in csv_cols else 0
            mapping[req_key] = cols_ui[idx % 3].selectbox(
                f"{req_key}", csv_cols, index=default_idx, key=f"map_{req_key}"
            )
        opt_org = st.selectbox("organic_pct (Opsiyonel)", ["(Varsayılanı kullan)"] + csv_cols)
        opt_mat = st.selectbox("matrix_factor (Opsiyonel)", ["(1.0 kullan)"] + csv_cols)

    raw_df = pd.DataFrame({k: pd.to_numeric(raw_uploaded[v], errors="coerce") for k, v in mapping.items()})
    if opt_org != "(Varsayılanı kullan)":
        raw_df["organic_pct"] = pd.to_numeric(raw_uploaded[opt_org], errors="coerce")
    if opt_mat != "(1.0 kullan)":
        raw_df["matrix_factor"] = pd.to_numeric(raw_uploaded[opt_mat], errors="coerce")
    raw_df = raw_df.dropna(subset=list(REQUIRED_FIELDS.keys())).reset_index(drop=True)
    st.success(f"CSV başarıyla yüklendi ve eşleştirildi: {len(raw_df)} geçerli enjeksiyon.")
else:
    st.info("CSV yüklenmedi; demo amacıyla sentetik 400 enjeksiyonluk veri gösteriliyor.")
    raw_df = synthetic_runs()

# Hesaplama
res = compute_health(
    raw_df,
    column,
    cfg,
    use_viscosity=use_viscosity,
    default_solvent=default_solvent,
    default_org_pct=default_org_pct,
)
rul = predict_rul(res, cfg, window=window_size)
ml_rul = predict_rul_ml(res, column, cfg, model_path=os.path.join(os.path.dirname(__file__), "rul_model.joblib"))
alerts = diagnose(res, column)
last = res.iloc[-1]

# --------------------------------------------------------------------------
# 3. KPI Kartları ve Uyarılar
# --------------------------------------------------------------------------
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Kolon Boşluk Hacmi (V₀)", f"{column.v0_ml:.2f} mL")
m2.metric("Sağlık İndeksi (CH)", f"%{last['CH']:.1f}")
m3.metric("Stres Ağırlıklı Hacim", f"{last['eff_col_volumes']:.0f} CV")
rul_text = f"{rul['rul_injections']} enj." if rul.get("rul_injections") is not None else rul["status"]
m4.metric("Kalan Ömür (Regresyon)", rul_text)
ml_text = f"{ml_rul['rul_injections']} enj." if ml_rul.get("status") == "OK" else "Yok"
m5.metric(f"Kalan Ömür ({ml_rul.get('name', 'ML')})", ml_text)

for msg in alerts:
    st.warning(msg)

# --------------------------------------------------------------------------
# 4. Sekmeli Grafikler
# --------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["Genel Sağlık & RUL", "Kromatografik Metrikler", "Stres & Viskozite Analizi"])

with tab1:
    fig_ch = go.Figure()
    fig_ch.add_trace(
        go.Scatter(
            x=res["eff_col_volumes"],
            y=res["CH"],
            mode="lines",
            name="Sağlık İndeksi (CH %)",
            line=dict(color="#1f77b4", width=2),
        )
    )
    fig_ch.add_hline(
        y=cfg.critical_ch,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Kritik Eşik (%{cfg.critical_ch:.0f})",
    )
    if rul.get("status") == "OK":
        x_proj = np.linspace(res["eff_col_volumes"].iloc[-window_size], rul["x_crit"], 50)
        if rul["model"] == "linear":
            a, b = rul["params"]
            y_proj = a * x_proj + b
        else:
            k, lnA = rul["params"]
            y_proj = np.exp(lnA + k * x_proj)
        fig_ch.add_trace(
            go.Scatter(
                x=x_proj,
                y=y_proj,
                mode="lines",
                name=f"Tahmin ({rul['model']}, R²={rul['r2']})",
                line=dict(color="orange", dash="dot", width=2),
            )
        )

    # XGBoost (ML) tahmin çizgisi ve kritik eşik işaretleyicisi (sadece eşik aşılmadıysa çizilir)
    if ml_rul.get("status") == "OK" and ml_rul["rul_injections"] > 0:
        avg_eff_per_inj = res["eff_col_volumes"].tail(window_size).diff().mean()
        if avg_eff_per_inj and avg_eff_per_inj > 0:
            x_now = res["eff_col_volumes"].iloc[-1]
            y_now = res["CH"].iloc[-1]
            x_ml_crit = x_now + (ml_rul["rul_injections"] * avg_eff_per_inj)

            fig_ch.add_trace(
                go.Scatter(
                    x=[x_now, x_ml_crit],
                    y=[y_now, cfg.critical_ch],
                    mode="lines+markers",
                    name=f"Tahmin ({ml_rul.get('name', 'ML')}: {ml_rul['rul_injections']} enj.)",
                    line=dict(color="#00CC96", dash="dash", width=2),
                    marker=dict(size=[6, 10], symbol=["circle", "diamond"], color="#00CC96"),
                )
            )

    fig_ch.update_layout(
        xaxis_title="Stres Ağırlıklı Etkin Kolon Hacmi (CV)",
        yaxis_title="Sağlık İndeksi (%)",
        height=400,
    )
    st.plotly_chart(fig_ch, use_container_width=True)

with tab2:
    fig_sub = make_subplots(
        rows=1, cols=3, subplot_titles=("Teorik Plaka (N)", "Kuyruklanma (Tf)", "Basınç Değişimi (%)")
    )
    x_idx = res.index + 1
    fig_sub.add_trace(go.Scatter(x=x_idx, y=res["plate_count"], name="N", line=dict(color="#2ca02c")), row=1, col=1)
    fig_sub.add_trace(go.Scatter(x=x_idx, y=res["tailing"], name="Tf", line=dict(color="#d62728")), row=1, col=2)
    fig_sub.add_trace(go.Scatter(x=x_idx, y=res["dP_rel"] * 100, name="ΔP (%)", line=dict(color="#9467bd")), row=1, col=3)
    fig_sub.update_layout(height=360, showlegend=False)
    st.plotly_chart(fig_sub, use_container_width=True)

with tab3:
    x_idx = res.index + 1
    fig_stress = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Stres Katsayıları (K)", "Ham vs Viskozite Düzeltmeli Basınç (bar)"),
    )
    fig_stress.add_trace(go.Scatter(x=x_idx, y=res["k_ph"], name="pH Stresi"), row=1, col=1)
    fig_stress.add_trace(go.Scatter(x=x_idx, y=res["k_temp"], name="Sıcaklık Stresi"), row=1, col=1)
    fig_stress.add_trace(go.Scatter(x=x_idx, y=res["k_press"], name="Basınç Stresi"), row=1, col=1)
    fig_stress.add_trace(go.Scatter(x=x_idx, y=res["k_mat"], name="Matris Stresi"), row=1, col=1)

    fig_stress.add_trace(
        go.Scatter(x=x_idx, y=res["pressure_bar"], name="Ham Basınç", line=dict(color="#7f7f7f")), row=1, col=2
    )
    fig_stress.add_trace(
        go.Scatter(x=x_idx, y=res["p_norm_bar"], name="Düzeltilmiş Basınç", line=dict(color="#17becf")),
        row=1,
        col=2,
    )
    fig_stress.update_layout(height=360)
    st.plotly_chart(fig_stress, use_container_width=True)

# Veri tablosu ve indirme
with st.expander("Detaylı Hesaplama Tablosunu Gör / İndir"):
    st.dataframe(res.tail(50), use_container_width=True)
    csv_out = res.to_csv(index=False).encode("utf-8")
    st.download_button("Sonuçları CSV olarak indir", csv_out, "column_health_output.csv", "text/csv")