import os
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Permintaan Menu", page_icon="🍱", layout="wide")
BASE = os.path.dirname(os.path.abspath(__file__))


def cari(nama):
    """Cari file di folder app.py, atau subfolder data/ dan model/."""
    for folder in (BASE, os.path.join(BASE, "data"), os.path.join(BASE, "model")):
        p = os.path.join(folder, nama)
        if os.path.exists(p):
            return p
    return None


# ============================ MUAT MODEL DAN DATA ============================
@st.cache_resource(show_spinner="Memuat model dan data...")
def muat_semua():
    hilang = [f for f in ("train.csv", "meal_info.csv", "fulfilment_center_info.csv") if cari(f) is None]
    if hilang:
        return {"error": "File belum ada di folder app.py: " + ", ".join(hilang)}

    model = None
    p = cari("model_lgbm.txt")                      # model teks LightGBM (paling aman lintas versi)
    if p:
        import lightgbm as lgb
        model = lgb.Booster(model_file=p)
        fitur = model.feature_name()
    elif cari("model_terbaik.joblib"):               # cadangan: model dari joblib
        import joblib
        obj = joblib.load(cari("model_terbaik.joblib"))
        model = obj["model"] if isinstance(obj, dict) else obj
        fitur = list(obj["features"]) if isinstance(obj, dict) else list(model.feature_name_)
    if model is None:
        return {"error": "Model belum ada. Taruh model_lgbm.txt atau model_terbaik.joblib di folder app.py."}

    train = pd.read_csv(cari("train.csv"))
    meal = pd.read_csv(cari("meal_info.csv")).set_index("meal_id")
    center = pd.read_csv(cari("fulfilment_center_info.csv")).set_index("center_id")

    riwayat = {}                                     # riwayat per (center, menu), urut minggu
    for (c, m), g in train.sort_values("week").groupby(["center_id", "meal_id"]):
        riwayat[(int(c), int(m))] = {
            "week": g["week"].to_numpy(), "orders": g["num_orders"].to_numpy(dtype=float),
            "price": g["checkout_price"].to_numpy(), "base": g["base_price"].to_numpy(),
            "email": g["emailer_for_promotion"].to_numpy(), "home": g["homepage_featured"].to_numpy()}
    return {"model": model, "fitur": fitur, "meal": meal, "center": center,
            "riwayat": riwayat, "minggu_akhir": int(train["week"].max())}


# ============================ FITUR DAN PREDIKSI ============================
def idx_minggu(h, minggu):
    """Posisi minggu tertentu di riwayat (None jika tidak ada)."""
    i = np.searchsorted(h["week"], minggu)
    return i if i < len(h["week"]) and h["week"][i] == minggu else None


def buat_fitur(R, center_id, meal_id, minggu, harga, harga_dasar, email, home):
    """Menyusun 43 fitur persis seperti di notebook (lag, rata-rata historis, one-hot, dll)."""
    c, m = R["center"].loc[center_id], R["meal"].loc[meal_id]
    h = R["riwayat"].get((center_id, meal_id))
    catatan, nan = [], np.nan
    n_prev, hist_mean_log, price_vs_hist, price_change = 0, nan, nan, nan
    lag, mentah = [nan] * 4, []
    if h is not None:
        sebelum = h["week"] < minggu
        n_prev = int(sebelum.sum())
        if n_prev > 0:
            hist_mean_log = float(np.log1p(h["orders"][sebelum]).mean())
            price_vs_hist = float(harga / h["price"][sebelum].mean())
        for k in range(1, 5):
            i = idx_minggu(h, minggu - k)
            if i is not None:
                mentah.append(h["orders"][i])
                lag[k - 1] = float(np.log1p(h["orders"][i]))
        i1 = idx_minggu(h, minggu - 1)
        if i1 is not None:
            price_change = float(harga - h["price"][i1])
    if n_prev == 0:
        catatan.append("Kombinasi center dan menu ini belum punya riwayat pesanan, prediksi kurang andal.")
    elif np.isnan(lag[0]):
        catatan.append(f"Tidak ada data pesanan minggu {minggu - 1} untuk kombinasi ini, akurasi bisa menurun.")

    diskon = harga_dasar - harga
    baris = dict.fromkeys(R["fitur"], 0.0)
    baris.update({
        "week": minggu, "checkout_price": harga, "base_price": harga_dasar,
        "emailer_for_promotion": email, "homepage_featured": home,
        "city_code": c["city_code"], "region_code": c["region_code"], "op_area": c["op_area"],
        "discount": diskon, "discount_ratio": diskon / harga_dasar, "price_ratio": harga / harga_dasar,
        "any_promo": int(email + home > 0), "week_of_year": (minggu - 1) % 52 + 1,
        "hist_n_weeks": n_prev, "hist_mean_log": hist_mean_log, "price_vs_hist": price_vs_hist,
        "orders_lag_1": lag[0], "orders_lag_2": lag[1], "orders_lag_3": lag[2], "orders_lag_4": lag[3],
        "price_change": price_change,
        "orders_roll_mean_4": float(np.log1p(np.mean(mentah))) if mentah else nan})
    for nama in (f"category_{m['category']}", f"cuisine_{m['cuisine']}", f"center_type_{c['center_type']}"):
        for kandidat in (nama, nama.replace(" ", "_")):   # LightGBM mengganti spasi jadi "_" pada nama fitur
            if kandidat in baris:                         # kolom one-hot
                baris[kandidat] = 1
    return baris, catatan


def prediksi(R, daftar_baris):
    X = pd.DataFrame(daftar_baris, columns=R["fitur"]).astype(float)
    return np.clip(np.expm1(np.asarray(R["model"].predict(X))), 0, None)   # balikkan log1p


def harga_terakhir(R, center_id, meal_id, minggu):
    """Harga/promo terakhir sebelum 'minggu' (dipakai sebagai nilai awal form)."""
    h = R["riwayat"].get((center_id, meal_id))
    if h is None or not (h["week"] < minggu).any():
        return None
    j = np.where(h["week"] < minggu)[0][-1]
    return {"minggu": int(h["week"][j]), "harga": float(h["price"][j]), "dasar": float(h["base"][j]),
            "email": bool(h["email"][j]), "home": bool(h["home"][j])}


# ================================ TAMPILAN ================================
R = muat_semua()
if "error" in R:
    st.error(R["error"])
    st.stop()

meal, center, minggu_akhir = R["meal"], R["center"], R["minggu_akhir"]
st.title("🍱 Prediksi Permintaan Menu Mingguan")
st.caption("Memperkirakan jumlah pesanan tiap menu untuk minggu depan, supaya pembelian bahan baku lebih akurat.")
st.sidebar.header("Info model")
st.sidebar.write("Model: **LightGBM (tuned)**")
st.sidebar.write("RMSLE Test: 0.475  \nWAPE Test: 26.6%  \nDiagnosis: good fit")
st.sidebar.write(f"Data terakhir: minggu {minggu_akhir}  \nMinggu yang bisa diprediksi: 1 sampai {minggu_akhir + 1}")
st.sidebar.info("Model memprediksi satu minggu ke depan dan memakai riwayat pesanan minggu-minggu sebelumnya. Hasilnya perkiraan, bukan angka pasti.")

fmt_center = lambda i: f"Center {i} - {center.loc[i, 'center_type']} (kota {center.loc[i, 'city_code']})"
fmt_menu = lambda i: f"Menu {i} - {meal.loc[i, 'category']} / {meal.loc[i, 'cuisine']}"
tab1, tab2 = st.tabs(["Prediksi satu menu", "Rencana mingguan per center"])

# ---------------------------- TAB 1: SATU MENU ----------------------------
with tab1:
    kiri, kanan = st.columns([1, 1.5])
    with kiri:
        cid = st.selectbox("Center", sorted(center.index), format_func=fmt_center, key="t1_center")
        mid = st.selectbox("Menu", sorted(meal.index), format_func=fmt_menu, key="t1_menu")
        minggu = st.number_input("Minggu yang diprediksi", 1, minggu_akhir + 1, minggu_akhir + 1, key="t1_minggu")
        d = harga_terakhir(R, cid, mid, minggu)
        if d:
            st.caption(f"Harga dan promo diisi otomatis dari data terakhir (minggu {d['minggu']}). Boleh diubah.")
        else:
            st.warning("Kombinasi ini belum punya riwayat. Isi harga manual (prediksi kurang andal).")
        d = d or {"harga": 100.0, "dasar": 100.0, "email": False, "home": False}
        kunci = f"{cid}_{mid}_{minggu}"                # form ter-reset saat pilihan berubah
        harga = st.number_input("Harga checkout", min_value=0.01, value=d["harga"], step=1.0, key="hrg_" + kunci)
        dasar = st.number_input("Harga dasar", min_value=0.01, value=d["dasar"], step=1.0, key="dsr_" + kunci)
        email = st.checkbox("Promo lewat email", value=d["email"], key="eml_" + kunci)
        home = st.checkbox("Tampil di homepage", value=d["home"], key="hom_" + kunci)
        buffer = st.slider("Cadangan stok (%)", 0, 50, 10, key="t1_buffer")
        klik = st.button("Prediksi", type="primary", key="t1_klik")

    with kanan:
        if klik:
            baris, catatan = buat_fitur(R, cid, mid, int(minggu), harga, dasar, int(email), int(home))
            hasil = float(prediksi(R, [baris])[0])
            stok = int(np.ceil(hasil * (1 + buffer / 100)))
            h = R["riwayat"].get((cid, mid))
            i_aktual = idx_minggu(h, int(minggu)) if h is not None else None
            aktual = int(h["orders"][i_aktual]) if i_aktual is not None else None

            st.subheader(f"Hasil: {fmt_center(cid)} | {fmt_menu(mid)} | minggu {int(minggu)}")
            k1, k2, k3 = st.columns(3)
            k1.metric("Prediksi pesanan", f"{round(hasil):,}".replace(",", "."))
            k2.metric(f"Rekomendasi stok (+{buffer}%)", f"{stok:,}".replace(",", "."))
            if aktual is not None:
                k3.metric("Pesanan aktual", f"{aktual:,}".replace(",", "."), f"prediksi {(hasil - aktual) / aktual * 100:+.1f}% dari aktual", delta_color="off")
            for n in catatan:
                st.warning(n)

            if h is not None and (h["week"] < minggu).any():       # grafik riwayat 12 minggu + prediksi
                s = h["week"] < minggu
                mg, od = h["week"][s][-12:], h["orders"][s][-12:]
                label = [f"Mgg {w}" for w in mg] + [f"Mgg {int(minggu)}"]
                df = pd.DataFrame({"Aktual": list(od) + [aktual if aktual is not None else np.nan],
                                   "Prediksi": [np.nan] * (len(mg) - 1) + [od[-1], hasil]}, index=label)
                st.line_chart(df)
        else:
            st.info("Isi form di kiri lalu klik **Prediksi**.")

# ------------------------ TAB 2: RENCANA PER CENTER ------------------------
with tab2:
    a, b, c3 = st.columns([2, 1, 1])
    cid2 = a.selectbox("Center", sorted(center.index), format_func=fmt_center, key="t2_center")
    minggu2 = b.number_input("Minggu", 1, minggu_akhir + 1, minggu_akhir + 1, key="t2_minggu")
    buffer2 = c3.slider("Cadangan stok (%)", 0, 50, 10, key="t2_buffer")
    if st.button("Buat rencana", type="primary", key="t2_klik"):
        daftar, info = [], []
        for (c, m), h in R["riwayat"].items():
            if c != cid2:
                continue
            sebelum = h["week"] < minggu2
            if not sebelum.any() or h["week"][sebelum][-1] < minggu2 - 8:
                continue                              # menu tidak aktif 8 minggu terakhir
            d = harga_terakhir(R, c, m, minggu2)
            baris, _ = buat_fitur(R, c, m, int(minggu2), d["harga"], d["dasar"], 0, 0)   # tanpa promo
            i1 = idx_minggu(h, int(minggu2) - 1)
            daftar.append(baris)
            info.append((m, int(h["orders"][i1]) if i1 is not None else None))
        if not daftar:
            st.warning("Tidak ada menu aktif untuk center dan minggu ini.")
        else:
            p = prediksi(R, daftar)
            tabel = pd.DataFrame({
                "Menu": [m for m, _ in info],
                "Kategori": [meal.loc[m, "category"] for m, _ in info],
                "Cuisine": [meal.loc[m, "cuisine"] for m, _ in info],
                "Pesanan minggu lalu": [l for _, l in info],
                "Prediksi pesanan": np.round(p).astype(int),
                "Rekomendasi stok": np.ceil(p * (1 + buffer2 / 100)).astype(int)})
            tabel = tabel.sort_values("Prediksi pesanan", ascending=False).reset_index(drop=True)
            tabel.index += 1
            m1, m2, m3 = st.columns(3)
            m1.metric("Total prediksi pesanan", f"{int(tabel['Prediksi pesanan'].sum()):,}".replace(",", "."))
            m2.metric("Total rekomendasi stok", f"{int(tabel['Rekomendasi stok'].sum()):,}".replace(",", "."))
            m3.metric("Jumlah menu aktif", len(tabel))
            st.caption("Harga memakai harga terakhir tiap menu dan diasumsikan tanpa promo.")
            st.dataframe(tabel)
            st.download_button("Unduh CSV", tabel.to_csv(index_label="No").encode("utf-8"),
                               f"rencana_center_{cid2}_minggu_{int(minggu2)}.csv", "text/csv")