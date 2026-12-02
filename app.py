# Projekt 6 - punkt 20. Aplikacja Streamlit: trzesienia ziemi w Europie i basenie Morza Srodziemnego (2025)
# Uruchomienie:  streamlit run app.py
import json
from pathlib import Path

import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

NAZWA_TRZESIENIA = "trzesienia_2025.geojson"
NAZWA_PANSTWA = "ne_110m_admin_0_countries.zip"

URL_USGS = "https://earthquake.usgs.gov/fdsnws/event/1/query"
PARAMETRY = {
    "format": "geojson",
    "starttime": "2025-01-01",
    "endtime": "2026-01-01",
    "minmagnitude": 3.0,
    "minlatitude": 30.0,
    "maxlatitude": 72.0,
    "minlongitude": -25.0,
    "maxlongitude": 45.0,
}
URL_PANSTWA = "https://naciscdn.org/naturalearth/110m/cultural/ne_110m_admin_0_countries.zip"

PRZEDZIALY = [0, 70, 300, float("inf")]
GRUPY = ["płytkie (0–70 km)", "pośrednie (70–300 km)", "głębokie (>300 km)"]
KOLORY = {"płytkie (0–70 km)": "#fd8d3c", "pośrednie (70–300 km)": "#d7301f", "głębokie (>300 km)": "#54278f"}

st.set_page_config(page_title="Trzęsienia ziemi 2025", page_icon="🌍", layout="wide")


def znajdz_folder_danych():
    # tak samo jak w notatniku: szukamy pliku w folderze aplikacji, w 6/ lub data/, potem w folderach nadrzednych
    start = Path(__file__).resolve().parent
    for katalog in [start, *start.parents, Path.cwd()]:
        for kandydat in [katalog, katalog / "6", katalog / "data"]:
            if (kandydat / NAZWA_TRZESIENIA).exists():
                return kandydat
    folder = start / "6"
    folder.mkdir(exist_ok=True)
    return folder


@st.cache_data(show_spinner="Wczytywanie danych...")
def wczytaj_dane():
    dane = znajdz_folder_danych()
    sciezka_trz = dane / NAZWA_TRZESIENIA
    sciezka_pan = dane / NAZWA_PANSTWA

    if sciezka_trz.exists():
        dane_json = json.loads(sciezka_trz.read_text(encoding="utf-8"))
    else:
        odp = requests.get(URL_USGS, params=PARAMETRY, timeout=60)
        odp.raise_for_status()
        dane_json = odp.json()
        sciezka_trz.write_text(json.dumps(dane_json), encoding="utf-8")

    if not sciezka_pan.exists():
        odp = requests.get(URL_PANSTWA, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
        odp.raise_for_status()
        sciezka_pan.write_bytes(odp.content)

    gdf = gpd.GeoDataFrame.from_features(dane_json["features"], crs="EPSG:4326")
    gdf["depth_km"] = gdf.geometry.z
    gdf["longitude"] = gdf.geometry.x
    gdf["latitude"] = gdf.geometry.y
    gdf["datetime"] = pd.to_datetime(gdf["time"], unit="ms", utc=True)
    gdf = gdf[gdf.geometry.notna() & gdf.geometry.is_valid & ~gdf.geometry.is_empty & gdf["mag"].notna()].copy()

    # przypisanie do panstw (punkt 6), zdarzenia morskie jako "Morze"
    panstwa = gpd.read_file(sciezka_pan).to_crs(gdf.crs)
    gdf = gpd.sjoin(gdf, panstwa[["NAME", "geometry"]], how="left", predicate="within")
    gdf = gdf[~gdf.index.duplicated(keep="first")]
    gdf["panstwo"] = gdf["NAME"].fillna("Morze")

    # grupy glebokosci (punkt 10)
    gdf["grupa_glebokosci"] = pd.cut(gdf["depth_km"], bins=PRZEDZIALY, labels=GRUPY, include_lowest=True).astype(str)

    # do Streamlita wystarczy zwykly DataFrame (bez geometrii) - mniej problemow z cache
    kolumny = ["datetime", "mag", "magType", "depth_km", "grupa_glebokosci", "place", "panstwo",
               "latitude", "longitude", "type", "url"]
    return pd.DataFrame(gdf[kolumny]).reset_index(drop=True)


def promien(m):
    return 2 + (m - 3) ** 2 * 1.6


def mapa_folium(df):
    mapa = folium.Map(location=[42, 20], zoom_start=4, tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="Mapa podkładowa (OpenStreetMap)").add_to(mapa)
    for grupa, kolor in KOLORY.items():
        warstwa = folium.FeatureGroup(name=grupa)
        for w in df[df["grupa_glebokosci"] == grupa].sort_values("mag", ascending=False).itertuples():
            dymek = (
                f"<div style='font-family:Arial;font-size:12px;width:230px'>"
                f"<b style='font-size:14px'>M {w.mag:.1f} ({w.magType})</b><br>"
                f"<b>Miejsce:</b> {w.place}<br><b>Państwo / obszar:</b> {w.panstwo}<br>"
                f"<b>Data (UTC):</b> {w.datetime:%Y-%m-%d %H:%M}<br>"
                f"<b>Głębokość:</b> {w.depth_km:.1f} km<br>"
                f"<a href='{w.url}' target='_blank'>Szczegóły w katalogu USGS</a></div>"
            )
            folium.CircleMarker(
                location=[w.latitude, w.longitude], radius=promien(w.mag),
                color="black", weight=0.5, fill=True, fill_color=kolor, fill_opacity=0.75,
                popup=folium.Popup(dymek, max_width=260), tooltip=f"M {w.mag:.1f} – {w.place}",
            ).add_to(warstwa)
        warstwa.add_to(mapa)
    folium.LayerControl(collapsed=False).add_to(mapa)
    return mapa


# ------------------------------------------------------------------ dane i filtry
df = wczytaj_dane()

st.title("🌍 Trzęsienia ziemi w Europie i basenie Morza Śródziemnego – 2025")
st.caption("Dane: USGS Earthquake Catalog (M ≥ 3,0), granice państw: Natural Earth. Czas w UTC.")

st.sidebar.header("Filtry")

data_min = df["datetime"].min().date()
data_max = df["datetime"].max().date()
zakres_dat = st.sidebar.date_input("Zakres dat", value=(data_min, data_max),
                                   min_value=data_min, max_value=data_max)
# podczas wybierania zakresu date_input zwraca chwilowo tylko jedna date
if isinstance(zakres_dat, (tuple, list)) and len(zakres_dat) == 2:
    od, do = zakres_dat
else:
    od = do = zakres_dat[0] if isinstance(zakres_dat, (tuple, list)) else zakres_dat

mag_min, mag_max = float(df["mag"].min()), float(df["mag"].max())
zakres_mag = st.sidebar.slider("Magnituda [M]", mag_min, mag_max, (mag_min, mag_max), step=0.1)

gleb_max = float(np.ceil(df["depth_km"].max()))
zakres_gleb = st.sidebar.slider("Głębokość [km]", 0.0, gleb_max, (0.0, gleb_max), step=1.0)

grupy = st.sidebar.multiselect("Grupy głębokości", GRUPY, default=GRUPY)

obszary = sorted(df["panstwo"].unique(), key=lambda x: (x != "Morze", x))
wybrane_obszary = st.sidebar.multiselect("Państwo / morze (puste = wszystkie)", obszary)

daty = df["datetime"].dt.date
filtr = (
    (daty >= od) & (daty <= do)
    & df["mag"].between(*zakres_mag)
    & df["depth_km"].between(*zakres_gleb)
    & df["grupa_glebokosci"].isin(grupy)
)
if wybrane_obszary:
    filtr &= df["panstwo"].isin(wybrane_obszary)
wynik = df[filtr]

st.sidebar.markdown(f"**Wybrano {len(wynik)} z {len(df)} zdarzeń**")

if wynik.empty:
    st.warning("Żadne zdarzenie nie spełnia wybranych kryteriów. Zmień filtry.")
    st.stop()

# ------------------------------------------------------------------ wskazniki
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Liczba zdarzeń", len(wynik))
k2.metric("Maks. magnituda", f"{wynik['mag'].max():.1f}")
k3.metric("Średnia magnituda", f"{wynik['mag'].mean():.2f}")
k4.metric("Mediana głębokości", f"{wynik['depth_km'].median():.1f} km")
k5.metric("Zdarzenia M ≥ 5,0", int((wynik["mag"] >= 5).sum()))

zakladka_mapa, zakladka_wykresy, zakladka_tabela = st.tabs(["🗺️ Mapa", "📊 Wykresy", "📋 Tabela"])

# ------------------------------------------------------------------ mapa
with zakladka_mapa:
    st.markdown("Rozmiar symbolu zależy od magnitudy, kolor od grupy głębokości. Kliknij symbol, aby zobaczyć szczegóły.")
    html_mapy = mapa_folium(wynik).get_root().render()
    if hasattr(st, "iframe"):          # nowsze wersje Streamlita
        st.iframe(html_mapy, height=620)
    else:                              # starsze wersje
        components.html(html_mapy, height=620)

# ------------------------------------------------------------------ wykresy
with zakladka_wykresy:
    kol1, kol2 = st.columns(2)

    with kol1:
        st.subheader("Miesięczna liczba zdarzeń")
        miesiac = wynik["datetime"].dt.tz_localize(None).dt.to_period("M")
        wszystkie = pd.period_range(od, do, freq="M")
        miesieczne = miesiac.value_counts().reindex(wszystkie, fill_value=0)
        miesieczne_m5 = miesiac[wynik["mag"] >= 5].value_counts().reindex(wszystkie, fill_value=0)
        fig, ax = plt.subplots(figsize=(7, 4))
        etykiety = [p.strftime("%Y-%m") for p in wszystkie]
        ax.bar(etykiety, miesieczne.values, color="#fdae6b", label="wszystkie")
        ax.bar(etykiety, miesieczne_m5.values, color="#d7301f", label="w tym M ≥ 5,0")
        ax.set_ylabel("Liczba zdarzeń")
        ax.tick_params(axis="x", rotation=45)
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Grupy głębokości")
        liczby = wynik["grupa_glebokosci"].value_counts().reindex(GRUPY, fill_value=0)
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.bar(liczby.index, liczby.values, color=[KOLORY[g] for g in GRUPY])
        for i, v in enumerate(liczby.values):
            ax.text(i, v, str(v), ha="center", va="bottom")
        ax.set_ylabel("Liczba zdarzeń")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with kol2:
        st.subheader("Rozkład magnitud")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(wynik["mag"], bins=np.arange(3.0, wynik["mag"].max() + 0.2, 0.1), color="#fd8d3c", edgecolor="black")
        ax.set_yscale("log")
        ax.set_xlabel("Magnituda [M]")
        ax.set_ylabel("Liczba zdarzeń (log)")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Magnituda a głębokość")
        fig, ax = plt.subplots(figsize=(7, 3.5))
        for grupa, kolor in KOLORY.items():
            czesc = wynik[wynik["grupa_glebokosci"] == grupa]
            ax.scatter(czesc["depth_km"], czesc["mag"], s=18, color=kolor, alpha=0.7,
                       edgecolor="black", linewidth=0.3, label=grupa)
        ax.set_xlabel("Głębokość [km]")
        ax.set_ylabel("Magnituda [M]")
        ax.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        if len(wynik) > 2:
            st.caption(f"Korelacja Pearsona: {wynik['mag'].corr(wynik['depth_km']):.2f}")

# ------------------------------------------------------------------ tabela
with zakladka_tabela:
    kol1, kol2 = st.columns([3, 1])
    with kol1:
        st.subheader("Przefiltrowane zdarzenia (od najsilniejszych)")
        tabela = wynik.sort_values("mag", ascending=False)[
            ["datetime", "mag", "magType", "depth_km", "grupa_glebokosci", "place", "panstwo", "url"]
        ].rename(columns={
            "datetime": "data (UTC)", "mag": "magnituda", "magType": "typ magnitudy",
            "depth_km": "głębokość [km]", "grupa_glebokosci": "grupa głębokości",
            "place": "miejsce", "panstwo": "państwo / morze", "url": "USGS",
        })
        st.dataframe(
            tabela, hide_index=True,
            column_config={
                "data (UTC)": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
                "głębokość [km]": st.column_config.NumberColumn(format="%.1f"),
                "USGS": st.column_config.LinkColumn(display_text="szczegóły"),
            },
        )
    with kol2:
        st.subheader("Top 10 obszarów")
        st.dataframe(wynik["panstwo"].value_counts().head(10).rename("liczba zdarzeń").rename_axis("państwo / morze"))

    st.download_button(
        "⬇️ Pobierz przefiltrowane dane (CSV)",
        data=wynik.to_csv(index=False).encode("utf-8"),
        file_name="trzesienia_filtr.csv",
        mime="text/csv",
    )
