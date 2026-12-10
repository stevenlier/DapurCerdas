
import ast
import io
import json
import os
import re
from pathlib import Path

import requests
from dotenv import load_dotenv

import pandas as pd
import streamlit as st
from PIL import Image
from sbert_matcher import SBERTRecipeMatcher

# Baca konfigurasi lokal dari file .env di folder proyek.
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
VISION_API_URL = os.getenv("VISION_API_URL", "").strip()
VISION_API_KEY = os.getenv("VISION_API_KEY", "").strip()

# =========================================================
# KONFIGURASI APLIKASI
# =========================================================

# Ambang minimal kecocokan semantik Sentence-BERT.
SBERT_THRESHOLD = 0.85

st.set_page_config(
    page_title="DapurCerdas",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# DESAIN ANTARMUKA
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --forest: #173d2b;
        --green: #286044;
        --green-hover: #1c4933;
        --mint: #e8f2e6;
        --cream: #f5f7f2;
        --ink: #26382d;
        --muted: #6b796f;
        --border: #e0e8df;
        --white: #ffffff;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: var(--cream);
        color: var(--ink);
    }

    .block-container {
        max-width: 1240px;
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        color: var(--forest);
        letter-spacing: -0.025em;
    }

    h1 { font-weight: 800; }
    h2 { font-weight: 750; }
    h3 { font-weight: 700; }

    p, li, [data-testid="stMarkdownContainer"] {
        line-height: 1.65;
    }

    /* Hero / banner */
    .hero {
        background: linear-gradient(125deg, #e3f0e2 0%, #f0f5e7 65%, #faf5e8 100%);
        padding: clamp(1.6rem, 4vw, 3.1rem);
        border-radius: 26px;
        border: 1px solid #d9e7d6;
        margin-bottom: 1.7rem;
        position: relative;
        overflow: hidden;
        box-shadow: 0 12px 30px rgba(28, 64, 42, 0.06);
    }

    .hero:after {
        content: '🥬';
        position: absolute;
        right: 4%;
        bottom: -24px;
        font-size: clamp(5rem, 12vw, 9rem);
        opacity: 0.14;
        transform: rotate(-12deg);
        pointer-events: none;
    }

    .hero-label {
        color: var(--green);
        text-transform: uppercase;
        font-size: 0.75rem;
        font-weight: 800;
        letter-spacing: 1.8px;
    }

    .hero-title {
        color: var(--forest);
        font-size: clamp(2.2rem, 5vw, 3.5rem);
        font-weight: 800;
        line-height: 1.08;
        letter-spacing: -0.05em;
        margin-top: 0.65rem;
        margin-bottom: 0.9rem;
        position: relative;
        z-index: 1;
    }

    .hero-description {
        color: #52695a;
        font-size: 1.03rem;
        line-height: 1.75;
        max-width: 700px;
        position: relative;
        z-index: 1;
    }

    /* Content panels and recipe cards */
    .panel {
        background: var(--white);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 1.35rem;
        margin-bottom: 1rem;
        box-shadow: 0 5px 20px rgba(28, 64, 42, 0.045);
    }

    .panel h3 {
        font-size: 1.08rem;
        margin-bottom: 0.45rem;
    }

    .panel p {
        color: var(--muted);
        line-height: 1.7;
        font-size: 0.94rem;
    }

    .step-card {
        background: var(--white);
        border: 1px solid var(--border);
        border-radius: 19px;
        padding: 1.25rem;
        min-height: 165px;
        height: 100%;
        box-shadow: 0 5px 20px rgba(28, 64, 42, 0.04);
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }

    .step-number {
        display: inline-flex;
        width: 38px;
        height: 38px;
        align-items: center;
        justify-content: center;
        border-radius: 12px;
        background: var(--mint);
        color: var(--green);
        font-weight: 800;
        margin-bottom: 0.8rem;
    }

    .step-card h3 {
        font-size: 1.05rem;
        margin: 0 0 0.45rem 0;
    }

    .step-card p {
        color: var(--muted);
        font-size: 0.92rem;
        line-height: 1.65;
        margin-bottom: 0;
    }

    .chip {
        display: inline-block;
        background: #e8f4eb;
        color: #245b3e;
        border: 1px solid #d3e8d9;
        border-radius: 999px;
        padding: 7px 12px;
        margin: 3px;
        font-size: 0.88rem;
        font-weight: 600;
    }

    .page-kicker {
        color: var(--green);
        font-size: 0.76rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 0.3rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #edf3e9;
        border-right: 1px solid #dce6d9;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.25rem;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #52695a;
    }

    [data-testid="stSidebar"] hr {
        border-color: #d8e3d5;
    }

    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 0.35rem;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        border-radius: 11px;
        padding: 0.35rem 0.55rem;
    }

    /* Inputs and upload area */
    [data-testid="stFileUploader"] {
        background: #fff;
        border: 1px dashed #b7cbb8;
        border-radius: 16px;
        padding: 0.55rem;
    }

    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] > div > div {
        border-radius: 11px;
    }

    [data-testid="stMetric"] {
        background: #fff;
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1rem;
        box-shadow: 0 4px 16px rgba(28, 64, 42, 0.035);
    }

    [data-testid="stMetricValue"] {
        color: var(--forest);
        font-weight: 800;
    }

    [data-testid="stExpander"] {
        background: #fff;
        border: 1px solid var(--border);
        border-radius: 14px;
        overflow: hidden;
    }

    /* Buttons */
    div.stButton > button,
    div.stDownloadButton > button,
    [data-testid="stFormSubmitButton"] button {
        border-radius: 12px;
        min-height: 44px;
        font-weight: 700;
        border: 1px solid #d4e1d3;
        transition: all 0.16s ease;
    }

    div.stButton > button[kind="primary"],
    div.stDownloadButton > button[kind="primary"] {
        background: var(--green);
        border-color: var(--green);
        color: #fff;
    }

    div.stButton > button[kind="primary"]:hover,
    div.stDownloadButton > button[kind="primary"]:hover {
        background: var(--green-hover);
        border-color: var(--green-hover);
        color: #fff;
        box-shadow: 0 4px 12px rgba(28, 73, 51, 0.16);
    }

    div.stButton > button:focus,
    div.stDownloadButton > button:focus {
        box-shadow: 0 0 0 3px rgba(40, 96, 68, 0.18);
    }

    /* Separators and tables */
    hr {
        border-color: #e1e8df;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 12px;
        overflow: hidden;
    }

    @media (max-width: 700px) {
        .block-container {
            padding-top: 1rem;
        }
        .hero {
            border-radius: 20px;
        }
        .hero-title {
            font-size: 2.15rem;
        }
        .step-card {
            min-height: auto;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# SESSION STATE
# Menyimpan data sementara selama aplikasi digunakan
# =========================================================

defaults = {
    "image_bytes": None,
    "image_name": None,
    "detected_ingredients": [],
    "detected_ingredient_items": [],
    "confirmed_ingredients": [],
    "recommendations": [],
    "recommendation_input": [],
    "semantic_filtered_inputs": [],
    "semantic_rejected_inputs": [],
    "confirmed_ingredient_quantities": {},
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value



# =========================================================
# FUNGSI BANTU
# =========================================================


def parse_full_ingredients(value):
    """Mempertahankan takaran dan mengubah kolom ingredients menjadi list."""
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]

    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return []

    raw_text = str(value).strip()
    if not raw_text or raw_text.lower() in {"nan", "none", "null"}:
        return []

    # Dataset dapat menyimpan daftar sebagai list Python atau JSON.
    for parser in (ast.literal_eval, json.loads):
        try:
            parsed = parser(raw_text)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except (ValueError, SyntaxError, json.JSONDecodeError, TypeError):
            pass

    # Jika formatnya teks biasa, utamakan pemisah baris; kemudian titik koma.
    if "\n" in raw_text:
        items = raw_text.splitlines()
    elif ";" in raw_text:
        items = raw_text.split(";")
    else:
        items = [raw_text]

    return [item.strip().strip("-'\" ") for item in items if item.strip().strip("-'\" ")]


def show_ingredient_chips(ingredients):
    """Render daftar bahan sebagai chip visual yang aman untuk teks pengguna."""
    if ingredients is None:
        st.caption("Belum ada bahan untuk ditampilkan.")
        return

    if isinstance(ingredients, str):
        items = parse_full_ingredients(ingredients)
    else:
        try:
            items = list(ingredients)
        except TypeError:
            items = [ingredients]

    cleaned = []
    seen = set()
    for item in items:
        if isinstance(item, dict):
            name = str(item.get("name", item.get("ingredient", ""))).strip()
        else:
            name = str(item).strip()
        if not name or name.lower() in {"nan", "none", "null"}:
            continue
        key = name.casefold()
        if key not in seen:
            cleaned.append(name)
            seen.add(key)

    if not cleaned:
        st.caption("Belum ada bahan untuk ditampilkan.")
        return

    chips_html = "".join(
        f'<span class="chip">{__import__("html").escape(name)}</span>'
        for name in cleaned
    )
    st.markdown(chips_html, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model SBERT dan embedding resep...")
def get_sbert_matcher(threshold=SBERT_THRESHOLD):
    """Memuat model dan embedding sekali selama sesi server Streamlit.

    Threshold menjadi argumen cache agar instance dengan konfigurasi lama
    (misalnya 0.65) tidak dipakai kembali.
    """
    return SBERTRecipeMatcher(
        csv_path=str(BASE_DIR / "resep.csv"),
        threshold=threshold,
    )




def detect_ingredients_via_api(
    image_bytes,
    api_url,
    api_key="",
    filename="ingredient_image"
):
    """
    Mengirim gambar asli ke API Qwen2-VL.
    Mempertahankan format JPG, JPEG, PNG, dan WEBP.
    Mengembalikan hasil deteksi beserta diagnostik.
    """

    if not api_url.strip():
        raise ValueError("VISION_API_URL belum diatur.")

    if not api_key.strip():
        raise ValueError("VISION_API_KEY belum diatur.")

    if not image_bytes:
        raise ValueError("Gambar kosong.")

    # ==============================================
    # DETEKSI FORMAT ASLI GAMBAR
    # ==============================================

    with Image.open(io.BytesIO(image_bytes)) as img:
        image_format = img.format

    format_map = {
        "JPEG": ("jpg", "image/jpeg"),
        "PNG": ("png", "image/png"),
        "WEBP": ("webp", "image/webp")
    }

    if image_format not in format_map:
        raise ValueError(
            f"Format gambar tidak didukung: {image_format}"
        )

    extension, mime_type = format_map[image_format]

    # ==============================================
    # PENGIRIMAN GAMBAR ASLI
    # TANPA RESIZE DAN KOMPRESI
    # ==============================================

    endpoint = api_url.strip().rstrip("/")

    if not endpoint.endswith("/detect"):
        endpoint += "/detect"

    headers = {
        "X-API-Key": api_key.strip()
    }

    files = {
        "file": (
            f"ingredient_image.{extension}",
            image_bytes,
            mime_type
        )
    }

    response = requests.post(
        endpoint,
        files=files,
        headers=headers,
        timeout=180
    )

    response.raise_for_status()

    payload = response.json()

    # ==============================================
    # VALIDASI RESPONS API
    # ==============================================

    raw_ingredients = payload.get(
        "ingredients",
        []
    )

    if not isinstance(raw_ingredients, list):
        raise ValueError(
            "Respons API tidak berisi daftar ingredients yang valid."
        )

    # ==============================================
    # GABUNGKAN NAMA BAHAN
    # ==============================================

    merged = {}

    for item in raw_ingredients:

        if isinstance(item, dict):

            name = str(
                item.get("name", "")
            ).strip().lower()

            quantity = item.get("quantity", 1)

        else:

            name = str(item).strip().lower()
            quantity = 1

        if not name:
            continue

        try:
            quantity = max(1, int(float(quantity)))
        except (TypeError, ValueError):
            quantity = 1

        key = name.casefold()

        if key in merged:
            merged[key]["quantity"] += quantity

        else:
            merged[key] = {
                "name": name,
                "quantity": quantity
            }

    # ==============================================
    # KEMBALIKAN HASIL DAN DIAGNOSTIK
    # ==============================================

    return {
        "ingredients": list(merged.values()),
        "raw_output": payload.get("raw_output", ""),
        "json_status": payload.get("json_status", ""),
        "image_format": image_format,
        "image_resolution": payload.get(
            "image_resolution",
            {}
        )
    }




def show_recipe_card(recipe, rank):
    """Menampilkan kartu hasil rekomendasi SBERT."""
    with st.container(border=True):
        left, right = st.columns([4, 1])

        with left:
            st.markdown(f"### {rank}. {recipe['title']}")

        with right:
            st.metric("Skor matching", f"{recipe['score']:.3f}")

        matched_count = recipe.get("matched_ingredient_count", len(recipe.get("matched_ingredients", [])))
        ner_count = recipe.get("ner_ingredient_count", len(recipe.get("ingredients", [])))
        st.caption(
            f"Cakupan bahan NER: {recipe['coverage']:.1%} "
            f"({matched_count}/{ner_count} bahan cocok) · "
            f"Rata-rata similarity bahan cocok: {recipe['similarity_mean']:.3f}"
        )

        st.markdown("**Daftar bahan yang dibutuhkan**")
        required_ingredients = parse_full_ingredients(
            recipe.get("required_ingredients")
        )
        if required_ingredients:
            # Setiap bahan dirender sebagai satu bullet/baris tersendiri.
            st.markdown("\n".join(f"- {item}" for item in required_ingredients))
        else:
            st.info("Daftar bahan lengkap tidak tersedia; menampilkan bahan hasil ekstraksi NER.")
            show_ingredient_chips(recipe.get("ingredients", []))
        with st.expander("Lihat bahan hasil ekstraksi NER untuk pencocokan"):
            show_ingredient_chips(recipe.get("ingredients", []))

        matched = recipe.get("matched_ingredients", [])
        if matched:
            st.markdown("**Bahan yang cocok secara semantik**")
            for item in matched:
                st.write(
                    f"- {item['recipe_ingredient']} ← "
                    f"{item['user_ingredient']} "
                    f"(similarity {item['similarity']:.3f})"
                )

        missing = recipe.get("missing_ingredients", [])
        if missing:
            st.markdown("**Bahan NER yang tidak lolos threshold (tidak digunakan untuk rekomendasi)**")
            show_ingredient_chips(missing)
        else:
            st.success("Semua bahan NER pada resep ini memiliki pasangan dengan similarity minimal 0.85.")

        with st.expander("👨‍🍳 Lihat Cara Memasak", expanded=False):
            directions = recipe.get("directions")
            steps = []

            if isinstance(directions, list):
                steps = [str(step).strip() for step in directions if str(step).strip()]
            elif directions is not None and str(directions).strip().lower() not in {"nan", "none", ""}:
                directions_text = str(directions).strip()

                # Dataset bisa menyimpan directions sebagai teks list Python/JSON,
                # misalnya: ["Step one.", "Step two."]
                parsed_directions = None
                try:
                    parsed_directions = ast.literal_eval(directions_text)
                except (ValueError, SyntaxError):
                    try:
                        parsed_directions = json.loads(directions_text)
                    except (json.JSONDecodeError, TypeError):
                        parsed_directions = None

                if isinstance(parsed_directions, list):
                    steps = [
                        str(step).strip().strip(" \"'")
                        for step in parsed_directions
                        if str(step).strip()
                    ]
                else:
                    # Kalau bukan list, pisahkan berdasarkan baris baru.
                    steps = [
                        step.strip(" \t-*•")
                        for step in re.split(r"\r?\n+", directions_text)
                        if step.strip(" \t-*•")
                    ]

                    # Kalau masih satu paragraf, pisahkan berdasarkan akhir kalimat.
                    if len(steps) == 1:
                        steps = [
                            step.strip(" \t-*•")
                            for step in re.split(r"(?<=[.!?])\s+", steps[0])
                            if step.strip(" \t-*•")
                        ]

                    # Alternatif: pisahkan berdasarkan nomor langkah yang sudah ada.
                    if len(steps) == 1:
                        numbered_steps = re.split(
                            r"(?<!\d)\s+(?=\d+[.)]\s)",
                            steps[0],
                        )
                        if len(numbered_steps) > 1:
                            steps = numbered_steps

            if steps:
                for step_number, step in enumerate(steps, start=1):
                    step = re.sub(
                        r"^\s*(?:(?:step|langkah)\s*)?\d+[.)]?\s*",
                        "",
                        str(step),
                        flags=re.IGNORECASE,
                    ).strip().strip(" \"'")
                    if step:
                        st.markdown(f"**{step_number}.** {step}")
                        st.write("")
            else:
                st.info("Petunjuk memasak tidak tersedia pada dataset.")

        link = recipe.get("link")
        if link and str(link).strip().lower() not in {"nan", "none", ""}:
            st.markdown(f"[Buka sumber resep]({link})")


# =========================================================
# NAVIGASI
# =========================================================

PAGES = [
    "Beranda",
    "Deteksi Bahan",
    "Validasi Bahan",
    "Rekomendasi Resep",
    "Tentang Sistem",
]


def go_to_page(target_page):
    """Mengubah halaman aktif melalui tombol Sebelumnya/Selanjutnya."""
    if target_page in PAGES:
        st.session_state.page = target_page


def show_page_navigation(current_page):
    """Menampilkan navigasi halaman di bagian bawah konten."""
    current_index = PAGES.index(current_page)
    st.divider()
    col_prev, col_info, col_next = st.columns([1, 2, 1])

    with col_prev:
        if current_index > 0:
            st.button(
                "← Sebelumnya",
                key=f"prev_{current_page}",
                use_container_width=True,
                on_click=go_to_page,
                args=(PAGES[current_index - 1],),
            )

    with col_info:
        st.markdown(
            f"<div style='text-align:center; padding-top:10px;'>"
            f"Halaman {current_index + 1} dari {len(PAGES)}"
            f"</div>",
            unsafe_allow_html=True,
        )

    with col_next:
        if current_index < len(PAGES) - 1:
            st.button(
                "Selanjutnya →",
                key=f"next_{current_page}",
                type="primary",
                use_container_width=True,
                on_click=go_to_page,
                args=(PAGES[current_index + 1],),
            )


with st.sidebar:
    st.markdown(
        "<div style='display:flex;align-items:center;gap:10px;font-size:1.35rem;font-weight:800;color:#173d2b;'>"
        "<span style='display:inline-flex;align-items:center;justify-content:center;width:42px;height:42px;"
        "border-radius:14px;background:#dcebdc;'>🥗</span>DapurCerdas</div>",
        unsafe_allow_html=True,
    )
    st.caption("Temukan resep dari bahan yang tersedia.")

    page = st.radio(
        "Menu utama",
        PAGES,
        key="page",
    )

    st.divider()

    st.markdown("**Tahapan sistem**")
    st.markdown(
        """
        1. Unggah foto bahan
        2. Deteksi bahan makanan
        3. Validasi bahan
        4. Pencocokan semantik
        5. Rekomendasi resep
        """
    )

    st.caption("Rekomendasi resep berbasis pencocokan semantik.")


# =========================================================
# HALAMAN 1: BERANDA
# =========================================================

if page == "Beranda":
    st.markdown(
        """
        <div class="hero">
            <div class="hero-label">Masak lebih cerdas · Kurangi bahan terbuang</div>
            <div class="hero-title">Bahan di kulkas,<br>inspirasi di meja makan.</div>
            <div class="hero-description">
                Unggah foto bahan makanan yang kamu punya. Periksa hasil deteksi,
                sesuaikan daftar bahan, lalu temukan resep yang paling relevan
                dari dataset resep menggunakan pencocokan semantik.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Dari bahan menjadi hidangan")
    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-number">01</div>
                <h3>📷 Unggah foto</h3>
                <p>Masukkan gambar bahan makanan yang tersedia.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-number">02</div>
                <h3>✍️ Periksa bahan</h3>
                <p>Periksa hasil deteksi dan sesuaikan daftar bahan.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-number">03</div>
                <h3>🍲 Temukan resep</h3>
                <p>Lihat resep yang paling sesuai dengan bahanmu.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Siap mencari inspirasi masakan?")
    st.markdown("Mulai dengan foto bahan yang tersedia di rumah.")


    show_page_navigation("Beranda")


# =========================================================
# HALAMAN 2: DETEKSI BAHAN
# =========================================================

elif page == "Deteksi Bahan":
    st.markdown("<div class='page-kicker'>LANGKAH 1 DARI 3</div>", unsafe_allow_html=True)
    st.title("Deteksi bahan makanan")

    st.write(
        "Unggah foto bahan makanan untuk memulai proses deteksi."
    )

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        uploaded_file = st.file_uploader(
            "Pilih foto bahan makanan",
            type=["jpg", "jpeg", "png", "webp"],
        )

        if uploaded_file is not None:
            image_bytes = uploaded_file.getvalue()

            st.session_state.image_bytes = image_bytes
            st.session_state.image_name = uploaded_file.name

        if st.session_state.image_bytes:
            try:
                image = Image.open(
                    io.BytesIO(st.session_state.image_bytes)
                ).convert("RGB")

                st.image(
                    image,
                    caption=st.session_state.image_name,
                    use_container_width=True,
                )
            except Exception:
                st.error("Gambar tidak dapat dibuka.")
        else:
            st.markdown(
                """
                <div class="panel">
                    <h3>Area pratinjau gambar</h3>
                    <p>Foto akan muncul di sini setelah diunggah.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right:
        st.markdown(
            """
            <div class="panel">
                <h3>Model deteksi</h3>
                <p><b>Qwen2-VL-2B-Instruct</b></p>
                <p>Model ini direncanakan untuk mengenali bahan
                makanan yang terlihat pada citra.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(
            "Koneksi Qwen2-VL dikonfigurasi oleh pengelola aplikasi. "
            "Anda cukup mengunggah foto bahan makanan."
        )
        api_url = VISION_API_URL
        api_key = VISION_API_KEY
        config_ready = bool(api_url and api_key)
        if not config_ready:
            # Jangan meminta pengguna website memasukkan atau menghubungkan endpoint.
            # Konfigurasi layanan dikelola secara lokal melalui file .env oleh pengembang.
            st.caption("Layanan deteksi foto sementara tidak tersedia.")

        
        if st.button(
            "🔎 Proses gambar dengan Qwen2-VL",
            type="primary",
            use_container_width=True,
            disabled=(
                not bool(st.session_state.image_bytes)
                or not config_ready
            ),
        ):
            try:
                with st.spinner(
                    "Mengirim gambar ke Qwen2-VL di Google Colab..."
                ):

                    api_result = detect_ingredients_via_api(
                        st.session_state.image_bytes,
                        api_url,
                        api_key,
                        st.session_state.image_name
                    )

                # Ambil daftar bahan dari respons API
                detected = api_result["ingredients"]

                if not detected:

                    st.warning(
                        "Qwen2-VL belum menemukan bahan makanan."
                    )

                    with st.expander("Diagnostik deteksi"):

                        st.write(
                            "Format:",
                            api_result["image_format"]
                        )

                        st.write(
                            "Resolusi:",
                            api_result["image_resolution"]
                        )

                        st.write(
                            "JSON Status:",
                            api_result["json_status"]
                        )

                        st.code(
                            api_result["raw_output"]
                        )

                else:

                    # Simpan hasil deteksi
                    st.session_state.detected_ingredient_items = detected

                    st.session_state.detected_ingredients = [
                        item["name"] for item in detected
                    ]

                    st.session_state.confirmed_ingredients = []
                    st.session_state.recommendations = []
                    st.session_state.confirmed_ingredient_quantities = {}

                    # Reset data validasi sebelumnya
                    st.session_state.pop(
                        "validation_items", None
                    )

                    st.session_state.pop(
                        "validation_source", None
                    )

                    st.success(
                        f"Deteksi berhasil: {len(detected)} bahan ditemukan."
                    )

                    with st.expander("Detail hasil deteksi"):

                        st.write(
                            "Format:",
                            api_result["image_format"]
                        )

                        st.write(
                            "Resolusi:",
                            api_result["image_resolution"]
                        )

                        st.write(
                            "JSON Status:",
                            api_result["json_status"]
                        )

                        st.json(detected)

            except requests.exceptions.Timeout:

                st.error(
                    "Permintaan ke Colab melewati batas waktu. "
                    "Pastikan runtime Colab masih aktif."
                )

            except requests.exceptions.RequestException as error:

                st.error(
                    f"Tidak dapat menghubungi API Colab: {error}"
                )

            except Exception as error:

                st.error(
                    f"Deteksi gagal: {error}"
                )


    if st.session_state.detected_ingredients:
        st.divider()
        st.subheader("Hasil deteksi")

        show_ingredient_chips(
            st.session_state.detected_ingredients
        )

        st.caption(
            "Pastikan daftar bahan telah diperiksa sebelum "
            "melanjutkan ke tahap berikutnya."
        )

    show_page_navigation("Deteksi Bahan")


# =========================================================
# HALAMAN 3: VALIDASI BAHAN
# =========================================================



elif page == "Validasi Bahan":
    st.markdown("<div class='page-kicker'>LANGKAH 2 DARI 3</div>", unsafe_allow_html=True)
    st.title("Periksa bahan makanan")
    st.write(
        "Periksa bahan yang terdeteksi. Sesuaikan jumlahnya, "
        "hapus bahan yang tidak digunakan, atau tambahkan bahan secara manual."
    )

    # Inisialisasi daftar bahan dan jumlah
    if (
        "validation_items" not in st.session_state
        or st.session_state.get("validation_source")
        != st.session_state.get("detected_ingredients", [])
    ):
        detected = st.session_state.get("detected_ingredients", [])

        detected_items = st.session_state.get("detected_ingredient_items", [])
        quantity_by_name = {
            str(item.get("name", "")).casefold(): item.get("quantity", 1)
            for item in detected_items if isinstance(item, dict)
        }
        st.session_state.validation_items = [
            {
                "nama": bahan,
                "jumlah": max(1, int(quantity_by_name.get(str(bahan).casefold(), 1)))
            }
            for bahan in detected
        ]
        st.session_state.validation_source = detected.copy()
        st.session_state.validation_add_mode = False

    # Fungsi tombol jumlah
    def kurangi_jumlah(index):
        item = st.session_state.validation_items[index]
        if item["jumlah"] > 1:
            item["jumlah"] -= 1

    def tambah_jumlah(index):
        st.session_state.validation_items[index]["jumlah"] += 1

    def hapus_bahan(index):
        st.session_state.validation_items.pop(index)

    # Header tabel
    header = st.columns([4, 1.5, 3])
    header[0].markdown("**Bahan terdeteksi**")
    header[1].markdown("**Jumlah**")
    header[2].markdown("**Atur jumlah**")

    st.divider()

    # Isi tabel
    for i, item in enumerate(st.session_state.validation_items):
        kolom = st.columns([4, 1.5, 3], vertical_alignment="center")

        kolom[0].write(item["nama"].capitalize())
        kolom[1].write(str(item["jumlah"]))

        tombol = kolom[2].columns(3)

        tombol[0].button(
            "−",
            key=f"kurangi_{i}",
            help="Kurangi jumlah",
            use_container_width=True,
            on_click=kurangi_jumlah,
            args=(i,),
        )

        tombol[1].button(
            "🗑",
            key=f"hapus_{i}",
            help="Hapus bahan",
            use_container_width=True,
            on_click=hapus_bahan,
            args=(i,),
        )

        tombol[2].button(
            "+",
            key=f"tambah_{i}",
            help="Tambah jumlah",
            use_container_width=True,
            on_click=tambah_jumlah,
            args=(i,),
        )

        st.divider()

    # Tombol tambah bahan manual di bawah tabel
    if st.button(
        "＋ Tambahkan bahan yang tidak terdeteksi",
        use_container_width=True,
    ):
        st.session_state.validation_add_mode = True

    if st.session_state.get("validation_add_mode", False):
        with st.form("form_tambah_bahan", clear_on_submit=True):
            nama_baru = st.text_input("Nama bahan")
            jumlah_baru = st.number_input(
                "Jumlah",
                min_value=1,
                value=1,
                step=1,
            )

            kolom_simpan, kolom_batal = st.columns(2)
            simpan = kolom_simpan.form_submit_button(
                "Tambahkan",
                use_container_width=True,
            )
            batal = kolom_batal.form_submit_button(
                "Batal",
                use_container_width=True,
            )

            if simpan:
                nama_baru = nama_baru.strip().lower()

                if not nama_baru:
                    st.warning("Nama bahan tidak boleh kosong.")
                elif any(
                    x["nama"].lower() == nama_baru
                    for x in st.session_state.validation_items
                ):
                    st.warning("Bahan tersebut sudah ada di tabel.")
                else:
                    st.session_state.validation_items.append({
                        "nama": nama_baru,
                        "jumlah": int(jumlah_baru),
                    })
                    st.session_state.validation_add_mode = False
                    st.rerun()

            if batal:
                st.session_state.validation_add_mode = False
                st.rerun()

    st.divider()

    # Simpan hasil validasi
    if st.button("Simpan Validasi", type="primary", use_container_width=True):
        st.session_state.confirmed_ingredients = [
            item["nama"]
            for item in st.session_state.validation_items
            if item["nama"].strip()
        ]

        # Simpan juga jumlah bahan agar dapat dipakai pada proses berikutnya
        st.session_state.confirmed_ingredient_quantities = {
            item["nama"]: item["jumlah"]
            for item in st.session_state.validation_items
        }

        st.success("Validasi bahan berhasil disimpan!")
        st.write("**Bahan yang dikonfirmasi:**")

        for item in st.session_state.validation_items:
            st.write(f"- {item['nama'].capitalize()} — {item['jumlah']}")

    show_page_navigation("Validasi Bahan")


# =========================================================
# HALAMAN 4: REKOMENDASI RESEP
# =========================================================

elif page == "Rekomendasi Resep":
    st.markdown("<div class='page-kicker'>LANGKAH 3 DARI 3</div>", unsafe_allow_html=True)
    st.title("Rekomendasi resep")

    ingredients = st.session_state.confirmed_ingredients

    if not ingredients:
        st.warning(
            "Validasi bahan terlebih dahulu sebelum mencari resep."
        )
    elif not (BASE_DIR / "resep.csv").exists():
        st.error(
            "File resep.csv tidak ditemukan. Letakkan resep.csv "
            "di folder yang sama dengan app.py."
        )
    else:
        st.markdown("### Bahan yang digunakan")
        show_ingredient_chips(ingredients)

        quantities = st.session_state.get("confirmed_ingredient_quantities", {})
        if quantities:
            st.caption(
                "Jumlah yang dikonfirmasi: " + ", ".join(
                    f"{name}: {quantity}"
                    for name, quantity in quantities.items()
                    if name in ingredients
                )
            )

        col1, col2 = st.columns(2)
        with col1:
            top_k = st.selectbox(
                "Jumlah rekomendasi",
                [3, 5, 10],
                index=0,
            )
        with col2:
            st.selectbox(
                "Metode pencocokan",
                ["Sentence-BERT + cosine similarity"],
                disabled=True,
            )
            st.caption(f"Threshold kecocokan semantik: ≥ {SBERT_THRESHOLD:.2f}")

        if st.button(
            "✨ Cari Resep",
            type="primary",
            use_container_width=True,
        ):
            try:
                matcher = get_sbert_matcher(threshold=SBERT_THRESHOLD)
                with st.spinner("Mencocokkan bahan dengan dataset resep..."):
                    ranked = matcher.recommend(
                        user_ingredients=ingredients,
                        top_k=top_k,
                    )

                # Sesuaikan struktur keluaran matcher dengan kartu UI.
                for item in ranked:
                    title_match = matcher.recipes[
                        matcher.recipes["title"].astype(str) == str(item["title"])
                    ]
                    if not title_match.empty:
                        row = title_match.iloc[0]
                        item["ingredients"] = row["parsed_ner"]
                        item["required_ingredients"] = row.get("ingredients", "")

                st.session_state.recommendations = ranked
                st.session_state.recommendation_input = list(ingredients)
                st.session_state.semantic_filtered_inputs = (
                    matcher.last_filtered_user_ingredients.copy()
                )
                st.session_state.semantic_rejected_inputs = (
                    matcher.last_rejected_user_ingredients.copy()
                )
            except Exception as error:
                st.session_state.recommendations = []
                st.error(f"Gagal menjalankan SBERT: {error}")

        results = st.session_state.recommendations
        previous_input = st.session_state.get("recommendation_input", [])
        if results and previous_input != list(ingredients):
            st.info("Daftar bahan berubah. Tekan **Cari Resep** untuk memperbarui rekomendasi.")
        elif results:
            st.divider()
            st.subheader("Hasil rekomendasi SBERT")
            st.caption(
                "Skor menggabungkan cakupan bahan NER yang lolos threshold 0.85 "
                "dan rata-rata similarity dari bahan yang cocok saja. Skor bukan probabilitas."
            )

            col1, col2, col3 = st.columns(3)
            col1.metric("Bahan pengguna", len(ingredients))
            col2.metric("Resep ditampilkan", len(results))
            col3.metric("Model semantik", "SBERT aktif")

            filtered_inputs = st.session_state.get("semantic_filtered_inputs", [])
            rejected_inputs = st.session_state.get("semantic_rejected_inputs", [])

            st.markdown("**Bahan input yang lolos threshold dan digunakan untuk rekomendasi**")
            show_ingredient_chips(filtered_inputs)

            if rejected_inputs:
                st.markdown("**Bahan input yang tidak digunakan (tidak mencapai threshold 0.85)**")
                show_ingredient_chips(rejected_inputs)

            for rank, recipe in enumerate(results, start=1):
                show_recipe_card(recipe, rank)

            export_data = pd.DataFrame([
                {
                    "peringkat": rank,
                    "nama_resep": recipe["title"],
                    "skor_matching": recipe["score"],
                    "cakupan_bahan": recipe["coverage"],
                    "rata_rata_similarity": recipe["similarity_mean"],
                    "bahan_cocok": "; ".join(
                        f"{x['recipe_ingredient']} <- {x['user_ingredient']}"
                        for x in recipe.get("matched_ingredients", [])
                    ),
                    "bahan_belum_terkonfirmasi": "; ".join(
                        recipe.get("missing_ingredients", [])
                    ),
                    "link": recipe.get("link", ""),
                }
                for rank, recipe in enumerate(results, start=1)
            ])

            st.download_button(
                "⬇️ Unduh hasil dalam CSV",
                data=export_data.to_csv(index=False).encode("utf-8-sig"),
                file_name="hasil_rekomendasi_sbert.csv",
                mime="text/csv",
            )

    show_page_navigation("Rekomendasi Resep")


# =========================================================
# HALAMAN 5: TENTANG SISTEM
# =========================================================

elif page == "Tentang Sistem":
    st.title("ℹ️ Tentang Sistem")

    st.markdown(
        """
        Sistem ini dirancang untuk memberikan rekomendasi resep
        berdasarkan bahan makanan yang terlihat pada foto.
        Pengguna tetap dapat memeriksa dan memperbaiki daftar
        bahan sebelum pencocokan resep dilakukan.
        """
    )

    st.subheader("Arsitektur sistem")

    st.code(
        """
Foto bahan makanan
        |
        v
Qwen2-VL-2B-Instruct
Deteksi bahan dari citra
        |
        v
Validasi oleh pengguna
Tambah / hapus bahan
        |
        v
Sentence-BERT
Representasi teks menjadi embedding
        |
        v
Cosine similarity
Pencocokan semantik bahan
        |
        v
Agregasi skor resep
        |
        v
Peringkat rekomendasi resep
        """,
        language="text",
    )

    st.subheader("Komponen penelitian")

    components = pd.DataFrame([
        {
            "Komponen": "Antarmuka",
            "Teknologi": "Streamlit",
            "Status": "Sudah dibuat",
        },
        {
            "Komponen": "Deteksi bahan",
            "Teknologi": "Qwen2-VL-2B-Instruct",
            "Status": "Terhubung melalui API",
        },
        {
            "Komponen": "Embedding semantik",
            "Teknologi": "paraphrase-multilingual-MiniLM-L12-v2",
            "Status": "Terintegrasi",
        },
        {
            "Komponen": "Dataset resep",
            "Teknologi": "CSV dengan kolom NER",
            "Status": "resep.csv (wajib untuk SBERT)",
        },
    ])

    st.dataframe(
        components,
        hide_index=True,
        use_container_width=True,
    )

    st.caption("Sistem menggunakan dataset resep dan komponen model yang dikonfigurasi pada aplikasi.")

    show_page_navigation("Tentang Sistem")
