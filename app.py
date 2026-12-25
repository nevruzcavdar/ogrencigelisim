import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Öğrenci Gelişim ve Başarı Sınıflandırma Paneli",
    page_icon="📚",
    layout="wide",
)

DATA_PATH = "data/student-por.csv"
UCI_URL = "https://archive.ics.uci.edu/dataset/320/student+performance"

NUMERIC_LABELS = {
    "age": "Yaş",
    "Medu": "Anne eğitim düzeyi (0-4)",
    "Fedu": "Baba eğitim düzeyi (0-4)",
    "traveltime": "Okula ulaşım süresi (1-4)",
    "studytime": "Haftalık çalışma süresi (1-4)",
    "failures": "Geçmiş ders tekrarı sayısı",
    "famrel": "Aile ilişkileri kalitesi (1-5)",
    "freetime": "Okul sonrası boş zaman (1-5)",
    "goout": "Arkadaşlarla dışarı çıkma (1-5)",
    "Dalc": "Hafta içi alkol tüketimi (1-5)",
    "Walc": "Hafta sonu alkol tüketimi (1-5)",
    "health": "Genel sağlık durumu (1-5)",
    "absences": "Devamsızlık (gün)",
}

FEATURE_DESCRIPTIONS = {
    "school": "Okul (GP: Gabriel Pereira, MS: Mousinho da Silveira)",
    "sex": "Cinsiyet (F: Kadın, M: Erkek)",
    "age": "Öğrenci yaşı (15–22)",
    "address": "Yerleşim türü (U: Kentsel, R: Kırsal)",
    "famsize": "Aile büyüklüğü (LE3: ≤3, GT3: >3)",
    "Pstatus": "Ebeveyn birliktelik durumu (T: Birlikte, A: Ayrı)",
    "Medu": "Anne eğitim düzeyi (0: Yok, 4: Yükseköğretim)",
    "Fedu": "Baba eğitim düzeyi (0: Yok, 4: Yükseköğretim)",
    "Mjob": "Anne mesleği (teacher, health, services, at_home, other)",
    "Fjob": "Baba mesleği",
    "reason": "Okul seçme nedeni (home, reputation, course, other)",
    "guardian": "Veli (mother, father, other)",
    "traveltime": "Okula ulaşım süresi (1: <15 dk, 4: >1 saat)",
    "studytime": "Haftalık ders çalışma süresi (1: <2 sa, 4: >10 sa)",
    "failures": "Önceki sınıf/ders tekrarı sayısı (0–3)",
    "schoolsup": "Ek okul desteği (yes/no)",
    "famsup": "Aile eğitim desteği (yes/no)",
    "paid": "Ücretli ek ders (yes/no)",
    "activities": "Ders dışı etkinlikler (yes/no)",
    "nursery": "Okul öncesi eğitim (yes/no)",
    "higher": "Yükseköğretim hedefi (yes/no)",
    "internet": "Evde internet erişimi (yes/no)",
    "romantic": "Romantik ilişki durumu (yes/no)",
    "famrel": "Aile içi ilişki kalitesi (1–5)",
    "freetime": "Boş zaman miktarı (1–5)",
    "goout": "Sosyal aktivite/dışarı çıkma sıklığı (1–5)",
    "Dalc": "Hafta içi alkol tüketimi (1–5)",
    "Walc": "Hafta sonu alkol tüketimi (1–5)",
    "health": "Sağlık durumu (1–5)",
    "absences": "Toplam devamsızlık günü",
}


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, sep=";")
    df["Basari_Durumu"] = np.where(
        df["G3"] >= 12, "Yeterli / Başarılı", "Destek Gerekli"
    )
    return df


def prepare_features_and_split(df: pd.DataFrame, test_size: float = 0.2):
    # G1, G2 ve G3 doğrudan dönem notları olduğu için hedef sızıntısını (target leakage)
    # önlemek amacıyla tahminleyici (predictor) listesinden çıkarılır.
    X = df.drop(columns=["G1", "G2", "G3", "Basari_Durumu"])
    y = df["Basari_Durumu"]
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    return X, y, num_cols, cat_cols, X_train, X_test, y_train, y_test


@st.cache_resource
def train_classification_pipeline(
    _X_train: pd.DataFrame,
    _y_train: pd.Series,
    num_cols: tuple,
    cat_cols: tuple,
    model_choice: str,
    n_neighbors: int,
    n_estimators: int,
    selected_cols: tuple | None = None,
):
    if selected_cols is not None:
        use_cols = list(selected_cols)
        X_tr = _X_train[use_cols]
        use_num = [c for c in num_cols if c in use_cols]
        use_cat = [c for c in cat_cols if c in use_cols]
    else:
        X_tr = _X_train
        use_num = list(num_cols)
        use_cat = list(cat_cols)

    transformers = []
    if use_num:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                use_num,
            )
        )
    if use_cat:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                use_cat,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers)

    if model_choice == "Random Forest":
        clf = RandomForestClassifier(
            n_estimators=n_estimators, random_state=42, max_depth=10
        )
    else:
        clf = KNeighborsClassifier(n_neighbors=n_neighbors)

    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
    pipeline.fit(X_tr, _y_train)
    return pipeline


@st.cache_data
def compute_training_importances(
    _X_train: pd.DataFrame, _y_train: pd.Series, num_cols: tuple, cat_cols: tuple
):
    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), list(num_cols)),
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(cat_cols)),
        ]
    )
    X_enc = preprocessor.fit_transform(_X_train)
    feature_names = preprocessor.get_feature_names_out()

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_enc, _y_train)

    imp_df = pd.DataFrame(
        {"Özellik (Encoded)": feature_names, "Önem Skoru": rf.feature_importances_}
    )
    imp_df["Orijinal Değişken"] = (
        imp_df["Özellik (Encoded)"]
        .str.replace("^num__", "", regex=True)
        .str.replace("^cat__", "", regex=True)
        .apply(lambda s: s.split("_")[0] if s.split("_")[0] in _X_train.columns else s)
    )
    grouped_imp = (
        imp_df.groupby("Orijinal Değişken", as_index=False)["Önem Skoru"]
        .sum()
        .sort_values("Önem Skoru", ascending=False)
        .reset_index(drop=True)
    )

    y_bin = (_y_train == "Yeterli / Başarılı").astype(int)
    corr_rows = []
    for col in num_cols:
        corr_val = _X_train[col].corr(y_bin)
        corr_rows.append(
            {
                "Sayısal Değişken": col,
                "Hedefle Korelasyon (r)": round(float(corr_val), 4),
                "Mutlak Etki |r|": round(abs(float(corr_val)), 4),
            }
        )
    corr_df = (
        pd.DataFrame(corr_rows)
        .sort_values("Mutlak Etki |r|", ascending=False)
        .reset_index(drop=True)
    )
    return grouped_imp, corr_df


df = load_data()
X, y, num_cols, cat_cols, X_train, X_test, y_train, y_test = prepare_features_and_split(df)

# Kenar çubuğu: Model seçimi ve canlı performans özeti
with st.sidebar:
    st.header("⚙️ Model Ayarları")
    model_choice = st.selectbox(
        "Sınıflandırma Algoritması",
        ["Random Forest", "k-Nearest Neighbors (kNN)"],
        index=0,
    )
    if model_choice == "Random Forest":
        n_estimators = st.slider("Ağaç Sayısı (n_estimators)", 50, 300, 200, step=50)
        n_neighbors = 7
    else:
        n_neighbors = st.slider("Komşu Sayısı (k)", 3, 21, 7, step=2)
        n_estimators = 200

    model = train_classification_pipeline(
        X_train,
        y_train,
        tuple(num_cols),
        tuple(cat_cols),
        model_choice,
        n_neighbors,
        n_estimators,
    )
    y_pred_test = model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred_test)
    test_err = 1.0 - test_acc

    st.divider()
    st.subheader("📊 Test Seti Performansı")
    st.metric("Doğruluk (Accuracy)", f"%{test_acc * 100:.2f}")
    st.metric("Hata Oranı (Error Rate)", f"%{test_err * 100:.2f}")
    st.caption(
        f"Eğitim: {len(X_train)} öğrenci (%80) | Test: {len(X_test)} öğrenci (%20)"
    )
    st.divider()
    st.caption(
        "Veri kaynağı: UCI ML Repository — Student Performance (Cortez & Silva, 2008)"
    )

st.title("📚 Öğrenci Gelişim ve Başarı Sınıflandırma Paneli")
st.caption(
    "Programlama ve Veri Bilimi Dönem Projesi • Erken Akademik Destek İhtiyacı Tahmini (UCI Student Performance)"
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1️⃣ Veri Özeti",
        "2️⃣ Veri Görselleştirme",
        "3️⃣ Ön İşleme",
        "4️⃣ Özellik Önemi",
        "5️⃣ Sınıflandırma Modeli",
        "6️⃣ Tahmin Yap",
    ]
)

# -------------------------------------------------------------------------
# TAB 1: DATA OVERVIEW
# -------------------------------------------------------------------------
with tab1:
    st.subheader("Problem Tanımı ve Neden Önemli?")
    st.markdown(
        f"""
        **Veri Seti:** UCI Machine Learning Repository — *Student Performance (`student-por.csv`)*  
        **Kaynak Bağlantısı:** [{UCI_URL}]({UCI_URL})

        **Problem ve Güncel Önemi:**  
        Eğitimde öğrencilerin akademik başarısızlık riskini dönem sonu sınavları gelmeden önce fark etmek,
        **öğretmenler, okul rehberlik servisleri ve aileler** için kritik öneme sahiptir. Erken uyarı sayesinde
        öğrenciye zamanında etüt, çalışma alışkanlığı rehberliği veya aile desteği sağlanabilir.

        **Veri Yapısı:**
        - **Her satır neyi temsil eder?** Bir lise öğrencisinin demografik profilini, aile yapısını, okul destek durumunu,
          devamsızlığını ve haftalık çalışma alışkanlıklarını temsil eder (**{df.shape[0]} öğrenci**).
        - **Hedef Değişken (Target):** `Basari_Durumu` — dönem sonu notu `G3 >= 12` ise **`Yeterli / Başarılı`**,
          `G3 < 12` ise **`Destek Gerekli`** olarak ikili sınıflandırma hedeflenir.
        - **Tahminleyici Değişkenler (Predictors):** {X.shape[1]} adet özellik ({len(num_cols)} sayısal, {len(cat_cols)} kategorik).
          *Not: `G1`, `G2` ve `G3` notları, erken tahmin yapabilmek ve hedef sızıntısını (target leakage) önlemek için
          tahminleyici olarak kullanılmamıştır.*
        """
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Toplam Satır (Öğrenci)", df.shape[0])
    c2.metric("Tahminleyici Özellik", X.shape[1])
    c3.metric("Sayısal / Kategorik", f"{len(num_cols)} / {len(cat_cols)}")
    c4.metric("Eksik Değer Sayısı", int(df.isna().sum().sum()))

    st.markdown("### Veri Önizlemesi (İlk 10 Satır)")
    st.dataframe(df.head(10), use_container_width=True)

    col_left, col_right = st.columns([1.3, 1])
    with col_left:
        st.markdown("### Sayısal Değişkenlerin Özet İstatistikleri (`describe()`)")
        st.dataframe(X[num_cols].describe().T.round(2), use_container_width=True)
    with col_right:
        st.markdown("### Hedef Sınıf Dağılımı (`Basari_Durumu`)")
        target_counts = y.value_counts()
        fig, ax = plt.subplots(figsize=(5, 3.6))
        colors = ["#2e8b57", "#d9534f"]
        target_counts.plot(kind="bar", ax=ax, color=colors, edgecolor="black")
        ax.set_title("Hedef Sınıf Dağılımı")
        ax.set_xlabel("Başarı Durumu")
        ax.set_ylabel("Öğrenci Sayısı")
        ax.tick_params(axis="x", rotation=0)
        for i, v in enumerate(target_counts.values):
            ax.text(i, v + 5, str(v), ha="center", fontweight="bold")
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            f"Sınıflar dengeli dağılmaktadır: {target_counts.iloc[0]} öğrenci Yeterli / Başarılı, "
            f"{target_counts.iloc[1]} öğrenci Destek Gerekli sınıfındadır."
        )

    with st.expander("📋 Tüm Tahminleyici Değişkenlerin Açıklamaları ve Veri Tipleri"):
        meta_df = pd.DataFrame(
            {
                "Değişken": X.columns,
                "Veri Tipi": [str(X[c].dtype) for c in X.columns],
                "Açıklama": [FEATURE_DESCRIPTIONS.get(c, c) for c in X.columns],
            }
        )
        st.dataframe(meta_df, hide_index=True, use_container_width=True)

# -------------------------------------------------------------------------
# TAB 2: DATA VISUALIZATION
# -------------------------------------------------------------------------
with tab2:
    st.subheader("Keşifsel Veri Görselleştirme (EDA)")
    st.write(
        "Her grafik, öğrenci profili ile başarı durumu arasındaki ilişkiyi incelemek için hazırlanmıştır. "
        "Değişkenleri seçerek farklı örüntüleri inceleyebilirsiniz."
    )

    # 1. Scatter plot
    st.markdown("#### 1. Saçılım Grafiği (Scatter Plot)")
    sc_col1, sc_col2 = st.columns(2)
    x_var = sc_col1.selectbox(
        "X Ekseni (Sayısal)", num_cols, index=num_cols.index("studytime")
    )
    y_var = sc_col2.selectbox(
        "Y Ekseni (Sayısal)", num_cols, index=num_cols.index("absences")
    )
    fig_col, exp_col = st.columns([2, 1])
    with fig_col:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.scatterplot(
            data=df,
            x=x_var,
            y=y_var,
            hue="Basari_Durumu",
            alpha=0.7,
            palette={"Yeterli / Başarılı": "#2e8b57", "Destek Gerekli": "#d9534f"},
            ax=ax,
        )
        ax.set_title(f"{NUMERIC_LABELS.get(x_var, x_var)} vs {NUMERIC_LABELS.get(y_var, y_var)}")
        ax.set_xlabel(NUMERIC_LABELS.get(x_var, x_var))
        ax.set_ylabel(NUMERIC_LABELS.get(y_var, y_var))
        ax.legend(title="Başarı Durumu")
        st.pyplot(fig)
        plt.close(fig)
    with exp_col:
        st.info(
            "**Grafik Yorumu:**\n\n"
            "Bu saçılım grafiği iki sayısal değişkenin birlikte nasıl dağıldığını ve hedef sınıfları nasıl ayırdığını gösterir. "
            "Örneğin çalışma süresi (`studytime`) düşük ve devamsızlığı (`absences`) yüksek bölgede 'Destek Gerekli' "
            "öğrencilerin daha yoğunlaştığı, yüksek çalışma süresinde ise başarılı öğrencilerin arttığı gözlenir. "
            "Aykırı yüksek devamsızlık değerleri sınıflandırma öncesinde ölçekleme veya gruplama ihtiyacına işaret eder."
        )

    st.divider()

    # 2. Histogram
    st.markdown("#### 2. Dağılım Grafiği (Histogram)")
    hist_var = st.selectbox(
        "Histogram Değişkeni", num_cols, index=num_cols.index("absences"), key="hist_sel"
    )
    fig_col, exp_col = st.columns([2, 1])
    with fig_col:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(
            data=df,
            x=hist_var,
            hue="Basari_Durumu",
            kde=True,
            bins=15,
            palette={"Yeterli / Başarılı": "#2e8b57", "Destek Gerekli": "#d9534f"},
            ax=ax,
        )
        ax.set_title(f"{NUMERIC_LABELS.get(hist_var, hist_var)} Dağılımı")
        ax.set_xlabel(NUMERIC_LABELS.get(hist_var, hist_var))
        ax.set_ylabel("Öğrenci Sayısı")
        st.pyplot(fig)
        plt.close(fig)
    with exp_col:
        st.info(
            "**Grafik Yorumu:**\n\n"
            "Histogram, seçilen sayısal değişkenin sınıflar arasındaki yoğunluk farkını ve çarpıklığını (skewness) gösterir. "
            "Örneğin devamsızlık (`absences`) sağa çarpık bir dağılıma sahiptir; öğrencilerin çoğu 0–5 gün aralığındayken "
            "az sayıda öğrencide 15 günün üzerinde yüksek devamsızlık görülür. Bu çarpıklık, ayrıklaştırma (binning) veya "
            "sağlam ölçekleme kararlarını doğrudan destekler."
        )

    st.divider()

    # 3. Box Plot
    st.markdown("#### 3. Kutu Grafiği (Box Plot — Sınıflara Göre Karşılaştırma)")
    box_var = st.selectbox(
        "Kutu Grafiği Değişkeni", num_cols, index=num_cols.index("failures"), key="box_sel"
    )
    fig_col, exp_col = st.columns([2, 1])
    with fig_col:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(
            data=df,
            x="Basari_Durumu",
            y=box_var,
            hue="Basari_Durumu",
            legend=False,
            palette={"Yeterli / Başarılı": "#2e8b57", "Destek Gerekli": "#d9534f"},
            ax=ax,
        )
        ax.set_title(f"Sınıflara Göre {NUMERIC_LABELS.get(box_var, box_var)} Karşılaştırması")
        ax.set_xlabel("Başarı Durumu")
        ax.set_ylabel(NUMERIC_LABELS.get(box_var, box_var))
        st.pyplot(fig)
        plt.close(fig)
    with exp_col:
        st.info(
            "**Grafik Yorumu:**\n\n"
            "Kutu grafiği iki sınıfın medyan, çeyrekler arası aralık (IQR) ve aykırı değerlerini karşılaştırır. "
            "Özellikle geçmiş ders tekrarı (`failures`) değişkeninde 'Destek Gerekli' grubunda 1 ve üzeri değerlerin "
            "belirgin biçimde yoğunlaştığı, başarılı grupta ise medyanın 0 olduğu görülür. Bu durum, `failures` "
            "özelliğinin model için çok güçlü bir ayırt edici olacağını gösterir."
        )

# -------------------------------------------------------------------------
# TAB 3: DATA PRE-PROCESSING
# -------------------------------------------------------------------------
with tab3:
    st.subheader("Veri Ön İşleme Teknikleri ve Veri Sızıntısı (Data Leakage) Kuralı")
    st.warning(
        "**Veri Sızıntısı Notu:** Bu sekmedeki dönüşümler veri setini tanımak ve teknikleri göstermek için "
        "sunulmuştur. **Sekme 5'teki model eğitiminde** ölçekleme (`StandardScaler`), eksik değer doldurma (`SimpleImputer`) "
        "ve kategorik kodlama (`OneHotEncoder`) yalnızca **eğitim seti (`X_train`)** üzerinde `scikit-learn Pipeline` "
        "içinde öğrenilir; test setine ve Sekme 6'daki kullanıcı girdilerine aynı dönüşüm uygulanır."
    )

    # 1. Missing value check
    st.markdown("### 1. Eksik Değer Analizi (Missing Value Check)")
    missing_total = int(df.isna().sum().sum())
    st.success(
        f"Veri setinde **toplam {missing_total} adet eksik değer** bulunmaktadır (tüm sütunlar eksiksizdir). "
        "Buna rağmen üretim ortamında veya yeni kullanıcı girdilerinde oluşabilecek eksik alanlara karşı "
        "model Pipeline'ına sayısal sütunlar için `SimpleImputer(strategy='median')` ve kategorik sütunlar için "
        "`SimpleImputer(strategy='most_frequent')` eklenmiştir."
    )

    # 2. Correlation analysis + heatmap
    st.markdown("### 2. Sayısal Değişkenler Korelasyon Analizi (Heatmap)")
    corr_col, corr_exp = st.columns([2, 1])
    with corr_col:
        corr_matrix = X[num_cols].corr()
        fig, ax = plt.subplots(figsize=(9, 6))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            linewidths=0.4,
            ax=ax,
        )
        ax.set_title("Sayısal Tahminleyici Değişkenler Korelasyon Matrisi")
        st.pyplot(fig)
        plt.close(fig)
    with corr_exp:
        st.info(
            "**Korelasyon Yorumu:**\n\n"
            "- En yüksek pozitif ilişki `Dalc` ve `Walc` (hafta içi ve hafta sonu alkol tüketimi, $r \\approx 0.62$) "
            "ile `Medu` ve `Fedu` (anne-baba eğitim düzeyi, $r \\approx 0.65$) arasındadır.\n"
            "- Özellikler arası aşırı yüksek korelasyon ($|r| > 0.85$) olmadığı için hiçbir sütun tamamen "
            "gereksiz (redundant) değildir; ancak kNN gibi mesafe tabanlı modellerde ölçek farkı önem taşır."
        )

    # 3. Discretization (Binning)
    st.markdown("### 3. Ayrıklaştırma (Discretization / Binning) — `absences` Örneği")
    st.write(
        "Devamsızlık (`absences`) 0 ile 32 gün arasında sağa çarpık bir dağılıma sahiptir. Okul rehberlik "
        "kurallarına uygun sabit eşiklerle (`0 gün`, `1-5 gün`, `6-15 gün`, `16+ gün`) gruplamak yorumlamayı kolaylaştırır. "
        "Sabit alan-bazlı eşikler eğitim/test sızıntısı oluşturmaz."
    )
    bin_before_col, bin_after_col = st.columns(2)
    with bin_before_col:
        st.markdown("**Öncesi (Sürekli Sayısal Özet)**")
        st.dataframe(df[["absences"]].describe().T.round(2), use_container_width=True)
    with bin_after_col:
        st.markdown("**Sonrası (Ayrıklaştırılmış Gruplar)**")
        binned = pd.cut(
            df["absences"],
            bins=[-1, 0, 5, 15, 100],
            labels=["0 gün", "1-5 gün", "6-15 gün", "16+ gün"],
        )
        st.dataframe(
            binned.value_counts().rename_axis("Devamsızlık Grubu").reset_index(name="Öğrenci Sayısı"),
            hide_index=True,
            use_container_width=True,
        )

    # 4. Encoding + Standardization Before/After + Scale Check
    st.markdown("### 4. Kategorik Kodlama (`OneHotEncoder`) & Ölçekleme (`StandardScaler`)")
    sample_raw = X[num_cols[:4] + ["school", "higher"]].head(5)
    sample_ct = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols[:4]),
            ("cat", OneHotEncoder(sparse_output=False), ["school", "higher"]),
        ]
    )
    sample_transformed = pd.DataFrame(
        sample_ct.fit_transform(X[num_cols[:4] + ["school", "higher"]]).round(2)[:5],
        columns=sample_ct.get_feature_names_out(),
    )
    b_col, a_col = st.columns(2)
    with b_col:
        st.markdown("**Öncesi (Ham Veri — İlk 5 Satır)**")
        st.dataframe(sample_raw, use_container_width=True)
    with a_col:
        st.markdown("**Sonrası (Standardize + One-Hot Encoded)**")
        st.dataframe(sample_transformed, use_container_width=True)

    st.markdown("### ⚖️ Ölçek Kontrolü (Scale Check) ve Normalizasyon Kararı")
    st.info(
        "**Ölçek Analizi:** Sayısal özelliklerin aralıkları birbirinden farklıdır (örneğin `absences` 0–32 aralığındayken "
        "`studytime` 1–4, `failures` 0–3 aralığındadır).  \n"
        "**Karar:** **k-Nearest Neighbors (kNN)** mesafe tabanlı bir algoritma olduğu için büyük aralıklı değişkenlerin "
        "(ör. `absences`, `age`) mesafe hesabını domine etmesini engellemek amacıyla **`StandardScaler` (Z-score standardizasyonu) "
        "zorunludur**. **Random Forest** ağaç tabanlı olduğu için ölçekten etkilenmez; ancak her iki algoritmayı aynı temiz "
        "`Pipeline` yapısı içinde tutarlı biçimde kıyaslayabilmek için eğitim setine fit edilmiş `StandardScaler` Pipeline içinde uygulanmıştır."
    )

# -------------------------------------------------------------------------
# TAB 4: FEATURE IMPORTANCE & SELECTION
# -------------------------------------------------------------------------
with tab4:
    st.subheader("Özellik Önemi ve Seçimi (Yalnızca Eğitim Seti Üzerinde)")
    st.write(
        "Veri sızıntısını önlemek için özellik önemi analizleri **yalnızca eğitim seti (`X_train`, `y_train`)** "
        "üzerinde hesaplanmıştır. Karma veri tiplerini (sayısal + kategorik) birlikte değerlendirebilmek için "
        "**Random Forest Özellik Önemi** ve sayısal değişkenler için **Hedefle Korelasyon Analizi** kullanılmıştır."
    )

    grouped_imp, corr_df = compute_training_importances(
        X_train, y_train, tuple(num_cols), tuple(cat_cols)
    )

    imp_left, imp_right = st.columns([1.4, 1])
    with imp_left:
        st.markdown("#### Random Forest Özellik Önemi (İlk 15 Değişken)")
        top15 = grouped_imp.head(15)
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(
            data=top15,
            x="Önem Skoru",
            y="Orijinal Değişken",
            hue="Orijinal Değişken",
            legend=False,
            palette="viridis",
            ax=ax,
        )
        ax.set_title("Eğitim Setinde En Önemli 15 Değişken (Random Forest)")
        ax.set_xlabel("Toplam Önem Skoru (Gini Importance)")
        ax.set_ylabel("Değişken")
        st.pyplot(fig)
        plt.close(fig)
    with imp_right:
        st.markdown("#### Sıralı Önem Tablosu")
        st.dataframe(grouped_imp, hide_index=True, use_container_width=True, height=380)

    st.markdown("#### Sayısal Değişkenlerin Hedefle Korelasyonu (Eğitim Seti)")
    st.dataframe(corr_df, hide_index=True, use_container_width=True)

    st.info(
        "**Sıralama Yorumu:**\n\n"
        "Eğitim seti analizinde **`failures` (geçmiş ders tekrarı)**, **`absences` (devamsızlık)**, **`studytime` (çalışma süresi)**, "
        "**`higher` (yükseköğretim hedefi)** ve **`school` / `Medu`** değişkenlerinin en yüksek katkıyı sağladığı görülür. "
        "Bu bulgu, Sekme 2'deki kutu ve saçılım grafiklerinde gözlediğimiz ayrışmayla tutarlıdır: geçmişte ders tekrarı olan, "
        "devamsızlığı yüksek ve çalışma süresi düşük öğrencilerin akademik destek ihtiyacı belirgin şekilde artmaktadır."
    )

    st.markdown("#### Opsiyonel Karşılaştırma: Tüm Özellikler vs En Önemli İlk `k` Özellik")
    top_k = st.slider("Seçilecek en önemli özellik sayısı (k)", 5, X.shape[1], 10)
    top_k_cols = tuple(grouped_imp["Orijinal Değişken"].head(top_k).tolist())
    model_topk = train_classification_pipeline(
        X_train,
        y_train,
        tuple(num_cols),
        tuple(cat_cols),
        model_choice,
        n_neighbors,
        n_estimators,
        selected_cols=top_k_cols,
    )
    acc_topk = accuracy_score(y_test, model_topk.predict(X_test[list(top_k_cols)]))
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Tüm Özellikler ({X.shape[1]}) Doğruluğu", f"%{test_acc * 100:.2f}")
    m2.metric(f"İlk {top_k} Özellik Doğruluğu", f"%{acc_topk * 100:.2f}")
    m3.metric("Fark", f"{(acc_topk - test_acc) * 100:+.2f} puan")

# -------------------------------------------------------------------------
# TAB 5: CLASSIFICATION MODEL
# -------------------------------------------------------------------------
with tab5:
    st.subheader(f"Sınıflandırma Modeli: {model_choice}")

    model_col, perf_col = st.columns([1.5, 1])
    with model_col:
        if model_choice == "Random Forest":
            st.markdown(
                """
                **Neden Random Forest?**
                - Hem sayısal hem kategorik (one-hot kodlanmış) verilerle doğrusal olmayan ilişkileri güçlü biçimde yakalar.
                - Tek bir karar ağacına göre aşırı öğrenmeye (overfitting) karşı daha dirençlidir.
                - Sekme 3'te belirtildiği gibi ağaç tabanlı olduğu için ölçek farklarından etkilenmez; yine de Pipeline
                  içinde temiz ön işleme adımlarıyla kullanılmıştır.
                """
            )
        else:
            st.markdown(
                """
                **Neden k-Nearest Neighbors (kNN)?**
                - Benzer çalışma alışkanlığına ve geçmişe sahip `k` komşu öğrenciye bakarak sezgisel sınıflandırma yapar.
                - Mesafe tabanlı olduğu için Sekme 3'teki ölçek kontrolüne uygun olarak `StandardScaler` yalnızca
                  eğitim setine fit edilmiş ve test setine uygulanmıştır.
                """
            )

        st.markdown("#### Test Seti Karmaşıklık Matrisi (Confusion Matrix)")
        cm = confusion_matrix(y_test, y_pred_test, labels=model.classes_)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
        disp.plot(cmap="Blues", ax=ax, colorbar=False)
        ax.set_title(f"{model_choice} — Test Seti Karmaşıklık Matrisi")
        st.pyplot(fig)
        plt.close(fig)

    with perf_col:
        st.markdown("#### Model Performansı (Test Seti)")
        st.metric("Doğruluk (Accuracy)", f"%{test_acc * 100:.2f}")
        st.metric("Hata Oranı (Error Rate)", f"%{test_err * 100:.2f}")
        st.success(
            "**Veri Sızıntısı Kontrolü:**\n\n"
            "`train_test_split(..., test_size=0.2, random_state=42, stratify=y)` sonrasında "
            "`SimpleImputer`, `StandardScaler` ve `OneHotEncoder` yalnızca `X_train` üzerinde `fit` edilmiştir."
        )
        with st.expander("Kullanılan Scikit-Learn Pipeline Yapısı"):
            st.code(
                """Pipeline([
    ("preprocessor", ColumnTransformer([
        ("num", Pipeline([SimpleImputer("median"), StandardScaler()]), num_cols),
        ("cat", Pipeline([SimpleImputer("most_frequent"), OneHotEncoder(handle_unknown="ignore")]), cat_cols),
    ])),
    ("classifier", clf)
])""",
                language="python",
            )

# -------------------------------------------------------------------------
# TAB 6: MAKE A PREDICTION
# -------------------------------------------------------------------------
with tab6:
    st.subheader("Yeni Öğrenci Profili İçin Başarı Durumu Tahmini")
    st.write(
        "Aşağıdaki formu doldurarak bir öğrencinin dönem sonu akademik destek ihtiyacını tahmin edebilirsiniz. "
        "Girdiğiniz değerler, Sekme 5'teki modelin aynı `Pipeline` ön işleme adımlarından geçirilerek tahmin edilir."
    )

    form_col, result_col = st.columns([1.6, 1])

    with form_col:
        with st.form("prediction_form"):
            c_a, c_b = st.columns(2)
            with c_a:
                studytime = st.slider("Haftalık çalışma süresi (1: <2 sa, 4: >10 sa)", 1, 4, 2)
                failures = st.slider("Geçmiş ders tekrarı sayısı", 0, 3, 0)
                absences = st.number_input("Devamsızlık (gün)", min_value=0, max_value=75, value=2)
                age = st.number_input("Yaş", min_value=15, max_value=22, value=16)
                Medu = st.slider("Anne eğitim düzeyi (0-4)", 0, 4, 2)
                Fedu = st.slider("Baba eğitim düzeyi (0-4)", 0, 4, 2)
            with c_b:
                higher = st.selectbox("Yükseköğretim hedefi", ["yes", "no"], index=0)
                school = st.selectbox("Okul", ["GP", "MS"], index=0)
                schoolsup = st.selectbox("Ek okul desteği", ["no", "yes"], index=0)
                famsup = st.selectbox("Aile eğitim desteği", ["yes", "no"], index=0)
                internet = st.selectbox("Evde internet erişimi", ["yes", "no"], index=0)
                goout = st.slider("Arkadaşlarla dışarı çıkma (1-5)", 1, 5, 3)

            submitted = st.form_submit_button("🔮 Başarı Durumunu Tahmin Et", use_container_width=True)

    with result_col:
        st.markdown("#### Aktif Model Güvenilirliği")
        st.metric("Kullanılan Model", model_choice)
        st.metric("Test Doğruluğu (Accuracy)", f"%{test_acc * 100:.2f}")
        st.metric("Test Hata Oranı (Error Rate)", f"%{test_err * 100:.2f}")

        if submitted:
            # Formda yer almayan yardımcı sütunlar eğitim setinin mod/medyan değerleriyle doldurulur
            input_row = {}
            for col in X.columns:
                if col in num_cols:
                    input_row[col] = float(X_train[col].median())
                else:
                    input_row[col] = str(X_train[col].mode()[0])

            input_row.update(
                {
                    "studytime": studytime,
                    "failures": failures,
                    "absences": absences,
                    "age": age,
                    "Medu": Medu,
                    "Fedu": Fedu,
                    "higher": higher,
                    "school": school,
                    "schoolsup": schoolsup,
                    "famsup": famsup,
                    "internet": internet,
                    "goout": goout,
                }
            )
            input_df = pd.DataFrame([input_row])[X.columns]
            pred_label = model.predict(input_df)[0]
            pred_proba = model.predict_proba(input_df)[0]
            proba_map = dict(zip(model.classes_, pred_proba))

            st.divider()
            st.markdown("#### Tahmin Sonucu")
            if pred_label == "Yeterli / Başarılı":
                st.success(f"**Tahmin:** {pred_label}")
            else:
                st.error(f"**Tahmin:** {pred_label}")

            st.write("**Sınıf Olasılıkları:**")
            for cls_name, prob in proba_map.items():
                st.progress(float(prob), text=f"{cls_name}: %{prob * 100:.1f}")
        else:
            st.info("Sol taraftaki formu doldurup **Tahmin Et** butonuna tıklayın.")
