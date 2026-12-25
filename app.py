import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import date

st.set_page_config(
    page_title="Öğrenci Gelişim Paneli",
    page_icon="📚",
    layout="wide",
)

# DEMO verileri: Gerçek öğrenci bilgisi değildir.
grades = pd.DataFrame({
    "Ders": ["Matematik", "Türkçe", "İngilizce", "Fen Bilimleri", "Sosyal Bilgiler"],
    "Önceki sınav": [62, 78, 74, 68, 81],
    "Son sınav": [70, 82, 86, 72, 84],
    "Hedef": [80, 85, 90, 80, 85],
})

homework = pd.DataFrame({
    "Gün": ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"],
    "Verilen ödev": [4, 3, 4, 2, 3, 2, 1],
    "Tamamlanan ödev": [4, 2, 3, 2, 2, 2, 1],
})

reading = pd.DataFrame({
    "Hafta": ["1. hafta", "2. hafta", "3. hafta", "4. hafta"],
    "Okunan sayfa": [18, 24, 27, 32],
    "İngilizce kelime": [8, 10, 12, 14],
})

st.title("📚 Öğrenci Gelişim Paneli")
st.caption("ÖRNEK DEMO • Veriler temsildir; gerçek bir öğrenciye ait değildir.")
st.info("Bu panel, aileyle haftalık gelişimi konuşmak için örnek bir tasarımdır. Verileri gerçek öğrenci bilgileriyle kullanmadan önce aile onayı alın ve erişimi sınırlayın.")

with st.sidebar:
    st.header("Rapor bilgileri")
    student_label = st.text_input("Öğrenci etiketi", "Örnek Öğrenci")
    report_date = st.date_input("Rapor tarihi", value=date.today())
    st.selectbox("Rapor dönemi", ["Bu hafta", "Son 2 hafta", "Aylık özet"])
    st.divider()
    st.caption("Demo sürümünde bilgiler uygulama içinde saklanmaz. Gerçek kullanım için güvenli veri saklama ve erişim ayarları ayrıca kurulmalıdır.")

st.subheader(f"Haftalık özet — {student_label}")
c1, c2, c3, c4 = st.columns(4)
completion = round(homework["Tamamlanan ödev"].sum() / homework["Verilen ödev"].sum() * 100)
avg_prev = round(grades["Önceki sınav"].mean())
avg_current = round(grades["Son sınav"].mean())
pages = int(reading["Okunan sayfa"].iloc[-1])

c1.metric("Ödev tamamlama", f"%{completion}", "Bu haftanın örnek verisi")
c2.metric("Sınav notu ortalaması", f"{avg_current}/100", f"{avg_current-avg_prev:+} puan")
c3.metric("Kitap okuma", f"{pages} sayfa", "Son hafta")
c4.metric("İngilizce kelime", f"{reading['İngilizce kelime'].iloc[-1]} kelime", "Son hafta")

st.divider()
tab1, tab2, tab3, tab4 = st.tabs(["📈 Akademik durum", "✅ Ödev takibi", "📖 Okuma ve İngilizce", "📝 Haftalık değerlendirme"])

with tab1:
    st.subheader("Derslere göre sınav gelişimi")
    grade_long = grades.melt(
        id_vars="Ders",
        value_vars=["Önceki sınav", "Son sınav", "Hedef"],
        var_name="Dönem",
        value_name="Not",
    )
    fig = px.bar(
        grade_long, x="Ders", y="Not", color="Dönem", barmode="group",
        range_y=[0, 100], text_auto=True,
        title="Ders bazında notlar ve hedefler",
    )
    fig.update_layout(legend_title_text="", xaxis_title="", yaxis_title="Not (100 üzerinden)")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(grades, hide_index=True, use_container_width=True)
    st.caption("Not değişimleri tek başına kesin bir başarı ölçüsü değildir; sınavın zorluğu ve işlenen konularla birlikte değerlendirilmelidir.")

with tab2:
    st.subheader("Günlük ödev tamamlama")
    homework["Tamamlanma oranı (%)"] = (
        homework["Tamamlanan ödev"] / homework["Verilen ödev"] * 100
    ).round().astype(int)
    fig = px.bar(
        homework, x="Gün", y="Tamamlanma oranı (%)",
        range_y=[0, 100], text="Tamamlanma oranı (%)",
        title="Günlere göre ödev tamamlama oranı",
    )
    fig.update_layout(xaxis_title="", yaxis_title="Tamamlanma (%)")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(homework, hide_index=True, use_container_width=True)

with tab3:
    st.subheader("Okuma ve İngilizce alışkanlığı")
    left, right = st.columns(2)
    with left:
        fig = px.line(reading, x="Hafta", y="Okunan sayfa", markers=True, text="Okunan sayfa",
                      title="Haftalık okunan sayfa")
        fig.update_layout(xaxis_title="", yaxis_title="Sayfa")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.bar(reading, x="Hafta", y="İngilizce kelime", text="İngilizce kelime",
                     title="Haftalık çalışılan İngilizce kelime")
        fig.update_layout(xaxis_title="", yaxis_title="Kelime sayısı")
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(reading, hide_index=True, use_container_width=True)

with tab4:
    st.subheader("Haftalık değerlendirme")
    st.write("Aşağıdaki alanları görüşme öncesinde doldurabilir, aileyle paylaşacağın kısa özeti oluşturabilirsin.")
    strengths = st.text_area("Bu hafta iyi gidenler", "Örnek: İngilizce ödevlerini düzenli tamamladı.")
    needs = st.text_area("Destek gereken alanlar", "Örnek: Matematikte problem sorularında ek tekrar gerekiyor.")
    next_goals = st.text_area("Gelecek haftanın hedefleri", "Örnek: 3 problem seti, her gün 10 dakika kitap okuma.")
    family_note = st.text_area("Veliye kısa not", "Örnek: Ödev takibini sürdürüp hafta sonunda tekrar değerlendireceğiz.")
    report_text = f"""ÖĞRENCİ GELİŞİM ÖZETİ
Rapor tarihi: {report_date.strftime('%d.%m.%Y')}
Öğrenci etiketi: {student_label}

ÖDEV TAMAMLAMA: %{completion}
SINAV NOTU ORTALAMASI: {avg_current}/100 (önceki ortalama: {avg_prev}/100)
SON HAFTA OKUNAN SAYFA: {pages}
SON HAFTA ÇALIŞILAN İNGİLİZCE KELİME: {reading['İngilizce kelime'].iloc[-1]}

BU HAFTA İYİ GİDENLER
{strengths}

DESTEK GEREKEN ALANLAR
{needs}

GELECEK HAFTANIN HEDEFLERİ
{next_goals}

VELİYE KISA NOT
{family_note}
"""
    st.download_button(
        "📄 Haftalık özeti .txt olarak indir",
        data=report_text,
        file_name="haftalik_ogrenci_gelisim_ozeti.txt",
        mime="text/plain",
    )

st.divider()
st.caption("Hazırlık notu: Örnek verileri aileye gösterirken bunların demo olduğunu açıkça belirt. Çocuğun adı, okul bilgisi ve notları gibi kişisel verileri herkese açık bağlantılara koyma.")
