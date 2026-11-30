import streamlit as st
import matplotlib.pyplot as plt
from main import run_analysis

st.set_page_config(
  page_title="Financial Analysis",
  layout="wide"
)

st.title("Аналіз фінансових часових рядів")

st.write(
  "Завантаження, очищення, нормалізація "
  "та аналіз фінансових даних."
)

# Введення параметрів
ticker = st.text_input(
  "Введіть біржовий символ:",
  value="AAPL"
)

period = st.selectbox(
  "Період завантаження:",
  options=["1y", "2y", "5y", "10y"],
  index=1
)

if st.button("Завантажити та проаналізувати дані"):
  with st.spinner("Завантаження та обробка даних..."):
    try:
        result = run_analysis(
          ticker=ticker,
          period=period
        )

        st.success("Дані успішно завантажені!")

        tab1, tab2, tab3, tab4, tab5 = st.tabs([
          "Початкові дані",
          "Очищені дані",
          "Нормалізовані дані",
          "Статистика",
          "Датасети"
        ])

        # Початкові дані
        with tab1:
          st.subheader("Початкові дані")

          st.dataframe(
            result["raw_data"],
            use_container_width=True
          )

          st.write(
            "Кількість рядків:",
            len(result["raw_data"])
          )

        # Очищені дані
        with tab2:
          st.subheader("Очищені дані")

          st.dataframe(
            result["cleaned_data"],
            use_container_width=True
          )

          st.write(
            "Кількість рядків після очищення:",
            len(result["cleaned_data"])
          )

        # Нормалізовані дані
        with tab3:
          st.subheader("Нормалізовані дані")

          st.dataframe(
            result["normalized_data"],
            use_container_width=True
          )

        # Описова статистика
        with tab4:
          st.subheader("Описова статистика")

          st.dataframe(
            result["statistics"],
            use_container_width=True
          )

        # Підготовлені датасети
        with tab5:
          st.subheader("Одновимірний датасет")

          X_uni, y_uni = result["univariate"]

          st.write("X shape:", X_uni.shape)
          st.write("y shape:", y_uni.shape)

          st.subheader("Багатовимірний датасет")

          X_multi, y_multi = result["multivariate"]

          st.write("X shape:", X_multi.shape)
          st.write("y shape:", y_multi.shape)

        # Візуалізація
        st.divider()

        st.subheader("Графік фінансового часового ряду")

        fig, ax = plt.subplots(figsize=(12, 5))

        ax.plot(
          result["cleaned_data"].index,
          result["cleaned_data"]["Close"],
          label=ticker
        )

        ax.set_title(f"{ticker} - Closing Price")
        ax.set_xlabel("Date")
        ax.set_ylabel("Price")
        ax.legend()
        ax.grid(True)

        st.pyplot(fig)

        plt.close(fig)

    except Exception as error:
      st.error(
        f"Помилка під час обробки даних: {error}"
      )