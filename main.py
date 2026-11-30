from data_loader import load_financial_data
from transformations import (
  clean_data,
  normalize_data,
  get_descriptive_statistics
)
from datasets import (
  create_univariate_dataset,
  create_multivariate_dataset,
  DatasetConfig
)

def run_analysis(
  ticker: str = "AAPL",
  period: str = "2y"
) -> dict:
    """
    Основний pipeline фінансового аналізу.
    """

    # 1. Завантаження даних
    raw_data = load_financial_data(
        ticker=ticker,
        period=period
    )

    # 2. Очищення
    cleaned_data = clean_data(raw_data)

    # 3. Нормалізація
    normalized_data = normalize_data(cleaned_data)

    # 4. Описова статистика
    statistics = get_descriptive_statistics(cleaned_data)

    # 5. Конфігурація датасета
    config = DatasetConfig(
      window_size=10,
      forecast_horizon=1,
      target_column="Close"
    )

    # 6. Одновимірний датасет
    X_uni, y_uni = create_univariate_dataset(
      cleaned_data[config.target_column],
      window_size=config.window_size,
      forecast_horizon=config.forecast_horizon
    )

    # 7. Багатовимірний датасет
    X_multi, y_multi = create_multivariate_dataset(
      cleaned_data,
      target_column=config.target_column,
      window_size=config.window_size,
      forecast_horizon=config.forecast_horizon
    )

    return {
      "raw_data": raw_data,
      "cleaned_data": cleaned_data,
      "normalized_data": normalized_data,
      "statistics": statistics,
      "univariate": (X_uni, y_uni),
      "multivariate": (X_multi, y_multi)
    }

if __name__ == "__main__":
  result = run_analysis("AAPL")

  print("\nВихідні дані:")
  print(result["raw_data"].head())

  print("\nОчищені дані:")
  print(result["cleaned_data"].head())

  print("\nНормалізовані дані:")
  print(result["normalized_data"].head())

  print("\nОписова статистика:")
  print(result["statistics"])

  X_uni, y_uni = result["univariate"]

  print("\nОдновимірний датасет:")
  print("X shape:", X_uni.shape)
  print("y shape:", y_uni.shape)

  X_multi, y_multi = result["multivariate"]

  print("\nБагатовимірний датасет:")
  print("X shape:", X_multi.shape)
  print("y shape:", y_multi.shape)
