import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def clean_data(data: pd.DataFrame) -> pd.DataFrame:
  """
  Очищення даних від пропущених значень.
  """

  return data.dropna().copy()

def normalize_data(data: pd.DataFrame) -> pd.DataFrame:
  """
  Нормалізація даних у діапазон [0, 1].
  """

  if data.empty:
    raise ValueError("Не можна нормалізувати порожній DataFrame")

  if not all(
    pd.api.types.is_numeric_dtype(dtype)
    for dtype in data.dtypes
  ):
    raise TypeError(
      "Усі стовпці повинні мати числові дані"
    )

  scaler = MinMaxScaler()
  normalized = scaler.fit_transform(data)

  return pd.DataFrame(
    normalized,
    index=data.index,
    columns=data.columns
  )

def get_descriptive_statistics(
    data: pd.DataFrame
) -> pd.DataFrame:
  """
  Обчислення описової статистики для датафрейму.
  """

  return data.describe().copy()