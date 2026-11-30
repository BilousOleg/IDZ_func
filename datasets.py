import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Iterator, Iterable
from itertools import islice
from data_loader import PricePoint

@dataclass(frozen=True)
class DatasetConfig:
  """
  Незмінна конфігурація датасету.
  """
  window_size: int
  forecast_horizon: int
  target_column: str

@dataclass(frozen=True)
class ReturnPoint:
  """
  Одна точка логарифмічної дохідності.
  """
  asset: str
  date: pd.Timestamp
  log_return: float

def create_univariate_dataset(
  series,
  window_size: int = 10,
  forecast_horizon: int = 1
) -> tuple[np.ndarray, np.ndarray]:
  """
  Створення одновимірного набору даних.
  """

  if window_size <= 0 or forecast_horizon <= 0:
    raise ValueError("Розміри вікна повинні бути додатними")

  values = np.asarray(series, dtype=float).reshape(-1)
  total = len(values) - window_size - forecast_horizon + 1

  windows = (
    values[i:i + window_size]
    for i in range(max(0, total))
  )

  targets = (
    values[i + window_size: i + window_size + forecast_horizon]
    for i in range(max(0, total))
  )

  X = np.array(list(windows)).reshape(max(0, total), window_size)
  y = np.array(list(targets)).reshape(max(0, total), forecast_horizon)

  return X, y

def create_multivariate_dataset(
  data: pd.DataFrame,
  target_column: str,
  window_size: int = 10,
  forecast_horizon: int = 1
) -> tuple[np.ndarray, np.ndarray]:
  """
  Створення багатовимірного набору даних.
  """

  if window_size <= 0 or forecast_horizon <= 0:
    raise ValueError("Розміри вікна повинні бути додатними")

  if target_column not in data.columns:
    raise ValueError(
      f"Стовпець {target_column} відсутній у DataFrame"
    )

  values = data.to_numpy(dtype=float, copy=True)
  target_idx = data.columns.get_loc(target_column)
  target = values[:, target_idx]
  total = len(data) - window_size - forecast_horizon + 1

  X = np.array([
    values[i:i + window_size]
    for i in range(max(0, total))
  ]).reshape(
    max(0, total),
    window_size,
    data.shape[1]
  )

  y = np.array([
    target[i + window_size: i + window_size + forecast_horizon]
    for i in range(max(0, total))
  ]).reshape(
    max(0, total),
    forecast_horizon
  )

  return X, y

def iter_log_returns(
  points: Iterable[PricePoint]
) -> Iterator[ReturnPoint]:
  """
  Лінива генерація логарифмічної дохідності.
  """

  last_close: dict[str, float] = {}

  for point in points:
    previous = last_close.get(point.asset)

    if previous is not None and previous > 0 and point.close > 0:
      log_return = float(
        np.log(point.close / previous)
      )

      yield ReturnPoint(
        asset=point.asset,
        date=point.date,
        log_return=log_return
      )

    last_close[point.asset] = point.close

def returns_to_dataframe(
  returns: Iterable[ReturnPoint]
) -> pd.DataFrame:
  """
  Перетворює потік ReturnPoint у DataFrame.
  """

  records = [
    {
      "Date": point.date,
      "Asset": point.asset,
      "LogReturn": point.log_return
    }
    for point in returns
  ]

  data = pd.DataFrame(records)

  if data.empty:
    return pd.DataFrame()

  return (
    data.pivot(
      index="Date",
      columns="Asset",
      values="LogReturn"
    )
    .sort_index()
  )