import yfinance as yf
import pandas as pd
from dataclasses import dataclass
from typing import Iterator

@dataclass(frozen=True)
class PricePoint:
  """
  Одно точка фінансового часового ряду.
  """
  asset: str
  date: pd.Timestamp
  close: float

def load_financial_data(
  ticker: str = "AAPL",
  period: str = "2y",
  interval: str = "1d"
) -> pd.DataFrame:
  """
  Завантажує фінансові дані через yfinance.
  """

  data = yf.download(
    ticker,
    period=period,
    interval=interval,
    auto_adjust=True,
    progress=False
  )

  if data.empty:
    raise ValueError(
      f"Не вдалось завантажити дані для {ticker}"
    )

  if isinstance(data.columns, pd.MultiIndex):
    data = data.copy()
    data.columns = data.columns.get_level_values(0)

  return data.copy()

def download_market_data(
  start: str = "2015-01-01",
  end: str = "2025-04-13"
) -> pd.DataFrame:
  """
  Завантажує дані декількох фінансових інструментів.
  """

  tickers = {
    "IBM": "IBM",
    "S&P500": "^GSPC",
    "Dow30": "^DJI",
    "Gold": "GC=F",
    "CrudeOil": "CL=F"
  }

  series = {}

  for name, ticker in tickers.items():
    raw = yf.download(
      ticker,
      start=start,
      end=end,
      progress=False,
      auto_adjust=True
    )

    if raw.empty:
      continue

    close = raw["Close"]

    if isinstance(close, pd.DataFrame):
      close = close.iloc[:, 0]

    series[name] = close

  if not series:
    raise ValueError("Не вдалось завантажити дані")

  return pd.DataFrame(series)

def iter_market_data(
  start: str = "2015-01-01",
  end: str = "2025-04-13"
) -> Iterator[PricePoint]:
    """
    Генератор фінансових даних.
    """

    tickers = {
      "IBM": "IBM",
      "S&P500": "^GSPC",
      "Dow30": "^DJI",
      "Gold": "GC=F",
      "CrudeOil": "CL=F"
    }

    for name, ticker in tickers.items():
      raw = yf.download(
        ticker,
        start=start,
        end=end,
        progress=False,
        auto_adjust=True
      )

      if raw.empty:
        continue

      close = raw["Close"]

      if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

      for date, price in close.dropna().items():
        yield PricePoint(
          asset=name,
          date=date,
          close=float(price)
        )