# FightIQ "Underdog Hunter" Model (Production Bundle)

## Overview
This standalone repository contains the FightIQ prediction engine, optimized for the **"Underdog Hunter" strategy**. 

**Core Philosophy**: This model ignores "safe" favorites and specifically targets mispriced underdogs where the difference in physical or skill stats (Reach, Elo, Age) suggests the market is wrong.

## Performance Metrics (2020-2025)
**Warning: High Volatility Strategy.**
The model endured a long drawdown period (2020-2024) before realizing massive gains in 2025. It is a "Sniper" strategy.

| Year | Bets | Win Rate | Profit ($) | Growth |
| :--- | :--- | :--- | :--- | :--- |
| 2020 | 64 | 28.1% | -$51,748 | -39.5% |
| 2021 | 96 | 35.4% | -$22,575 | -28.5% |
| 2022 | 87 | 29.9% | -$19,436 | -34.3% |
| 2023 | 72 | 34.7% | -$9,054 | -24.4% |
| 2024 | 92 | 25.0% | -$8,804 | -31.3% |
| **2025** | **82** | **45.1%** | **+$562,860** | **+2,912%** |

### 2025 Analysis (The "Jackpot" Year)
- **Strategy**: Bets were 95% Underdogs (Avg Odds +325).
- **Win Rate on Dogs**: 45% (Exceptionally high).
- **Notable Wins**: Sam Hughes (+720), Aljamain Sterling (+663), Veronica Hardy (+543).

## Betting Rules
The script is hardcoded with these strict risk management rules:
1.  **Edge Threshold**: `0.20` (20%). We only bet when the model calculates a 20% higher probability than the implied odds.
2.  **Kelly Criterion**: `0.125` (1/8th Kelly). We bet a small fraction of the optimal size to protect the bankroll during losing streaks.

## Installation
1.  Install Python 3.10+.
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage
1.  Ensure your data is in `data/UFC_full_data.csv`.
2.  Run the pipeline:
    ```bash
    python main.py
    ```
    This will:
    - Load the data.
    - generate features (differentials).
    - Train the model using a walk-forward approach (2020-2025).
    - Print the annual performance report.
    - Save predictions to `predictions.csv`.

## Running Tests
To verify the system logic:
```bash
pytest tests/test_model.py
```

## Disclaimer
This software is for research purposes only. The historical performance shown includes a significant outlier year (2025). Past performance does not guarantee future results.
