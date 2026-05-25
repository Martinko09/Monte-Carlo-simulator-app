# Monte Carlo Simulator App

An app that takes in your personal input settings (like win rate, risk to reward ratio, risk per trade, etc.) and using Monte Carlo simulation gives you detailed statistics of your trading strategy.

## Overview

This application helps traders and investors analyze the potential outcomes of their trading strategies using Monte Carlo simulation. By inputting your strategy parameters, you can visualize the range of possible results and make more informed decisions about your trading approach.

## Features

- **Custom Strategy Input**: Enter your trading parameters including:
  - Win rate
  - Risk to reward ratio
  - Risk per trade
  - Starting capital
  - Number of trades to simulate
  
- **Monte Carlo Simulation**: Runs multiple simulations to generate a distribution of possible outcomes

- **Detailed Statistics**: Provides comprehensive analysis including:
  - Expected value
  - Profit/loss ranges
  - Probability of ruin
  - Drawdown analysis
  - Other key performance metrics

- **Visual Results**: Easy-to-understand charts and graphs of simulation results

## Requirements

- Python 3.7+
- Dependencies (see `requirements.txt` for full list)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/Martinko09/Monte-Carlo-simulator-app.git
cd Monte-Carlo-simulator-app
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the application:
```bash
python app.py
```

Follow the prompts to enter your trading strategy parameters, and the simulator will generate detailed statistics and visualizations of your strategy's potential outcomes.

## How It Works

The Monte Carlo simulator works by:

1. Taking your input parameters (win rate, risk/reward ratio, etc.)
2. Running thousands of simulations with randomized trade outcomes
3. Calculating the results for each simulation
4. Aggregating and analyzing the results to show you the range of possible outcomes
5. Displaying statistics and visualizations to help you understand your strategy's risk/reward profile

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is open source and available under the MIT License.

## Disclaimer

This tool is for educational and analysis purposes only. It should not be considered as financial advice. Trading involves substantial risk of loss. Past performance does not guarantee future results.
