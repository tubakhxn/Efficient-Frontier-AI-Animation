## dev/creator = tubakhxn

# Efficient Frontier AI Animation

This project visualizes the Efficient Frontier of a portfolio of stocks using real historical data and AI-powered predictions. It generates a smooth, animated plot of thousands of random portfolios, showing their risk, return, and Sharpe ratio, and highlights the optimal portfolios.

## What is this project about?
- **Efficient Frontier**: The set of optimal portfolios offering the highest expected return for a given level of risk, or the lowest risk for a given return.
- **AI-powered**: Uses a machine learning model (Random Forest or Linear Regression) to predict next-day returns for each stock, making the simulation more dynamic and realistic.
- **Animation**: The efficient frontier and portfolio cloud are animated over a rolling time window, showing how the optimal portfolios evolve over time.
- **Visualization**: Uses matplotlib for a native Python window, with color mapping for Sharpe ratio and clear labeling of key points (MVP, Tangency, Optimal Expected).

## How does it work?
1. **Fetches real stock data** using yfinance for 5-8 major stocks.
2. **Computes daily returns and covariance matrix**.
3. **Trains an AI model** to predict next-day returns for each stock.
4. **Simulates thousands of random portfolios** (Monte Carlo simulation), calculating their expected return, volatility, and Sharpe ratio (all annualized).
5. **Draws the efficient frontier** (the best portfolios for each risk level) and animates the results over time.
6. **Displays an interactive, animated plot** in a native Python window.

## Relevant Wikipedia links
- [Efficient Frontier](https://en.wikipedia.org/wiki/Efficient_frontier)
- [Modern Portfolio Theory](https://en.wikipedia.org/wiki/Modern_portfolio_theory)
- [Sharpe Ratio](https://en.wikipedia.org/wiki/Sharpe_ratio)
- [Monte Carlo Method](https://en.wikipedia.org/wiki/Monte_Carlo_method)
- [Random Forest](https://en.wikipedia.org/wiki/Random_forest)
- [Linear Regression](https://en.wikipedia.org/wiki/Linear_regression)

---

No emojis are used in this README as requested.
