# Efficient Frontier Animation with AI Prediction
# This script visualizes an animated efficient frontier using real stock data and AI-predicted returns.
# Requirements: numpy, pandas, plotly, yfinance, scikit-learn
# The script will auto-install missing dependencies.

import sys
import subprocess
import importlib

def install_and_import(package):
    try:
        importlib.import_module(package)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
    finally:
        globals()[package] = importlib.import_module(package)

for pkg in ["numpy", "pandas", "plotly", "yfinance", "sklearn"]:
    install_and_import(pkg)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.cm as cm
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime, timedelta

# --- PARAMETERS ---

# --- FAST PREVIEW SETTINGS ---
STOCKS = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "JPM"]
START_DATE = (datetime.now() - timedelta(days=3*365)).strftime("%Y-%m-%d")
END_DATE = datetime.now().strftime("%Y-%m-%d")
WINDOW = 30  # rolling window size for animation
N_PORTFOLIOS = 3000  # Denser cloud for better visualization
AI_MODEL = "rf"  # 'lr' for LinearRegression, 'rf' for RandomForest
MAX_FRAMES = 10  # FAST PREVIEW: limit number of animation frames

# --- FETCH DATA ---
def fetch_data(tickers, start, end):
    data = yf.download(tickers, start=start, end=end)
    # Handle both single and multi-index columns
    if isinstance(data.columns, pd.MultiIndex):
        if 'Adj Close' in data.columns.get_level_values(0):
            data = data['Adj Close']
        elif 'Close' in data.columns.get_level_values(0):
            data = data['Close']
        else:
            raise ValueError("No 'Adj Close' or 'Close' in yfinance data columns.")
    elif 'Adj Close' in data.columns:
        data = data['Adj Close']
    elif 'Close' in data.columns:
        data = data['Close']
    else:
        raise ValueError("No 'Adj Close' or 'Close' in yfinance data columns.")
    data = data.dropna()
    return data

def compute_returns(data):
    return data.pct_change().dropna()

def simulate_portfolios(returns, mean_returns, cov_matrix, n_portfolios=5000, risk_free_rate=0.0):
    results = np.zeros((3, n_portfolios))
    weights_record = []
    num_assets = len(mean_returns)
    for i in range(n_portfolios):
        weights = np.random.dirichlet(np.ones(num_assets), size=1)[0]
        # Annualize returns and volatility
        portfolio_return = np.sum(mean_returns * weights) * 252
        portfolio_std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(252)
        sharpe = (portfolio_return - risk_free_rate) / (portfolio_std + 1e-8)
        results[0,i] = portfolio_std
        results[1,i] = portfolio_return
        results[2,i] = sharpe
        weights_record.append(weights)
    return results, weights_record

def efficient_frontier_curve(results):
    # For each volatility, get max return (the frontier)
    df = pd.DataFrame({
        'volatility': results[0],
        'return': results[1],
        'sharpe': results[2]
    })
    df = df.sort_values('volatility')
    # Smooth the frontier using rolling max
    df['cummax'] = df['return'].cummax()
    # Downsample for plotting
    step = max(1, len(df)//200)
    frontier = df.iloc[::step][['volatility', 'cummax']].rename(columns={'cummax':'return'})
    return frontier

def train_ai_model(X, y, model_type="rf"):
    if model_type == "lr":
        model = LinearRegression()
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

def predict_next_returns(model, X_last):
    return model.predict(X_last.reshape(1, -1))[0]

def rolling_windows(data, window):
    for start in range(0, len(data) - window):
        yield data.iloc[start:start+window]

def main():
    print("Fetching data...")
    data = fetch_data(STOCKS, START_DATE, END_DATE)
    returns = compute_returns(data)
    dates = returns.index
    frames = []
    weights_all = []
    print(f"Preparing animation frames (max {MAX_FRAMES})...")
    total_windows = min(MAX_FRAMES, len(returns) - WINDOW)
    for idx, window_data in enumerate(rolling_windows(returns, WINDOW)):
        if idx >= MAX_FRAMES:
            break
        print(f"  Frame {idx+1}/{total_windows} ...", end='\r')
        # AI model: predict next-day returns for each stock
        X = window_data.values[:-1]
        y = window_data.values[1:]
        preds = []
        for i in range(X.shape[1]):
            model = train_ai_model(X[:,i].reshape(-1,1), y[:,i], AI_MODEL)
            pred = predict_next_returns(model, X[-1,i].reshape(-1,1))
            preds.append(pred)
        mean_returns = np.array(preds)
        cov_matrix = window_data.cov().values
        results, weights = simulate_portfolios(window_data, mean_returns, cov_matrix, N_PORTFOLIOS)
        frontier = efficient_frontier_curve(results)
        # Find MVP (min volatility), Tangency (max Sharpe), and Optimal (max return on frontier)
        min_vol_idx = np.argmin(results[0])
        max_sharpe_idx = np.argmax(results[2])
        max_ret_idx = np.argmax(results[1])
        frames.append({
            'volatility': results[0],
            'return': results[1],
            'sharpe': results[2],
            'frontier_x': frontier['volatility'],
            'frontier_y': frontier['return'],
            'weights': weights,
            'mvp': (results[0][min_vol_idx], results[1][min_vol_idx], results[2][min_vol_idx]),
            'tangency': (results[0][max_sharpe_idx], results[1][max_sharpe_idx], results[2][max_sharpe_idx]),
            'optimal': (results[0][max_ret_idx], results[1][max_ret_idx], results[2][max_ret_idx])
        })
        weights_all.append(weights)
    print("\nAnimation frames ready.")

    # --- Matplotlib Animation ---
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(10, 6))
    # Use first frame to initialize, filter out NaN/inf
    def valid_xy(vol, ret, s=None):
        mask = np.isfinite(vol) & np.isfinite(ret)
        if s is not None:
            mask = mask & np.isfinite(s)
        return vol[mask], ret[mask], (s[mask] if s is not None else None), mask

    # Compute global Sharpe min/max for colorbar (1st to 99th percentile to avoid outliers)
    all_sharpes = np.concatenate([f['sharpe'] for f in frames])
    vmin = np.percentile(all_sharpes, 1)
    vmax = np.percentile(all_sharpes, 99)

    first = frames[0]
    v, r, s, mask = valid_xy(first['volatility'], first['return'], first['sharpe'])
    # Clip s to vmin/vmax for color mapping
    s_clipped = np.clip(s, vmin, vmax)
    scat = ax.scatter(v*100, r*100, c=s_clipped, cmap='viridis', s=12, vmin=vmin, vmax=vmax)
    fx, fy, _, _ = valid_xy(first['frontier_x'], first['frontier_y'])
    frontier_line, = ax.plot(fx*100, fy*100, color='cyan', lw=2, label='Efficient Frontier')
    mvp = first['mvp']
    tangency = first['tangency']
    optimal = first['optimal']
    mvp_point, = ax.plot([mvp[0]*100], [mvp[1]*100], 'kx', markersize=10, label='MVP')
    tangency_point, = ax.plot([tangency[0]*100], [tangency[1]*100], 'r+', markersize=10, label='Tangency')
    optimal_point, = ax.plot([optimal[0]*100], [optimal[1]*100], 'wx', markersize=10, label='Optimal Expected')
    title = ax.text(0.5, 1.05, '', transform=ax.transAxes, ha='center', fontsize=14)
    cbar = fig.colorbar(scat, ax=ax, label='Sharpe Ratio')
    ax.set_xlabel('Risk (%)')
    ax.set_ylabel('Expected Returns (%)')
    # Set axis limits after scaling by 100, only using valid values
    all_vols = np.concatenate([valid_xy(f['volatility'], f['return'])[0] for f in frames])
    all_rets = np.concatenate([valid_xy(f['volatility'], f['return'])[1] for f in frames])
    ax.set_xlim(0, np.nanmax(all_vols*100)*1.1)
    ax.set_ylim(np.nanmin(all_rets*100)*1.1, np.nanmax(all_rets*100)*1.1)
    ax.legend()


    # Store annotation objects so we can remove them each frame
    annotation_objs = []
    def update(frame_idx):
        frame = frames[frame_idx]
        v, r, s, mask = valid_xy(frame['volatility'], frame['return'], frame['sharpe'])
        s_clipped = np.clip(s, vmin, vmax)
        scat.set_offsets(np.column_stack((v*100, r*100)))
        scat.set_array(s_clipped)
        frontier_line.set_data(frame['frontier_x']*100, frame['frontier_y']*100)
        mvp = frame['mvp']
        tangency = frame['tangency']
        optimal = frame['optimal']
        mvp_point.set_data([mvp[0]*100], [mvp[1]*100])
        tangency_point.set_data([tangency[0]*100], [tangency[1]*100])
        optimal_point.set_data([optimal[0]*100], [optimal[1]*100])
        title.set_text(f"Efficient Frontier - Window ending {dates[frame_idx+WINDOW].strftime('%Y-%m-%d')}")
        # Remove previous annotations (except title)
        for ann in annotation_objs:
            ann.remove()
        annotation_objs.clear()
        # Add new annotations
        annotation_objs.append(ax.annotate(f"MVP\nRisk: {mvp[0]*100:.2f}%\nReturn: {mvp[1]*100:.2f}%\nSharpe: {mvp[2]:.2f}",
                    (mvp[0]*100, mvp[1]*100), textcoords="offset points", xytext=(-60,0), ha='right', color='w'))
        annotation_objs.append(ax.annotate(f"Tangency\nRisk: {tangency[0]*100:.2f}%\nReturn: {tangency[1]*100:.2f}%\nSharpe: {tangency[2]:.2f}",
                    (tangency[0]*100, tangency[1]*100), textcoords="offset points", xytext=(10,0), ha='left', color='y'))
        annotation_objs.append(ax.annotate(f"Optimal Expected\nRisk: {optimal[0]*100:.2f}%\nReturn: {optimal[1]*100:.2f}%\nSharpe: {optimal[2]:.2f}",
                    (optimal[0]*100, optimal[1]*100), textcoords="offset points", xytext=(0,20), ha='center', color='c'))
        return scat, frontier_line, mvp_point, tangency_point, optimal_point, title

    ani = animation.FuncAnimation(fig, update, frames=len(frames), interval=800, blit=False, repeat=True)
    plt.tight_layout()
    print("Opening native animation window...")
    plt.show()

if __name__ == "__main__":
    main()
