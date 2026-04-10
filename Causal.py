import numpy as np
import pandas as pd
import networkx as nx
from sklearn.linear_model import LinearRegression

# -----------------------------
# 1. Generate Sample Market Data
# -----------------------------
np.random.seed(42)

n = 200

data = pd.DataFrame({
    "interest_rate": np.random.normal(5, 1, n),     # Confounder
    "news_sentiment": np.random.normal(0, 1, n),    # Treatment
})

# True causal relationship
data["price"] = (
    2 * data["news_sentiment"]     # causal effect
    - 1.5 * data["interest_rate"]  # confounding effect
    + np.random.normal(0, 1, n)
)

# -----------------------------
# 2. Build Causal Graph (DAG)
# -----------------------------
def build_causal_graph():
    G = nx.DiGraph()
    
    # Nodes
    G.add_nodes_from(["interest_rate", "news_sentiment", "price"])
    
    # Edges (causal relationships)
    G.add_edge("interest_rate", "news_sentiment")  # confounder
    G.add_edge("interest_rate", "price")
    G.add_edge("news_sentiment", "price")
    
    return G

# -----------------------------
# 3. Estimate Causal Effect
# -----------------------------
def estimate_treatment_effect(data):
    """
    Backdoor adjustment:
    price ~ news_sentiment + interest_rate
    """
    X = data[["news_sentiment", "interest_rate"]]
    y = data["price"]
    
    model = LinearRegression()
    model.fit(X, y)
    
    treatment_effect = model.coef_[0]
    
    return treatment_effect, model

# -----------------------------
# 4. Trading Strategy
# -----------------------------
def causal_trading_strategy(data, model, threshold=0.5):
    signals = []
    
    for i in range(len(data)):
        X = data.iloc[i][["news_sentiment", "interest_rate"]].values.reshape(1, -1)
        predicted_price = model.predict(X)[0]
        
        if predicted_price > threshold:
            signals.append("BUY")
        elif predicted_price < -threshold:
            signals.append("SELL")
        else:
            signals.append("HOLD")
    
    data["signal"] = signals
    return data

# -----------------------------
# 5. Main Execution
# -----------------------------
def main():
    print("\n--- Causal Graph ---")
    G = build_causal_graph()
    print("Nodes:", G.nodes())
    print("Edges:", G.edges())

    print("\n--- Estimating Treatment Effect ---")
    effect, model = estimate_treatment_effect(data)
    print(f"Causal Effect of News Sentiment on Price: {round(effect, 3)}")

    print("\n--- Generating Trading Signals ---")
    result = causal_trading_strategy(data, model)
    print(result[["news_sentiment", "interest_rate", "price", "signal"]].head(10))


if __name__ == "__main__":
    main()
