import re
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Real-Time News Financial Analysis", page_icon="📈", layout="wide")

st.title("📈 Real-Time News Financial Analysis")
st.caption("Financial news sentiment, event extraction, market outlook and trading-signal analysis")

st.info(
    "This deployed version analyzes a CSV file uploaded by the user. "
    "It uses the sentiment labels already present in the CSV; it does not fetch live news "
    "or run a separately trained NLP model."
)

uploaded_file = st.file_uploader("Upload your financial news CSV file", type=["csv"])

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\\S+|www\\S+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\\s]", "", text)
    text = re.sub(r"\\s+", " ", text)
    return text.strip()

def convert_sentiment(value):
    value = str(value).lower().strip()
    if value in ["positive", "pos", "1"]:
        return "POSITIVE"
    if value in ["negative", "neg", "-1"]:
        return "NEGATIVE"
    if value in ["neutral", "neu", "0"]:
        return "NEUTRAL"
    return value.upper()

def get_sentiment_score(sentiment):
    return {"POSITIVE": 0.90, "NEGATIVE": -0.90, "NEUTRAL": 0.00}.get(sentiment, 0.00)

def extract_event(text):
    text = str(text).lower()
    if any(word in text for word in ["earnings", "profit", "revenue", "quarter", "financial results"]):
        return "Earnings / Financial Performance"
    elif any(word in text for word in ["merger", "acquisition", "acquire"]):
        return "Merger / Acquisition"
    elif any(word in text for word in ["dividend", "shareholder"]):
        return "Dividend / Shareholder Event"
    elif any(word in text for word in ["ceo", "cfo", "executive", "management"]):
        return "Management Change"
    elif any(word in text for word in ["government", "policy", "regulation", "regulatory"]):
        return "Policy / Regulatory Change"
    elif any(word in text for word in ["launch", "product", "release"]):
        return "Product / Business Announcement"
    elif any(word in text for word in ["investment", "invest"]):
        return "Investment"
    return "General Financial News"

financial_keywords = [
    "profit", "loss", "revenue", "earnings", "growth", "decline", "increase",
    "decrease", "merger", "acquisition", "dividend", "investment", "expansion",
    "debt", "sales", "market", "shares"
]

def extract_key_information(text):
    text = str(text).lower()
    return ", ".join(word for word in financial_keywords if word in text)

def get_market_sentiment(sentiment):
    if sentiment == "POSITIVE":
        return "BULLISH"
    if sentiment == "NEGATIVE":
        return "BEARISH"
    return "NEUTRAL"

def calculate_impact(sentiment):
    return {"POSITIVE": 8.5, "NEGATIVE": 8.0, "NEUTRAL": 5.0}.get(sentiment, 5.0)

def predict_stock_movement(sentiment):
    return {"POSITIVE": "UP", "NEGATIVE": "DOWN", "NEUTRAL": "STABLE"}.get(sentiment, "STABLE")

def generate_trading_signal(movement):
    return {"UP": "BUY", "DOWN": "SELL", "STABLE": "HOLD"}.get(movement, "HOLD")

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.subheader("Dataset preview")
        st.dataframe(df.head(), use_container_width=True)

        news_candidates = ["news", "text", "headline", "title", "sentence", "article"]
        sentiment_candidates = ["sentiment", "label", "sentiment_label", "polarity"]

        news_column = next((col for candidate in news_candidates for col in df.columns if col.lower() == candidate), None)
        sentiment_column = next((col for candidate in sentiment_candidates for col in df.columns if col.lower() == candidate), None)

        if news_column is None or sentiment_column is None:
            st.error(
                "Required columns were not detected. Your CSV must contain a news-text column "
                "(news, text, headline, title, sentence or article) and a sentiment column "
                "(sentiment, label, sentiment_label or polarity)."
            )
            st.write("Available columns:", list(df.columns))
            st.stop()

        df = df.dropna(subset=[news_column, sentiment_column]).reset_index(drop=True)
        if df.empty:
            st.warning("No rows remain after removing missing news text or sentiment values.")
            st.stop()

        df["Clean_News"] = df[news_column].apply(preprocess_text)
        df["Sentiment"] = df[sentiment_column].apply(convert_sentiment)
        df["Sentiment_Score"] = df["Sentiment"].apply(get_sentiment_score)
        df["Event"] = df["Clean_News"].apply(extract_event)
        df["Key_Information"] = df["Clean_News"].apply(extract_key_information)
        df["Market_Sentiment"] = df["Sentiment"].apply(get_market_sentiment)
        df["News_Impact_Score"] = df["Sentiment"].apply(calculate_impact)
        df["Predicted_Stock_Movement"] = df["Sentiment"].apply(predict_stock_movement)
        df["Trading_Signal"] = df["Predicted_Stock_Movement"].apply(generate_trading_signal)

        final_output = df[
            [
                news_column, "Sentiment", "Sentiment_Score", "Event",
                "Key_Information", "Market_Sentiment",
                "Predicted_Stock_Movement", "Trading_Signal", "News_Impact_Score"
            ]
        ].rename(columns={news_column: "News"})

        st.subheader("Analysis summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("News articles analyzed", f"{len(final_output):,}")
        c2.metric("BUY signals", int((df["Trading_Signal"] == "BUY").sum()))
        c3.metric("SELL signals", int((df["Trading_Signal"] == "SELL").sum()))
        c4.metric("HOLD signals", int((df["Trading_Signal"] == "HOLD").sum()))

        st.subheader("Financial news analysis results")
        st.dataframe(final_output, use_container_width=True)

        left, right = st.columns(2)
        with left:
            st.subheader("Sentiment distribution")
            st.bar_chart(df["Sentiment"].value_counts())
            st.subheader("Market sentiment distribution")
            st.bar_chart(df["Market_Sentiment"].value_counts())
        with right:
            st.subheader("Trading signal distribution")
            st.bar_chart(df["Trading_Signal"].value_counts())
            st.subheader("Financial event extraction")
            st.bar_chart(df["Event"].value_counts())

        csv_data = final_output.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download analysis results (CSV)",
            data=csv_data,
            file_name="financial_news_analysis_output.csv",
            mime="text/csv"
        )

    except Exception as exc:
        st.error(f"Could not analyze this CSV file: {exc}")
else:
    st.write(
        "Upload your financial news dataset to view sentiment analysis, financial events, "
        "market sentiment, trading signals and charts."
    )
    st.markdown(
        "**Expected CSV columns:** one news-text column such as `news`, `text`, `headline`, "
        "`title`, `sentence` or `article`, and one sentiment column such as `sentiment`, "
        "`label`, `sentiment_label` or `polarity`."
    )
