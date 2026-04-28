import streamlit as st
import requests
from datetime import datetime, timedelta

st.set_page_config(page_title="Acme Knowledge Assistant", layout="wide")

API = "http://localhost:8000/ask"

st.title("🏢 Acme Knowledge Assistant")
st.markdown("Ask questions about Acme Co. and get grounded answers with citations.")

# Main input
st.markdown("### Question")
question = st.text_input("What would you like to know about Acme?", placeholder="e.g., What negative feedback did Acme receive?")

# Sidebar filters
st.sidebar.markdown("### 🔍 Filters (Optional)")

source = st.sidebar.selectbox(
    "Source",
    ["All", "twitter", "news", "blog"],
    help="Filter by document source"
)

sentiment = st.sidebar.selectbox(
    "Sentiment",
    ["All", "positive", "negative", "neutral"],
    help="Filter by sentiment"
)

date_range = st.sidebar.date_input(
    "Date Range",
    value=(
        datetime.now() - timedelta(days=60),
        datetime.now()
    ),
    help="Filter documents by posted date"
)

mode = st.sidebar.radio(
    "Answer Mode",
    ["qa", "summary", "compare"],
    help="qa: standard Q&A | summary: condensed overview | compare: trend comparison"
)

# Build filters dict
filters = {}
if source != "All":
    filters["source"] = source
if sentiment != "All":
    filters["sentiment"] = sentiment
if date_range and len(date_range) == 2:
    filters["start_date"] = date_range[0].isoformat()
    filters["end_date"] = date_range[1].isoformat()

# Query button
if st.button("🚀 Ask", use_container_width=True):
    if not question:
        st.warning("Please enter a question first.")
    else:
        try:
            with st.spinner("Searching corpus and generating answer..."):
                payload = {
                    "question": question,
                    "mode": mode,
                    **filters
                }
                res = requests.post(API, json=payload).json()
            
            # Display results
            st.markdown("### 📋 Answer")
            st.write(res.get("answer", "No answer generated"))
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Retrieved Docs", res.get("retrieved_count", 0))
            with col2:
                st.metric("Citations", len(res.get("citations", [])))
            
            if res.get("citations"):
                st.markdown("### 📌 Citations (Doc IDs)")
                for citation_id in res.get("citations", []):
                    st.code(citation_id, language="text")
            else:
                st.info("No citations available for this query.")
                
        except Exception as e:
            st.error(f"❌ Error: {e}")
            st.info("Make sure the API is running at http://localhost:8000/ask")