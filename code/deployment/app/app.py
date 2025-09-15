import streamlit as st
import requests
import json

# API configuration
API_URL = "http://api:8000"  # Docker container name

st.set_page_config(
    page_title="Sentiment Analysis App",
    page_icon="🤖",
    layout="centered"
)

st.title("🎭 Sentiment Analysis")
st.write("Enter text to analyze its sentiment (positive/negative)")

# Input field
text_input = st.text_area(
    "Enter your text:",
    height=100,
    placeholder="Type your text here...",
    help="Enter any text to analyze its sentiment"
)

# Predict button
if st.button("Analyze Sentiment", type="primary"):
    if text_input.strip():
        try:
            # Make API request
            response = requests.post(
                f"{API_URL}/predict",
                json={"text": text_input},
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                
                # Display results
                st.success("Analysis completed!")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric(
                        "Sentiment", 
                        result['sentiment'].upper(),
                        delta="positive" if result['sentiment'] == 'positive' else "negative"
                    )
                
                with col2:
                    st.metric(
                        "Confidence", 
                        f"{result['confidence']:.2%}"
                    )
                
                # Additional details
                with st.expander("View detailed results"):
                    st.json(result)
                    
            else:
                st.error(f"API Error: {response.status_code} - {response.text}")
                
        except requests.exceptions.RequestException as e:
            st.error(f"Connection error: {str(e)}")
            st.info("Make sure the API server is running")
    else:
        st.warning("Please enter some text to analyze")

# Health check
if st.sidebar.button("Check API Health"):
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.status_code == 200:
            st.sidebar.success("✅ API is healthy")
        else:
            st.sidebar.error("❌ API is not responding properly")
    except:
        st.sidebar.error("❌ Cannot connect to API")

st.sidebar.markdown("---")
st.sidebar.info("This app connects to a FastAPI service for sentiment analysis predictions.")