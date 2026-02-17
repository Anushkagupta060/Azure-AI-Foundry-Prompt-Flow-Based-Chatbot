import streamlit as st
import asyncio
from agent import get_assistant_response

# Page config
st.set_page_config(page_title=" Chat", layout="wide")

# Simple styling
st.markdown("""
    <style>
    .chat-message {
        padding: 12px;
        margin: 8px 0;
        border-radius: 8px;
    }
    .user-message {
        background-color: #e3f2fd;
        text-align: right;
        margin-left: 20%;
    }
    .bot-message {
        background-color: #f5f5f5;
        margin-right: 20%;
    }
    .score-display {
        display: flex; gap: 20px; margin: 10px 0;
    }
    .score-box {
        background: #f9f9f9; padding: 10px; border-radius: 5px; flex: 1;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session
if "messages" not in st.session_state:
    st.session_state.messages = []

# Title
st.title("Chat Assistant")

# Sidebar
with st.sidebar:
    st.subheader("Chat History")
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Input section
col1, col2 = st.columns([5, 1])
with col1:
    user_input = st.text_input("Ask your question:", placeholder="Enter your query...")
with col2:
    if st.button("Send"):
        if user_input.strip():
            # Get response
            with st.spinner("Thinking..."):
                answer, eval_report = asyncio.run(
                    get_assistant_response(user_input.strip())
                )
            
            # Store in history
            st.session_state.messages.append({
                "type": "user",
                "content": user_input,
                "answer": answer,
                "eval": eval_report
            })
            st.rerun()

# Display chat history
st.markdown("---")
for msg in st.session_state.messages:
    with st.container():
        st.markdown(f"**You:** {msg['content']}")
        st.markdown(f"**Assistant:** {msg['answer']}")
        
        # Show scores
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Relevance", f"{msg['eval']['relevance_score']:.0%}")
        with col2:
            st.metric("Groundedness", f"{msg['eval']['groundedness_score']:.0%}")
        
        with st.expander("Rationale"):
            st.write(msg['eval']['rationale'])
        
        st.divider()