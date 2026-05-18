import streamlit as st
import requests
import json
import uuid

# Set up page config
st.set_page_config(page_title="Med-Gemma Intake Assistant", page_icon="⚕️", layout="wide")

st.title("⚕️ Med-Gemma Intake Assistant")
st.markdown("Context-aware patient intake and S.O.A.P. report generation.")

# Initialize session state for user_id and chat history
if "user_id" not in st.session_state:
    st.session_state["user_id"] = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state["messages"] = []

if "soap_report" not in st.session_state:
    st.session_state["soap_report"] = ""

BACKEND_URL = "http://med-gemma-backend:8000"

# Main layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Chat Intake")
    # Display chat messages
    chat_container = st.container(height=500)
    with chat_container:
        for msg in st.session_state["messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
    
    # Chat input
    if prompt := st.chat_input("Enter your symptom or response..."):
        # Append user msg to history
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with chat_container:
            with st.chat_message("user"):
                st.markdown(prompt)
        
        # Send to backend
        try:
            with st.spinner("Analyzing..."):
                response = requests.post(
                    f"{BACKEND_URL}/chat",
                    data={"user_id": st.session_state["user_id"], "message": prompt}
                )
            if response.status_code == 200:
                reply = response.json().get("reply", "")
                st.session_state["messages"].append({"role": "assistant", "content": reply})
                with chat_container:
                    with st.chat_message("assistant"):
                        st.markdown(reply)
            else:
                st.error(f"Error: {response.status_code} - {response.text}")
        except Exception as e:
            st.error(f"Failed to connect to backend: {str(e)}")

with col2:
    st.subheader("Action Panel")
    if st.button("Generate SOAP Report", use_container_width=True, type="primary"):
        try:
            with st.spinner("Generating S.O.A.P. Report..."):
                response = requests.post(
                    f"{BACKEND_URL}/generate-report",
                    data={"user_id": st.session_state["user_id"]}
                )
            if response.status_code == 200:
                report = response.json().get("soap_report", "")
                st.session_state["soap_report"] = report
                st.success("Report generated and saved to persistence store!")
            else:
                st.error(f"Error: {response.status_code} - {response.text}")
        except Exception as e:
            st.error(f"Failed to connect to backend: {str(e)}")
            
    if st.session_state["soap_report"]:
        st.subheader("Latest Report")
        st.info(st.session_state["soap_report"])
