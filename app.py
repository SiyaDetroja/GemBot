import streamlit as st
import google.generativeai as genai
from dotenv import load_dotenv
import os

# ── Load API key from .env file ───────────────────────────────────────────────
# load_dotenv() reads the .env file and loads all variables into os.environ
# This must run before os.getenv() otherwise the key won't be found
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GemBot Chatbot",
    page_icon="🤖",
    layout="wide",  # wide looks cleaner without a sidebar
)

# ── Fixed settings (hardcoded — not shown to user) ───────────────────────────
MODEL_NAME    = "gemini-2.5-flash"
SYSTEM_PROMPT = "You are a helpful, friendly, and concise AI assistant."
TEMPERATURE   = 0.7
MAX_TOKENS    = 1000
TOP_P         = 0.95

# ── Configure Gemini with API key ─────────────────────────────────────────────
# We do this once at startup, not inside the chat loop
if not GEMINI_API_KEY:
    st.error("API key not found! Add GEMINI_API_KEY=your-key to your .env file.")
    st.stop()  # stop the app here if no key found

genai.configure(api_key=GEMINI_API_KEY)

# ── Create the Gemini model once ──────────────────────────────────────────────
# GenerativeModel holds our fixed settings
# system_instruction = the hidden personality prompt
# generation_config  = temperature, max tokens, top_p
model = genai.GenerativeModel(
    model_name=MODEL_NAME,
    system_instruction=SYSTEM_PROMPT,
    generation_config=genai.GenerationConfig(
        temperature=TEMPERATURE,
        max_output_tokens=MAX_TOKENS,
        top_p=TOP_P,
    )
)

# ── Main Page ─────────────────────────────────────────────────────────────────
st.title("GemBot Chatbot")

# ── Initialize chat history in session state ──────────────────────────────────
# session_state survives Streamlit reruns
# messages is a list of dicts: {"role": "user"/"assistant", "content": "..."}
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Display existing chat history ─────────────────────────────────────────────
# Every time the script reruns, we loop through and redraw all past messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Chat Input ────────────────────────────────────────────────────────────────
# st.chat_input shows the message box at the bottom
# prompt = None if nothing typed, or the text if user pressed Enter
if prompt := st.chat_input("Type your message here..."):

    # ── Show user message on screen ───────────────────────────────────────────
    with st.chat_message("user"):
        st.markdown(prompt)

    # ── Save user message to session state (memory) ───────────────────────────
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    # ── Build Gemini chat history ─────────────────────────────────────────────
    # Gemini needs history in its own format:
    #   role  → "user" or "model"  (not "assistant"!)
    #   parts → list with the message text
    # We exclude the latest message because we send it separately via send_message()
    gemini_history = []
    for msg in st.session_state.messages[:-1]:
        gemini_history.append({
            "role": "user" if msg["role"] == "user" else "model",
            "parts": [msg["content"]]
        })

    # ── Stream the assistant response ─────────────────────────────────────────
    with st.chat_message("assistant"):

        # st.empty() = a blank spot on screen we can update live
        response_placeholder = st.empty()
        full_response = ""

        try:
            # Start a chat session and pass the history so Gemini has context
            chat = model.start_chat(history=gemini_history)

            # Send the latest user message with stream=True
            response = chat.send_message(prompt, stream=True)

            # Loop through each chunk as it arrives from the API
            for chunk in response:
                if chunk.text:
                    full_response += chunk.text
                    # Redraw the placeholder with everything collected so far
                    # ▌ is a blinking cursor effect while streaming
                    response_placeholder.markdown(full_response + "▌")

            # Streaming done — show final text without the cursor
            response_placeholder.markdown(full_response)

        except Exception as e:
            st.error(f"Error: {str(e)}")
            st.stop()

    # ── Save assistant response to session state ──────────────────────────────
    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response
    })