import streamlit as st
from src.qa_pipeline import load_vector_store, answer_query_local

# ------------------------------
# Page Configuration
# ------------------------------
st.set_page_config(
    page_title="RAG Document QA",
    page_icon="📘",
    layout="centered"
)

# ------------------------------
# Sidebar
# ------------------------------
st.sidebar.title("🏥 Hospital RAG System")
st.sidebar.markdown("""
**Single-Hospital Information System**

This system allows users to query:
- Hospital policies
- Departments & doctors
- Treatment information
- Visiting hours & timings
- Billing & services

**Technology Stack:**
- FAISS (Vector Search)
- Sentence Transformers
- FLAN-T5 (Local LLM)
- Streamlit
""")

# ------------------------------
# Main Title
# ------------------------------
st.markdown(
    "<h1 style='text-align: center;'>🏥 Hospital Knowledge Assistant</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center; color: gray;'>Get accurate answers about hospital policies, timings, treatments, and services</p>",
    unsafe_allow_html=True
)


st.markdown("---")

# ------------------------------
# Load Data Once
# ------------------------------
@st.cache_resource
def load_data():
    return load_vector_store()

index, chunks = load_data()

# ------------------------------
# Question Input
# ------------------------------
question = st.text_area(
    "💬 Enter your question:",
    placeholder="Example: What does the billing module do?",
    height=80
)

# ------------------------------
# Ask Button
# ------------------------------
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    ask = st.button("🔍 Get Answer", use_container_width=True)

# ------------------------------
# Answer Section
# ------------------------------
if ask:
    if question.strip() == "":
        st.warning("⚠️ Please enter a question.")
    else:
        with st.spinner("🔎 Searching hospital knowledge base..."):
            answer = answer_query_local(question, index, chunks)

        # ❌ Invalid question
        if answer == "INVALID_QUESTION":
            st.error(
                "❌ Please enter a clear and meaningful hospital-related question.\n\n"
                "Example: *What are the visiting hours?*"
            )

        # ⚠️ Contact hospital
        elif answer == "CONTACT_SUPPORT":
            st.info(
                "ℹ️ This information is not available in the hospital documents.\n\n"
                "**Please contact hospital management for accurate details:**\n\n"
                "📞 Phone: XXX-XXX-XXXX\n"
                "📧 Email: support@hospitalhelp.com\n"
                "🏥 Help Desk: Ground Floor, Main Block"
            )

        # ✅ Valid answer
        else:
            st.success(answer)

# ------------------------------
# Footer
# ------------------------------
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: gray;'>RAG-Based QA System | Major Project Demo</p>",
    unsafe_allow_html=True
)
