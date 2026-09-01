import streamlit as st
from rag import rag_answer
from ingest import chunk_file
file_path = '/workspaces/Brand-Knowledge-Assistant-RAG/vastraa_heritage_brand_doc (1).docx'

st.set_page_config(page_title="Brand Knowledge Assistant", page_icon="🧵")
st.title("🧵 Brand Knowledge Assistant")
st.caption("Ask anything about the brand — policies, tables, FAQs, and more.")

vectorstore , tables = chunk_file(file_path)
with st.sidebar:
    st.header("Setup")
    api_key = st.text_input("OpenAI API key", type="password")

    uploaded_file = st.file_uploader("Upload brand document (.docx)", type=["docx"])
    default_path = st.text_input(
        "...or path to an existing file",
        value="vastraa_heritage_brand_doc.docx",
    )

    if st.button("Reset knowledge base"):
        st.cache_resource.clear()
        st.success("Cache cleared — reload the page to re-ingest.")

# chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask a question about the brand..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, sources = rag_answer(question, vectorstore, tables)
            st.markdown(answer)
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"**{s.metadata.get('section')}**")
                    st.text(s.page_content[:300])