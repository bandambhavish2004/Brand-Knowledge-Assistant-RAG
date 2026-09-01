# from langchain_community.document_loaders import UnstructuredWordDocumentLoader

# loader = UnstructuredWordDocumentLoader(file_path = '/workspaces/Brand-Knowledge-Assistant-RAG/vastraa_heritage_brand_doc (1).docx')
# documents = loader.load()
# print(len(documents))
# print(documents[0])
# print(documents[0].metadata)

# dox_doc = Document('/workspaces/Brand-Knowledge-Assistant-RAG/vastraa_heritage_brand_doc (1).docx')
# structured_tables = []
# for table in dox_doc.tables:
#     header = [cell.text.strip() for cell in table.rows[0].cells ]
#     for row in table.rows[1:]:
#         row_data = dict(zip(header , [cell.text.strip() for cell in row.cells]))
#         structured_tables.append(row_data)

# print(structured_tables)

from unstructured.partition.auto import partition
from unstructured.documents.elements import Table, Title, NarrativeText
from pathlib import Path
import hashlib
from langchain_core.documents import Document as LC_Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

file_path = '/workspaces/Brand-Knowledge-Assistant-RAG/vastraa_heritage_brand_doc (1).docx'

### Classifing the data into elements Title , text , Tables
def parse_file(file_path:str):
    elements = partition(
        filename = file_path,
        strategy = "hi_res",
        infer_table_structure = True
    )
    return elements

doc = parse_file(file_path)
# for el in doc :
#     if isinstance(el,Title):
#         print(el)    
# print(len(doc))
# print(doc[1])
# print(isinstance(doc[1] ,Table))
# print(isinstance(doc[1] ,Title))
# print(doc[10])
# print(doc[10].metadata)
# print(isinstance(doc[10] ,Table))

## Now grouping them as in Heading context inside it and tables inside it grouping the data based on the titles
def group_into_sections(elements, source_name:str):
    sections=[]
    current = {"heading":None , "text_parts": [] , "Table": []}
    for el in elements:
        if isinstance(el,Title):
            if current["heading"] and (current["text_parts"] or current["Table"]):
                sections.append(current)
            current = {"heading":el.text.strip() , "text_parts":[] , "Table" :[]}

        elif isinstance(el,Table):
            current["Table"].append({
                "text": el.text,
                "html":getattr(el.metadata , "text_as_html" ,None),
            })
        
        elif isinstance(el,NarrativeText):
            current["text_parts"].append(el.text.strip())

    if current["heading"] and (current["text_parts"] or current["Table"]):
        sections.append(current)
    if not sections and elements :
        sections = [{
            "heading": Path(source_name).stem,
            "text_parts" : [ el.text.strip() for el in elements if el.text.stirp()],
            "Table":[]
        }]
    return sections

name = Path(file_path).name
sections = group_into_sections(doc, name)
# print(len(sections))
# print(sections[0])

def table_html_to_rows(table_html:str):
    if not table_html:
        return None
    try:
        import pandas as pd 
        from io import StringIO
        dfs = pd.read_html(StringIO(table_html))
        if not dfs:
            return None
        df = dfs[0]
        return df.to_dict(orient = "records")
    except Exception:
        return None
# Loading is completed and now we have to chunk the documents into parts and then store them
# in the vector DB 

def chunk_file(file_path:str , chunk_size = 800 , chunk_overlap = 100):
    source_name = Path(file_path).name
    doc_id = hashlib.sha1(source_name.encode()).hexdigest()[:10]

    elements = parse_file(file_path)
    sections = group_into_sections(elements, source_name)
    # for section in sections:
    #     print(section["Table"])

    splitter = RecursiveCharacterTextSplitter(
     chunk_size= chunk_size , chunk_overlap= chunk_overlap
    )

    vector_db_docs=[]
    tables={}
    table_count =0 

    for section in sections:
        heading = section["heading"] or "Untitled Section"
        # Narrative text --> semantic 
        full_text = "\n".join(section["text_parts"])
        #print(full_text)
        if full_text:
            doc = LC_Document(
                page_content = full_text,
                metadata={
                    "source": source_name,
                    "doc_id": doc_id,
                    "section":heading,
                    "element_type": "narrative"
                }
            )
        chunks = splitter.split_documents([doc])
        for i , c in enumerate(chunks):
            c.metadata["chunk_index"]=i
        vector_db_docs.extend(chunks)
    
    ## now for tables

        for table in section["Table"]:
            table_count+=1
            rows = table_html_to_rows(table["html"])
            table_name = f"{heading}_{table_count}" if table_count > 1 else heading
            tables[table_name]= {
            "source": source_name,
            "rows": rows,
            "raw_texts":table["text"], }
            # print(tables[table_name])

            if rows:
                columns = list(rows[0].keys())
                summary = (
                    f"Table '{table_name}' from section '{heading}' "
                    f"with columns: {', '.join(map(str, columns))}. "
                    f"{len(rows)} rows. Sample: {rows[0]}"
                )
            else:
                summary = f"Table '{table_name}' from section '{heading}': {table['text'][:300]}"

            vector_db_docs.append(LC_Document(
            page_content = summary,
            metadata={
                "source": source_name,
                "doc_id" : doc_id,
                "section": heading,
                "element_type": "table_summary",
                "table_ref": table_name
            }
            ))
    # print(table_count)
    return vector_db_docs,tables

# print(1)
vector_db_docs , tables = chunk_file(file_path)
# print(2)
# print(len(vector_db_docs))
# print(vector_db_docs[0])
# print(len(tables))
# print(tables)


# Now stroring the data in the vector database
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
import json

def embedding(vector_db_docs):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = Chroma.from_documents(
    documents=vector_db_docs,  # your list of Document objects
    embedding=embeddings,
    persist_directory="./chroma_db")
    # print(vector_store)
    # print(vector_store.get(include=['embeddings','documents', 'metadatas']))
    return vector_store
vectorstore= embedding(vector_db_docs)
#print(vectorstore.similarity_search("what is the return policy"))

with open("structured_tables.json" , "w" ,encoding= "utf-8") as f:
    json.dump(tables,f , indent=2 ,ensure_ascii = False)

#Need to decide what to use for which question 
def answer_query(query:str , vector_store ,structured_tables ,k=4):
    results = vectorstore.similarity_search(query,k)
    context_parts = []
    for doc in results:
        if doc.metadata.get("element_type")=="table_summary":
            table_ref = doc.metadata["table_ref"]
            full_table = structured_tables.get(table_ref)
            if full_table and full_table["rows"]:
                context_parts.append(
                    f"[Table: {table_ref}]\n{json.dumps(full_table['rows'], indent=2)}"
                )
            else:
                context_parts.append(doc.page_content) 
        else:
            context_parts.append(f"[{doc.metadata['section']}]\n{doc.page_content}")

    context = "\n\n---\n\n".join(context_parts)
    return context, results       

from langchain_openai import ChatOpenAI

base_url = "http://103.42.50.41:443/api1"
api_key = f'{("sk-Qp7f5gy8WRqJW2KRbhOrZVD280JJWdSo")}'

llm = ChatOpenAI(model = 'Qwen/Qwen2.5-7B-Instruct-AWQ', openai_api_base=base_url, openai_api_key=api_key)

def rag_answer(query, vectorstore, structured_tables):
    context, sources = answer_query(query, vectorstore, structured_tables)

    prompt = f"""Answer the question using only the context below. If the answer isn't in the context, say you don't know.
    Context: {context} 
    Question: {query}
    Answer:"""

    response = llm.invoke(prompt)
    return response.content, sources

query = "What is the cost of classic kurta?"
response_content , soruces = rag_answer(query , vectorstore , tables)
print(response_content)


import streamlit as st

st.set_page_config(page_title="Brand Knowledge Assistant", page_icon="🧵")
st.title("🧵 Brand Knowledge Assistant")
st.caption("Ask anything about the brand — policies, tables, FAQs, and more.")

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