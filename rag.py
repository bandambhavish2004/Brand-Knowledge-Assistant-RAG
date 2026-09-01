# Now stroring the data in the vector database
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from ingest import chunk_file
import json
file_path = '/workspaces/Brand-Knowledge-Assistant-RAG/vastraa_heritage_brand_doc (1).docx'

vector_db_docs, tables =  chunk_file(file_path)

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