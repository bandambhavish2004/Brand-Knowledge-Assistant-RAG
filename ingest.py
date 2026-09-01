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