from langchain_community.document_loaders import Docx2txtLoader
from docx import Document

loader = Docx2txtLoader(file_path = '/workspaces/Brand-Knowledge-Assistant-RAG/vastraa_heritage_brand_doc (1).docx')
documents = loader.load()
print(len(documents))

dox_doc = Document('/workspaces/Brand-Knowledge-Assistant-RAG/vastraa_heritage_brand_doc (1).docx')
structured_tables = []
for table in dox_doc.tables:
    header = [cell.text.strip() for cell in table.rows[0].cells ]
    for row in table.rows[1:]:
        row_data = dict(zip(header , [cell.text.strip() for cell in row.cells]))
        structured_tables.append(row_data)

print(structured_tables)

