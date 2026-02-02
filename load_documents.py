from pypdf import PdfReader
import os

def load_documents(doc_path):
    """
    Loads all PDF files from the given path and extracts text.
    Returns a list of strings, each representing a document.
    """
    documents = []

    if os.path.isdir(doc_path):
        for file_name in os.listdir(doc_path):
            if file_name.endswith(".pdf"):
                file_path = os.path.join(doc_path, file_name)
                reader = PdfReader(file_path)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                documents.append(text)
    else:
        raise Exception(f"{doc_path} is not a valid directory")

    return documents

if __name__ == "__main__":
    docs = load_documents("../data/documents")
    print(f"Loaded {len(docs)} documents.")
