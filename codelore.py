import os
import sys
import pickle
from pathlib import Path
from sentence_transformers import SentenceTransformer
import faiss
from tqdm import tqdm
from rich import print
from rich.prompt import Prompt

model = SentenceTransformer("all-MiniLM-L6-v2")

class CodeIndexer:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.index = None
        self.file_snippets = []
        self.id_to_snippet = {}

    def extract_code_snippets(self):
        for file in self.folder.rglob("*.*"):
            if file.suffix in [".py", ".js", ".cpp", ".java", ".ts", ".cs"]:
                try:
                    with open(file, "r", encoding="utf-8") as f:
                        lines = f.readlines()
                    for i in range(0, len(lines), 10):
                        snippet = "".join(lines[i:i+10])
                        self.file_snippets.append((file, i, snippet))
                except:
                    continue

    def embed_and_index(self):
        if not self.file_snippets:
            print("[red]No code snippets found.")
            return
        snippets = [s[2] for s in self.file_snippets]
        embeddings = model.encode(snippets, show_progress_bar=True)
        dim = embeddings[0].shape[0]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)
        for idx, meta in enumerate(self.file_snippets):
            self.id_to_snippet[idx] = meta

    def save(self, path="index.pkl"):
        with open(path, "wb") as f:
            pickle.dump((self.index, self.id_to_snippet), f)
        print("[green]Index saved.")

    def load(self, path="index.pkl"):
        with open(path, "rb") as f:
            self.index, self.id_to_snippet = pickle.load(f)
        print("[green]Index loaded.")

    def query(self, text, k=5):
        embedding = model.encode([text])
        D, I = self.index.search(embedding, k)
        results = []
        for idx in I[0]:
            file, line, snippet = self.id_to_snippet.get(idx, ("", "", ""))
            results.append((file, line, snippet.strip()))
        return results

def main():
    print("[bold cyan]CodeLoreSearch - Semantic Code Search Engine[/bold cyan]")
    mode = Prompt.ask("Choose mode", choices=["index", "search"])
    indexer = CodeIndexer(".")

    if mode == "index":
        print("Extracting and indexing code...")
        indexer.extract_code_snippets()
        indexer.embed_and_index()
        indexer.save()

    elif mode == "search":
        indexer.load()
        while True:
            query = Prompt.ask("🔍 Search query (or 'exit')")
            if query.lower() == "exit":
                break
            results = indexer.query(query)
            for path, line, snippet in results:
                print(f"[yellow]{path}[/yellow]:{line}\n{snippet}\n")

if __name__ == "__main__":
    main()
