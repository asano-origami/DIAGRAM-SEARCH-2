import faiss
import numpy as np
import pickle
import os
import tempfile
import shutil

class Indexer:
    def __init__(self, index_dir, dimension=512):
        self.index_dir = index_dir
        self.index_path = os.path.join(index_dir, "vector.index")
        self.meta_path = os.path.join(index_dir, "metadata.pkl")
        self.metadata = []
        self.dimension = dimension
        
        os.makedirs(index_dir, exist_ok=True)
        
        if os.path.exists(self.index_path) and os.path.exists(self.meta_path):
            print(f"Loading index from {index_dir}...")
            # Workaround for FAISS non-ASCII path issue on Windows:
            # Copy to a temporary file with safe ASCII path, load from there.
            fd, tmp_path = tempfile.mkstemp(suffix=".index")
            os.close(fd)
            try:
                shutil.copy2(self.index_path, tmp_path)
                self.index = faiss.read_index(tmp_path)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                    
            with open(self.meta_path, "rb") as f:
                self.metadata = pickle.load(f)
        else:
            print(f"Creating new index (dim={dimension})...")
            # IndexFlatIP uses Inner Product (Cosine Sim if vectors normalized)
            self.index = faiss.IndexFlatIP(self.dimension)

    def add(self, embeddings: np.ndarray, metas: list):
        """
        Add batch of embeddings and metadata.
        embeddings: (N, dim) numpy array
        metas: list of N dicts
        """
        if len(embeddings) == 0:
            return
            
        embeddings = embeddings.astype('float32')
        
        # Verify dimension
        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension mismatch: {embeddings.shape[1]} vs {self.dimension}")
        
        self.index.add(embeddings)
        self.metadata.extend(metas)

    def save(self):
        print(f"Saving index to {self.index_dir}...")
        
        # Workaround for FAISS non-ASCII path issue on Windows:
        # Write to a temp file first, then move it.
        fd, tmp_path = tempfile.mkstemp(suffix=".index")
        os.close(fd)
        
        try:
            faiss.write_index(self.index, tmp_path)
            # Safe move
            if os.path.exists(self.index_path):
                os.remove(self.index_path)
            shutil.move(tmp_path, self.index_path)
        except Exception as e:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise e

        # Pickle metadata (Python's native open handles utf-8 paths fine)
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.metadata, f)
            
    def search(self, query_vector: np.ndarray, k=5):
        """
        Search for top k similar items.
        query_vector: (dim,) or (1, dim)
        """
        query_vector = query_vector.astype('float32').reshape(1, -1)
        
        D, I = self.index.search(query_vector, k)
        
        results = []
        for dist, idx in zip(D[0], I[0]):
            if idx != -1 and idx < len(self.metadata):
                res = self.metadata[idx].copy()
                res['score'] = float(dist)
                results.append(res)
        return results

    def clear(self):
        self.index = faiss.IndexFlatIP(self.dimension)
        self.metadata = []
        if os.path.exists(self.index_path):
            try:
                os.remove(self.index_path)
            except OSError:
                pass
        if os.path.exists(self.meta_path):
            try:
                os.remove(self.meta_path)
            except OSError:
                pass
