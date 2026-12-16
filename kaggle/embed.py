# Embed the masked sentences, titles and abstracts listed in texts.json on a GPU.
import glob, json
import numpy as np, sentence_transformers, torch
from sentence_transformers import SentenceTransformer
path = glob.glob('/kaggle/input/**/texts.json', recursive=True)[0]
texts = json.load(open(path))
model = SentenceTransformer('BAAI/bge-small-en-v1.5', device='cuda' if torch.cuda.is_available() else 'cpu')
vectors = model.encode(texts, batch_size=256, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
np.savez('embeddings-cache.npz', texts=np.array(texts), vectors=vectors.astype(np.float32))
json.dump(dict(n=len(texts), dim=int(vectors.shape[1]), device=str(model.device),
               sentence_transformers=sentence_transformers.__version__, torch=torch.__version__,
               max_seq_length=model.max_seq_length), open('versions.json', 'w'))
print(open('versions.json').read())
