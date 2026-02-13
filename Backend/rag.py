import os
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from pymongo import MongoClient

# Load environment variables
load_dotenv()

mongo_uri = os.getenv("MONGO_URI")
groq_api_key = os.getenv("GROQ_API_KEY")

mongo_client = MongoClient(mongo_uri)
db = mongo_client["major_project"]
collection = db["docembeddings"]

model = SentenceTransformer("all-MiniLM-L6-v2")
groq_client = Groq(api_key=groq_api_key)

def ask(question):
    query_emb = model.encode(question).tolist()
    
    pipeline = [
        {
            "$vectorSearch": {
                "index": "vector_index",
                "path": "embedding",
                "queryVector": query_emb,
                "numCandidates": 50,
                "limit":10
            }
        }
    ]
    
    results = list(collection.aggregate(pipeline))
    context = "\n\n".join([d["text"] for d in results])
    
    prompt = f"""
    Use the following context to answer the question about 300 words:

    Context:
    {context}

    Question: {question}
    """
  
    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )
    
    return response.choices[0].message.content