import gradio as gr
from gpt4all import GPT4All
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import os

# --- 1. CONFIGURATION ---
# Adjust these paths if needed based on where your folders actually are
DB_FAISS_PATH = "vector_db/db_faiss" 
MODEL_FOLDER = "models/"
MODEL_FILENAME = "Meta-Llama-3-8B-Instruct-Q4_K_M.gguf"

# --- 2. LOAD MEMORY ---
def get_vector_store():
    print("Loading memory...")
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2',
                                       model_kwargs={'device': 'cpu'})
    # We use allow_dangerous_deserialization=True because we created the DB ourselves
    db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    return db

# --- 3. LOAD BRAIN (Fixed Pathing) ---
print("Loading Llama 3 Engine...")
# We explicitly separate the folder and the filename
model = GPT4All(
    model_name=MODEL_FILENAME, 
    model_path=MODEL_FOLDER, 
    allow_download=False, 
    device='cpu'
)

# --- 4. LAWYER BOT LOGIC ---
def lawyer_bot(user_input):
    vector_store = get_vector_store()
    
    # Retrieve Context
    docs = vector_store.similarity_search(user_input, k=2)
    context_text = "\n\n".join([doc.page_content for doc in docs])

    # Construct the Prompt
    system_prompt = """
    You are a Senior Strategic Defense Lawyer in India.
    Structure your answer exactly like this:
    1. **The Law:** Explain the Article/Section simply.
    2. **Analysis:**
       * **Police Fault:** What procedure did they violate?
       * **Your Fault:** Did the user make a mistake?
    3. **Counter-Script:** 2 bold sentences to say to the police.
    4. **Action Plan:** 3 immediate steps.
    """

    full_prompt = f"""
    <|begin_of_text|><|start_header_id|>system<|end_header_id|>
    {system_prompt}
    <|eot_id|><|start_header_id|>user<|end_header_id|>
    Context: {context_text}
    
    Situation: {user_input}
    <|eot_id|><|start_header_id|>assistant<|end_header_id|>
    """

    print("Thinking... (Generating answer)")
    
    # --- THE FIX: REMOVED 'stop' argument ---
    # We generate the text freely.
    response = model.generate(
        full_prompt, 
        max_tokens=1000, 
        temp=0.7
    )
    
    # --- MANUAL CLEANUP ---
    # Since we removed the stop button, the AI might repeat itself.
    # We use Python to manually cut off anything after the first answer.
    
    # 1. Stop at the next user turn
    if "<|start_header_id|>" in response:
        response = response.split("<|start_header_id|>")[0]
    
    # 2. Stop at the end of turn token (if visible)
    if "<|eot_id|>" in response:
        response = response.split("<|eot_id|>")[0]
        
    print("✅ DONE!")
    return response

# --- 5. INTERFACE ---
with gr.Blocks() as interface:
    gr.Markdown("# ⚖️ AI Strategic Legal Advisor")
    
    with gr.Row():
        with gr.Column(scale=1):
            user_input = gr.Textbox(
                label="Describe the Incident",
                placeholder="E.g., I was arrested without being told why...",
                lines=5
            )
            submit_btn = gr.Button("Get Strategic Advice", variant="primary")
            
        with gr.Column(scale=2):
            output_box = gr.Textbox(
                label="Strategic Analysis & Action Plan",
                lines=25,
                max_lines=40
            )

    submit_btn.click(fn=lawyer_bot, inputs=user_input, outputs=output_box)

if __name__ == "__main__":
    interface.launch()