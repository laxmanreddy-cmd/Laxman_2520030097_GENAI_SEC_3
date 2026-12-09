"""
Experiment 10 (web version) â€“ BERT vs DistilGPT-2 vs Flan-T5 behind one FastAPI server.

Run:   uvicorn app:app --reload #Program that runs the web server
Open:  http://127.0.0.1:8000        (web page)
       http://127.0.0.1:8000/docs   (automatic API docs â€“ try the endpoints here)
"""
import time
from pathlib import Path
from fastapi import FastAPI #Create the web application
from fastapi.responses import FileResponse #Display the HTML page
from pydantic import BaseModel #Validate input
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from typing import Optional

app = FastAPI(title="Exp 10 Â· Three Transformer families Â· DSA tutor")

# ---- load each model ONCE when the server starts (not on every request) ----
print("Loading models ...")
bert = pipeline("fill-mask", model="bert-base-uncased") #The data structure that uses LIFO order is a [MASK].
gpt2 = pipeline("text-generation", model="distilgpt2") #pretrained models available through Hugging Face.
flan_tok = AutoTokenizer.from_pretrained("google/flan-t5-small")
flan_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
print("Models ready.")

GOLDEN = [
    {"question": "Which data structure uses LIFO order?", "expected": "stack",
     "cloze": "The data structure that uses LIFO order is a [MASK].",
     "stem": "The data structure that uses LIFO order is a"},
    {"question": "Which data structure uses FIFO order?", "expected": "queue",
     "cloze": "The data structure that uses FIFO order is a [MASK].",
     "stem": "The data structure that uses FIFO order is a"},
    {"question": "Which search halves a sorted array at every step?", "expected": "binary",
     "cloze": "The search that halves a sorted array at every step is [MASK] search.",
     "stem": "The search that halves a sorted array at every step is called"},
    {"question": "Which graph traversal uses a queue?", "expected": "breadth",
     "cloze": "The graph traversal that uses a queue is [MASK]-first search.",
     "stem": "The graph traversal that uses a queue is called"},
    {"question": "A function that calls itself is called what?", "expected": "recursive",
     "cloze": "A function that calls itself is called a [MASK] function.",
     "stem": "A function that calls itself is called a"},
]


def timed(fn, *args):   #Measuring execution time
    t0 = time.time()
    out = fn(*args)
    return out, round((time.time() - t0) * 1000)
#Suppose a model starts processing at 10:00:00 and finishes at 10:00:01.
#Execution time = 1 second = 1000 milliseconds.

def run_bert(cloze): # cloze means a sentence containing a missing word.
    out = bert(cloze, top_k=3)
    return [{"token": o["token_str"].strip(), "p": round(o["score"], 3)} for o in out]
#.strip() removes unnecessary spaces at the beginning and end.


def run_gpt2(stem, max_new_tokens=25):
    text = gpt2(stem, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=gpt2.tokenizer.eos_token_id)[0]["generated_text"]
    return text[len(stem):].strip()


def run_flan(prompt, max_new_tokens=40):
    ids = flan_tok(prompt, return_tensors="pt")
    out = flan_model.generate(**ids, max_new_tokens=max_new_tokens)
    return flan_tok.decode(out[0], skip_special_tokens=True)


class CompareIn(BaseModel):
    bert_text: str                     # for BERT (encoder): a sentence with [MASK]
    text: str                          # for GPT-2 and Flan-T5: a question or a sentence start
    context: Optional[str] = None  # optional facts given to all models         # optional facts given to all models


@app.get("/")
def home():
    return FileResponse(Path(__file__).resolve().parent / "static" / "index.html") #This sends the HTML file to the browser.


@app.post("/compare")
def compare(body: CompareIn): #Defines an API endpoint /compare: Endpoint name.
    #body: Contains user input.
    #CompareIn: Defines the expected input format.

    """BERT gets its own [MASK] sentence; GPT-2 and Flan-T5 share one question or sentence start."""
    ctx = (body.context or "").strip()
    text = body.text.strip()

    bert_in = f"{ctx} {body.bert_text}".strip()
    if text.endswith("?"):                              # a question
        gpt2_in = f"{ctx} Question: {text}\nAnswer:".strip()
        flan_in = f"Context: {ctx}\nQuestion: {text}" if ctx else text
    else:                                               # a sentence start or instruction
        gpt2_in = f"{ctx} {text}".strip()
        flan_in = f"Context: {ctx}\n{text}" if ctx else text

    result = {"inputs": {"bert": bert_in, "gpt2": gpt2_in, "flan": flan_in}}
    if "[MASK]" in bert_in:
        result["bert"], result["bert_ms"] = timed(run_bert, bert_in)
    else:
        result["bert"], result["bert_ms"] = [{"token": "Add [MASK] to the BERT sentence", "p": 0}], 0
    result["gpt2"], result["gpt2_ms"] = timed(run_gpt2, gpt2_in)
    result["flan"], result["flan_ms"] = timed(run_flan, flan_in)
    return result


@app.get("/golden")
def golden():
    """Run the mini golden set and score each model (first answer == expected)."""
    rows, score = [], {"bert": 0, "gpt2": 0, "flan": 0}
    for g in GOLDEN:
        b = run_bert(g["cloze"])[0]["token"]
        c = run_gpt2(g["stem"], 12)
        gp = c.split()[0].strip(".,") if c else ""
        f = run_flan(f"Answer the question in one word: {g['question']}", 10).split()
        f = f[0].strip(".,") if f else ""
        hits = {k: v.lower().startswith(g["expected"]) for k, v in [("bert", b), ("gpt2", gp), ("flan", f)]}
        for k in score:
            score[k] += hits[k]
        rows.append({"question": g["question"], "expected": g["expected"],
                     "bert": b, "gpt2": gp, "flan": f, "hits": hits})

        """
        {
    "question": "Which data structure uses LIFO order?",
    "expected": "stack",
    "bert": "stack",
    "gpt2": "stack",
    "flan": "Stack",
    "hits": {
        "bert": True,
        "gpt2": True,
        "flan": True
    }
}
"""
    return {"rows": rows, "score": score, "total": len(GOLDEN)}


# Lets you start the server with:  python app.py   (same as: uvicorn app:app)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

