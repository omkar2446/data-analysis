from flask import Flask, request, render_template, jsonify, send_file
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
GRAPH_FOLDER = "static/graphs"
PDF_PATH = "static/graphs/report.pdf"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(GRAPH_FOLDER, exist_ok=True)

data_store = {"df": None, "graphs": []}

# ================= HOME =================
@app.route("/")
def home():
    return render_template("index.html")

# ================= UPLOAD =================
@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("file")
    if not file:
        return {"error": "No file"}

    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    if file.filename.endswith(".csv"):
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path)

    data_store["df"] = df

    return {
        "message": "File uploaded",
        "rows": len(df),
        "columns": list(df.columns)
    }

# ================= GRAPH GENERATION =================
@app.route("/graphs")
def graphs():
    df = data_store.get("df")
    if df is None:
        return {"error": "No data"}

    for f in os.listdir(GRAPH_FOLDER):
        os.remove(os.path.join(GRAPH_FOLDER, f))

    graphs = []
    num_cols = df.select_dtypes(include="number").columns

    for col in num_cols[:2]:
        plt.figure()
        df[col].plot(kind="hist", bins=20)
        plt.title(f"{col} Distribution")
        path = f"{GRAPH_FOLDER}/{col}_hist.png"
        plt.savefig(path)
        plt.close()
        graphs.append(path)

    if len(num_cols) >= 2:
        plt.figure(figsize=(6, 4))
        sns.heatmap(df[num_cols].corr(), annot=True)
        path = f"{GRAPH_FOLDER}/correlation.png"
        plt.savefig(path)
        plt.close()
        graphs.append(path)

    data_store["graphs"] = graphs

    return {"graphs": graphs}

# ================= PDF DOWNLOAD =================
@app.route("/download-pdf")
def download_pdf():
    c = canvas.Canvas(PDF_PATH, pagesize=A4)
    width, height = A4

    y = height - 40
    c.setFont("Helvetica", 12)
    c.drawString(50, y, "AI Data Analysis Report")
    y -= 40

    for img in data_store["graphs"]:
        c.drawImage(img, 50, y - 250, width=400, height=250)
        y -= 300
        if y < 100:
            c.showPage()
            y = height - 40

    c.save()
    return send_file(PDF_PATH, as_attachment=True)

# ================= AI CHAT =================
@app.route("/ask", methods=["POST"])
def ask():
    df = data_store.get("df")
    q = request.json.get("question", "").lower()

    if df is None:
        return {"answer": "Upload data first"}

    for col in df.columns:
        if col.lower() in q:
            return {
                "answer":
                f"Column '{col}' has avg={df[col].mean():.2f}, "
                f"min={df[col].min()}, max={df[col].max()}"
            }

    return {"answer": "I couldn't understand. Try asking about a column."}

# ================= AI EXPLANATION =================
@app.route("/explain")
def explain():
    df = data_store.get("df")
    if df is None:
        return {"explanation": "Upload data first"}

    explanation = f"""
Dataset contains {len(df)} rows and {len(df.columns)} columns.
Numeric columns show variation and trends.
Graphs show distribution and correlation.
Higher values indicate stronger impact.
"""

    return {"explanation": explanation}

# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)
