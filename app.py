from flask import Flask, render_template, jsonify
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import GaussianNB
import numpy as np

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/run")
def run_model():
    dataset = fetch_olivetti_faces()
    X = dataset.data
    y = dataset.target

    clf = GaussianNB()
    results = []
    for k in (5, 10):
        scores = cross_val_score(clf, X, y, cv=k, scoring="accuracy", n_jobs=-1)
        results.append({
            "k": k,
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "scores": [float(s) for s in scores]
        })

    return jsonify(results)

@app.route("/samples")
def samples():
    dataset = fetch_olivetti_faces()
    imgs = dataset.images[:8]
    return jsonify({
        "images": [img.tolist() for img in imgs]
    })

if __name__ == "__main__":
    app.run(debug=True)
