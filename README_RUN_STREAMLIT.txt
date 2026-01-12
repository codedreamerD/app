STREAMLIT DASHBOARD (GOOGLE-LIKE) — KosSearch

1) Struktur folder:
- app.py
- requirements.txt
- data/Dataset_ReviewKos_v1.csv

2) Install (disarankan pakai venv):
   python -m venv .venv
   .venv\Scripts\activate     (Windows)
   source .venv/bin/activate   (Mac/Linux)
   pip install -r requirements.txt

3) Run:
   streamlit run app.py

UI:
- Home mirip Google: logo + search box.
- Results page: kartu hasil (title, meta, cosine score, snippet/summary).
- Sidebar: Top-K, jumlah kalimat ringkasan, cek inverted index, dan feature selection.
