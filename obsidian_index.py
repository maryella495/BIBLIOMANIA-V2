import html
import re
from pathlib import Path
from typing import Any, cast

try:
  import gradio as gr  # pyright: ignore[reportMissingImports]
  HAS_GRADIO = True
except Exception:
  gr: Any = None
  HAS_GRADIO = False

try:
  import pandas as pd  # pyright: ignore[reportMissingModuleSource]
  HAS_PANDAS = True
except Exception:
  pd: Any = None
  HAS_PANDAS = False

try:
  from sentence_transformers import SentenceTransformer  # pyright: ignore[reportMissingImports]
  HAS_SENT_TRANS = True
except Exception:
  SentenceTransformer: Any = None
  HAS_SENT_TRANS = False

try:
  from langchain_chroma import Chroma  # pyright: ignore[reportMissingImports]
  HAS_CHROMA = True
except Exception:
  Chroma: Any = None
  HAS_CHROMA = False

# ===================================================
# LOCAL SEMANTIC EMBEDDING ENGINE SPECIFICATION
# ===================================================
class LocalEmbeddings:
  def __init__(self, model_name='all-MiniLM-L6-v2'):
    sentence_transformer = SentenceTransformer
    if sentence_transformer is None:
      raise ImportError("sentence_transformers is required for LocalEmbeddings")
    self.model = sentence_transformer(model_name)

  def embed_documents(self, texts):
    return self.model.encode(texts, show_progress_bar=False).tolist()

  def embed_query(self, text):
    return self.model.encode([text], show_progress_bar=False).tolist()[0]

APP_DIR = Path(__file__).parent
DATA_FILES = [
  Path("ml_models/3_semantic_search/books_with_categories_genre_and_emotion.csv"),
  Path("ml_models/2_genre_classifier/books_with_categories_and_genre.csv"),
  Path("ml_models/1_binary_classifier/cleaned_books_dataset_binary_category.csv"),
  Path("data/preprocessed/cleaned_books_dataset.csv"),
  Path("books_with_categories_genre_and_emotion.csv"),
  Path("books_with_categories_and_genre.csv"),
  Path("cleaned_books_dataset_binary_category.csv"),
  Path("cleaned_books_dataset.csv"),
]
EMOTION_COLUMNS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]


def clean_text(value, fallback="Unknown"):
  pandas_module = pd
  if pandas_module is None:
    text = str(value).strip()
    if not text or text.lower() == "nan":
      return fallback
    return text
  if pandas_module.isna(value):
    return fallback
  text = str(value).strip()
  if not text or text.lower() == "nan":
    return fallback
  return text


def load_dataset():
  if not HAS_PANDAS:
    class _EmptyDF:
      def __init__(self):
        self.attrs = {"source_file": "No CSV found"}
        self.empty = True
        self.columns = []
        self.index = []
      def copy(self):
        return self
      def __getitem__(self, key):
        return self
      def __getattr__(self, name):
        return self
      def dropna(self):
        return self
      def fillna(self, *args, **kwargs):
        return self
      def astype(self, *args, **kwargs):
        return self
      def apply(self, *args, **kwargs):
        return self
      def isin(self, *args, **kwargs):
        return self
      def to_numpy(self):
        return []
      def max(self):
        return 0
      def idxmax(self, *args, **kwargs):
        return ""
      def iterrows(self):
        return iter(())
      def __repr__(self):
        return "<Empty DataFrame (pandas not installed)>"

    return _EmptyDF()

  for file_name in DATA_FILES:
    file_path = APP_DIR / file_name
    if file_path.exists():
      df = pd.read_csv(file_path)
      df.attrs["source_file"] = file_name
      return df
  empty = pd.DataFrame()
  empty.attrs["source_file"] = "No CSV found"
  return empty


BOOKS_DF: Any = load_dataset()
SOURCE_FILE = BOOKS_DF.attrs.get("source_file", "No CSV found")


# ===================================================
# ATTACH PERSISTENT CHROMADB INSTANT DISK READER
# ===================================================
embedding_model = None
db_books = None
chroma_path = APP_DIR / "chroma_db"

if HAS_SENT_TRANS:
  try:
    embedding_model = LocalEmbeddings('all-MiniLM-L6-v2')
  except Exception:
    embedding_model = None

if HAS_CHROMA and HAS_SENT_TRANS and chroma_path.exists() and not getattr(BOOKS_DF, "empty", True):
  try:
    db_books = Chroma(
      persist_directory=str(chroma_path),
      embedding_function=embedding_model,
    )
    print("✅ Successfully linked Gradio Application to persistent Vector Store.")
  except Exception:
    db_books = None
    print("⚠️ Could not initialize Chroma vector store. Falling back to keyword ranking.")
else:
  db_books = None
  if not chroma_path.exists():
    print("⚠️ 'chroma_db' folder not found. Falling back to legacy keyword ranking.")


def dropdown_values(column):
    if BOOKS_DF.empty or column not in BOOKS_DF.columns:
        return ["All"]
    values = sorted(v for v in BOOKS_DF[column].dropna().astype(str).unique() if v.strip())
    return ["All"] + values


COLLECTIONS = dropdown_values("simple_categories_binary")
GENRES = dropdown_values("genre")
MOODS = ["All"] + [column.title() for column in EMOTION_COLUMNS if column in BOOKS_DF.columns]
EMOTION_ALIASES = {
    "angry": "anger",
    "anger": "anger",
    "disgust": "disgust",
    "disgusted": "disgust",
    "fear": "fear",
    "scary": "fear",
    "afraid": "fear",
    "joy": "joy",
    "happy": "joy",
    "happiness": "joy",
    "neutral": "neutral",
    "sad": "sadness",
    "sadness": "sadness",
    "surprise": "surprise",
    "surprising": "surprise",
}


def book_cover_html(row):
    title = html.escape(clean_text(row.get("title"), "Untitled"))
    author = html.escape(clean_text(row.get("authors")))
    thumb = clean_text(row.get("thumbnail"), "")
    if thumb.startswith("http"):
        return f'<img src="{html.escape(thumb)}" alt="{title} book cover" loading="lazy">'

    initials = "".join(part[:1] for part in re.split(r"\s+", title)[:2]).upper() or "BI"
    return f"""
    <div class="cover-fallback" aria-label="{title}">
      <span>{html.escape(initials)}</span>
      <small>{author}</small>
    </div>
    """


def dominant_emotion_key(row):
    available = [column for column in EMOTION_COLUMNS if column in row.index]
    if not available:
        return ""

    scores = pd.to_numeric(row[available], errors="coerce").fillna(0)
    if scores.empty or scores.max() <= 0:
        return ""
    return scores.idxmax()


def dominant_emotion_series(df):
    available = [column for column in EMOTION_COLUMNS if column in df.columns]
    if not available or df.empty:
        return pd.Series("", index=df.index)

    scores = df[available].apply(pd.to_numeric, errors="coerce").fillna(0)
    return scores.idxmax(axis=1).where(scores.max(axis=1) > 0, "")


def dominant_emotion(row):
    emotion = dominant_emotion_key(row)
    return emotion.title() if emotion else "Unknown"


def render_cards(rows):
    if rows.empty:
        return '<div class="empty">No matching books found. Try a broader search.</div>'

    cards = []
    for idx, (_, row) in enumerate(rows.iterrows()):
        title = html.escape(clean_text(row.get("title"), "Untitled"))
        authors = html.escape(clean_text(row.get("authors")))
        genre = html.escape(clean_text(row.get("genre", row.get("categories")), "Uncategorized"))
        collection = html.escape(clean_text(row.get("simple_categories_binary"), "All"))
        rating = html.escape(clean_text(row.get("average_rating"), "Not rated"))
        pages = html.escape(clean_text(row.get("num_pages"), ""))
        emotion = html.escape(dominant_emotion(row))
        
        full_description = html.escape(clean_text(row.get("description", row.get("cleaned_description")), "No description available."))
        
        pages_text = f"<span>{pages} pages</span>" if pages and pages != "Unknown" else ""
        emotion_text = f'<span class="emotion-badge">{emotion}</span>' if emotion != "Unknown" else ""
        
        modal_id = f"book-modal-{idx}"
        cover_element = book_cover_html(row)
        
        if len(full_description) > 160:
            preview_text = full_description[:150]
            description_html = f"""
            <p class="description">
                {preview_text}... 
                <button class="see-more-link" onclick="document.getElementById('{modal_id}').showModal()">See More</button>
            </p>
            """
        else:
            description_html = f'<p class="description">{full_description}</p>'

        cards.append(
            f"""
            <article class="book-card">
              <div class="book-cover">{cover_element}</div>
              <div class="book-body">
                <div class="book-kicker">{collection} / {genre}</div>
                <h3>{title}</h3>
                <p class="author">{authors}</p>
                {description_html}
                <div class="book-meta">
                  <span>Rating {rating}</span>
                  {pages_text}
                  {emotion_text}
                </div>
              </div>
            </article>

            <dialog id="{modal_id}" class="premium-book-dialog" onclick="if(event.target===this) this.close()">
              <div class="modal-card-wrapper">
                <button class="modal-close-btn" onclick="document.getElementById('{modal_id}').close()">&times;</button>
                <div class="modal-grid-layout">
                  <div class="modal-cover-sidebar">{cover_element}</div>
                  <div class="modal-main-content">
                    <div class="book-kicker">{collection} / {genre}</div>
                    <h2>{title}</h2>
                    <p class="modal-author-sub">By {authors}</p>
                    <div class="modal-meta-badges">
                      <span class="badge">★ Rating {rating}</span>
                      {f'<span class="badge">{pages} Pages</span>' if pages and pages != "Unknown" else ''}
                      {f'<span class="badge emotion-badge">{emotion}</span>' if emotion != "Unknown" else ''}
                    </div>
                    <hr class="modal-divider">
                    <h4 class="modal-section-heading">Synopsis</h4>
                    <div class="modal-description-scrollbox">
                      <p>{full_description}</p>
                    </div>
                  </div>
                </div>
              </div>
            </dialog>
            """
        )
    return '<div class="results-grid">' + "\n".join(cards) + "</div>"


def rank_books(query, collection, genre, mood, minimum_rating):
  if BOOKS_DF.empty:
    return BOOKS_DF

  df = BOOKS_DF.copy()

  if db_books is not None and query.strip():
    recs = db_books.similarity_search(query, k=250)
    vector_isbns = []
    for i in range(len(recs)):
      try:
        content = recs[i].page_content.strip('"').strip()
        if not content:
          continue
        words = content.split()
        if len(words) > 0:
          clean_isbn = int(float(words[0].strip()))
          if clean_isbn not in vector_isbns:
            vector_isbns.append(clean_isbn)
      except (ValueError, IndexError):
        continue

    df["isbn_lookup"] = df["isbn13"].apply(lambda x: int(float(x)) if pd.notnull(x) else 0)
    mask = df["isbn_lookup"].isin(vector_isbns)
    df = df.loc[mask].copy()

    order_idx = df["isbn_lookup"].apply(lambda x: vector_isbns.index(x)).to_numpy().argsort()
    df = df.iloc[order_idx].drop(columns=["isbn_lookup"])

  elif query.strip():
    score = pd.Series(0.0, index=df.index)
    terms = [term.lower() for term in re.findall(r"[\w']+", query or "") if len(term) > 1]
    text_terms = [term for term in terms if term not in EMOTION_ALIASES]

    if text_terms:
      fields = ["title", "authors", "genre", "description"]
      avail = [f for f in fields if f in df.columns]
      haystack = df[avail].fillna("").astype(str).apply(" ".join, axis=1).str.lower().astype(str)
      score = pd.Series(0.0, index=df.index, dtype=float)
      for term in text_terms:
        matches = haystack.str.contains(re.escape(term), regex=True).astype(float)
        score = score.add(matches, fill_value=0.0)
      df = df.loc[score > 0].copy()

  if collection != "All" and "simple_categories_binary" in df.columns:
    df = df.loc[df["simple_categories_binary"].fillna("").astype(str).str.lower() == collection.lower()]

  if genre != "All" and "genre" in df.columns:
    df = df.loc[df["genre"].fillna("").astype(str).str.lower() == genre.lower()]

  if minimum_rating and "average_rating" in df.columns:
    ratings = pd.to_numeric(df["average_rating"], errors="coerce").fillna(0)  # type: ignore
    df = df.loc[ratings >= float(minimum_rating)]

  if mood != "All" and mood.lower() in df.columns and not df.empty:
    dominant = dominant_emotion_series(df)
    df = df.loc[dominant.isin([mood.lower()])]

  return df


def search_books(query, collection, genre, mood, max_display):
    ranked = rank_books(query, collection, genre, mood, minimum_rating=0)
    total_found = len(ranked)
    
    if total_found > 0:
        counter_html = f'<div class="header-inline-wrapper"><h2 class="section-title">Recommendations</h2><span class="results-counter">Found {total_found} matching books</span></div>'
    else:
        counter_html = '<div class="header-inline-wrapper"><h2 class="section-title">Recommendations</h2><span class="results-counter error-color">No books found</span></div>'
    
    html_output = render_cards(ranked.head(max_display))
    button_visibility = gr.update(visible=total_found > max_display)
    
    return html_output, button_visibility, counter_html


def load_more_books(query, collection, genre, mood, current_max):
    new_max = current_max + 6
    html_output, button_visibility, counter_text = search_books(query, collection, genre, mood, new_max)
    return html_output, new_max, button_visibility, counter_text


def featured_books():
    ranked = rank_books("", "All", "All", "All", 0)
    return render_cards(ranked.head(6))


CUSTOM_CSS = """
:root {
  --ink:#f7efe5;
  --paper:#090b0f;
  --muted:#b9aa98;
  --line:rgba(255,255,255,.14);
  --panel:#151a20;
  --panel-2:#101318;
  --accent:#d8a24b;
  --accent-2:#78b8a5;
  --accent-3:#c86f54;
  --field:#0d1117;
  --shadow:0 22px 70px rgba(0, 0, 0, .42);
}

/* ===================================================================
   FORCE FULL-WIDTH OVERRIDES ACROSS ALL GRADIO WRAPPER COMPONENTS
   =================================================================== */
html, body, #root, .gradio-container, .main, .app, .wrap, .contain {
  background:var(--paper) !important;
  color:var(--ink) !important;
  font-family:Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  max-width: 100% !important;
  width: 100% !important;
}

body {
  min-height:100vh;
  margin: 0 !important;
  padding: 0 !important;
  background:
    radial-gradient(circle at 18% 0%, rgba(216,162,75,.16), transparent 34%),
    radial-gradient(circle at 88% 12%, rgba(120,184,165,.12), transparent 32%),
    linear-gradient(180deg, #090b0f 0%, #11151b 58%, #090b0f 100%) !important;
}

.gradio-container,
.gradio-container .main,
.gradio-container .app,
.gradio-container .wrap,
.gradio-container .contain,
.gradio-container .compact,
.gradio-container .form {
  width: 100% !important;
  max-width: 100% !important;
  margin-left: 0 !important;
  margin-right: 0 !important;
}

.gradio-container {
  padding: 24px !important;
  box-sizing: border-box !important;
  min-height:100vh !important;
  background:transparent !important;
}

.prose, .markdown, .gr-form, .gr-box, .block, .input-container, .form, .panel, .gap {
  border-color:var(--line) !important;
  background:transparent !important;
}

.wrap, .contain, .form {
  background:transparent !important;
}

.gradio-container input,
.gradio-container textarea,
.gradio-container select,
.gradio-container .dropdown-container,
.gradio-container .wrap,
.gradio-container .container {
  background:var(--field) !important;
  color:var(--ink) !important;
  border-color:rgba(255,255,255,.11) !important;
}

.gradio-container input::placeholder,
.gradio-container textarea::placeholder {
  color:rgba(247,239,229,.48) !important;
}

.hero {
  width: 100% !important;
  box-sizing: border-box !important;
  min-height:390px;
  display:grid;
  align-items:center;
  padding:46px;
  border:1px solid rgba(255,255,255,.16);
  border-radius:8px;
  background:
    linear-gradient(90deg, rgba(9,11,15,.94), rgba(9,11,15,.76) 46%, rgba(9,11,15,.26)),
    url("https://images.unsplash.com/photo-1521587760476-6c12a4b040da?auto=format&fit=crop&w=1600&q=80");
  background-size:cover;
  background-position:center;
  box-shadow:var(--shadow);
  overflow:hidden;
}

.eyebrow {
  margin:0 0 12px;
  color:var(--accent);
  font-size:12px;
  font-weight:800;
  letter-spacing:1.8px;
  text-transform:uppercase;
}

.hero h1 {
  max-width:760px;
  margin:0;
  color:var(--ink);
  font-family:Georgia, "Times New Roman", serif;
  font-size:clamp(38px, 6vw, 74px);
  line-height:.98;
  letter-spacing:0;
}

.search-counter-tag {
  color: var(--accent-2) !important;
  font-size: 14px !important;
  font-weight: 600 !important;
  margin-bottom: 16px !important;
  letter-spacing: 0.5px;
}

.header-inline-wrapper {
  display: flex;
  align-items: center;      
  justify-content: space-between; 
  width: 100%;              
  margin: 34px 0 14px;       
}

.header-inline-wrapper .section-title {
  margin: 0 !important;
}

.results-counter {
  font-size: 14px !important;
  font-weight: 600 !important;
  color: var(--accent-2) !important; 
  letter-spacing: 0.5px;
  background: rgba(120, 184, 165, 0.12);
  padding: 6px 16px;          
  border-radius: 999px;       
  white-space: nowrap;        
}

.results-counter.error-color {
  color: var(--accent-3) !important;
  background: rgba(200, 111, 84, 0.12);
}

#search-panel {
  margin-top:22px;
  padding:22px;
  border:1px solid rgba(255,255,255,.14);
  border-radius:8px;
  background:linear-gradient(180deg, rgba(21,26,32,.96), rgba(15,18,23,.96)) !important;
  box-shadow:0 16px 52px rgba(0, 0, 0, .32);
  width: 100% !important;
  box-sizing: border-box !important;
}

#search-panel label, #search-panel .wrap label {
  color:var(--ink) !important;
  font-weight:700 !important;
}

button.primary {
  background:linear-gradient(135deg, #d8a24b, #c86f54) !important;
  border-color:transparent !important;
  color:#101318 !important;
  border-radius:6px !important;
  font-weight:800 !important;
}

button.primary:hover {
  filter:brightness(1.06);
}

.section-title {
  margin:34px 0 14px;
  font-family:Georgia, "Times New Roman", serif;
  font-size:30px;
  line-height:1.1;
  color:#fff4df !important;
}

.results-grid {
  display:grid;
  grid-template-columns:repeat(2, minmax(0, 1fr));
  gap:14px;
  width: 100% !important;
}

.results-grid,
.results-grid * {
  color:inherit;
}

.book-card {
  display:grid;
  grid-template-columns:170px minmax(0, 1fr);
  gap:22px;
  min-height:268px;
  padding:18px;
  border:1px solid var(--line);
  border-radius:8px;
  background:var(--panel);
  color:#f7efe5 !important;
  box-shadow:0 14px 34px rgba(0, 0, 0, .24);
  align-items: start;
}

.book-body {
  display: flex;
  flex-direction: column;
  height: 100%;
}

.description {
  margin: 0;
  color: #f7efe5 !important;
  font-size: 14px;
  line-height: 1.55;
  flex-grow: 1;
}

/* ===================================================================
   MODERN OVERLAY STYLE SEE MORE LINKS & CARD DIALOG COMPONENT
   =================================================================== */
.see-more-link {
  background: none !important;
  border: none !important;
  color: var(--accent) !important;
  font-weight: 700 !important;
  cursor: pointer !important;
  padding: 0 !important;
  font-size: 13px !important;
  text-decoration: underline !important;
  display: inline-block;
  margin-left: 2px;
}

.see-more-link:hover {
  filter: brightness(1.2);
}

/* Native Modal Core Layout Configuration - Premium Widescreen Settings */
.premium-book-dialog {
  border: none !important;
  padding: 0 !important;
  background: transparent !important;
  max-width: 1100px; /* Expanded layout configuration boundary */
  width: 92%;        
  border-radius: 14px;
  box-shadow: var(--shadow);
  overflow: visible;
  position: fixed;
  top: 50%;
  left: 50%;
  transform: translate(-50%, -50%);
  margin: 0;
}

.premium-book-dialog[open] {
  animation: fadeInPop 0.3s cubic-bezier(0.34, 1.56, 0.64, 1) forwards;
}

@keyframes fadeInPop {
  from { opacity: 0; transform: translate(-50%, -46%) scale(0.96); }
  to { opacity: 1; transform: translate(-50%, -50%) scale(1); }
}

.premium-book-dialog::backdrop {
  background: rgba(4, 5, 7, 0.82) !important;
  backdrop-filter: blur(6px) !important;
  -webkit-backdrop-filter: blur(6px) !important;
}

.modal-card-wrapper {
  background: #151a20;
  border: 1px solid rgba(255, 255, 255, 0.16);
  border-radius: 14px;
  padding: 42px; /* Open design breathing margin */
  position: relative;
  color: var(--ink);
}

.modal-close-btn {
  position: absolute;
  top: 14px;
  right: 18px;
  background: transparent !important;
  border: none !important;
  color: var(--muted) !important;
  font-size: 28px !important;
  cursor: pointer !important;
  line-height: 1;
  transition: color 0.2s;
}

.modal-close-btn:hover {
  color: var(--accent-3) !important;
}

.modal-grid-layout {
  display: grid;
  grid-template-columns: 260px 1fr; /* Increased image track viewport blueprint space */
  gap: 40px;                        
  align-items: start;
}

.modal-cover-sidebar {
  width: 260px; 
  border-radius: 8px;
  overflow: hidden;
  box-shadow: 0 12px 36px rgba(0,0,0,0.55);
}

.modal-cover-sidebar img {
  width: 100%;
  display: block;
  object-fit: cover;
}

.modal-cover-sidebar .cover-fallback {
  min-height: 360px;
}

.modal-main-content h2 {
  font-family: Georgia, serif;
  font-size: 32px;
  margin: 6px 0 4px;
  color: #fff4df !important;
  line-height: 1.2;
}

.modal-author-sub {
  font-size: 16px;
  color: #f0d9bd !important;
  margin: 0 0 16px 0;
}

.modal-meta-badges {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 20px;
}

.modal-meta-badges .badge {
  padding: 6px 12px;
  border-radius: 999px;
  background: rgba(216, 162, 75, 0.15);
  color: #f5d59b;
  font-size: 13px;
}

.modal-meta-badges .emotion-badge {
  background: rgba(120, 184, 165, 0.18);
  color: #a7ead8;
}

.modal-divider {
  border: 0;
  height: 1px;
  background: rgba(255, 255, 255, 0.1);
  margin: 16px 0;
}

.modal-section-heading {
  font-size: 14px;
  text-transform: uppercase;
  letter-spacing: 1px;
  color: var(--accent);
  margin: 0 0 8px 0;
}

.modal-description-scrollbox {
  max-height: 320px; /* High capacity context length layout allocation */
  overflow-y: auto;
  padding-right: 16px;
  font-size: 16px;   
  line-height: 1.65;
  color: #e2dcd5;
}

.modal-description-scrollbox::-webkit-scrollbar {
  width: 5px;
}
.modal-description-scrollbox::-webkit-scrollbar-track {
  background: rgba(255,255,255,0.02);
}
.modal-description-scrollbox::-webkit-scrollbar-thumb {
  background: rgba(216, 162, 75, 0.3);
  border-radius: 4px;
}

.book-cover {
  width:170px;
  min-height:238px;
  border-radius:6px;
  overflow:hidden;
  background:#1e242b;
}

.book-cover img {
  width:100%;
  height:100%;
  object-fit:cover;
  display:block;
}

.cover-fallback {
  height:100%;
  min-height:238px;
  display:flex;
  flex-direction:column;
  justify-content:space-between;
  padding:14px;
  background:linear-gradient(145deg, #254f55, #9f5745 82%);
  color:#fffaf2;
}

.cover-fallback span {
  font-family:Georgia, "Times New Roman", serif;
  font-size:32px;
}

.cover-fallback small {
  font-size:10px;
  line-height:1.3;
}

.book-kicker {
  color:var(--accent);
  font-size:11px;
  font-weight:800;
  letter-spacing:1.1px;
  text-transform:uppercase;
}

.book-card h3 {
  margin:7px 0 3px;
  font-family:Georgia, "Times New Roman", serif;
  font-size:24px;
  line-height:1.1;
  letter-spacing:0;
  color:#fff4df !important;
}

.author {
  margin:0 0 10px;
  color:#f0d9bd !important;
  font-size:13px;
}

.book-meta {
  display:flex;
  flex-wrap:wrap;
  gap:8px;
  margin-top:auto;
  padding-top: 12px;
}

.book-meta span {
  padding:5px 8px;
  border-radius:999px;
  background:rgba(216,162,75,.15);
  color:#f5d59b;
  font-size:12px;
}

.book-meta .emotion-badge {
  background:rgba(120,184,165,.18);
  color:#a7ead8;
}

.empty {
  padding:28px;
  border:1px dashed var(--line);
  border-radius:8px;
  color:var(--muted);
  background:rgba(255,255,255,.05);
}

@media (max-width:960px) {
  .gradio-container {
    padding:14px !important;
  }

  .hero {
    padding:24px;
    min-height:310px;
    background:
      linear-gradient(180deg, rgba(9,11,15,.94), rgba(9,11,15,.76)),
      url("https://images.unsplash.com/photo-1521587760476-6c12a4b040da?auto=format&fit=crop&w=1000&q=80");
    background-size:cover;
  }

  .results-grid {
    grid-template-columns:1fr;
  }

  .book-card {
    grid-template-columns:124px minmax(0, 1fr);
    gap:16px;
  }

  .book-cover {
    width:124px;
    min-height:176px;
  }

  .cover-fallback {
    min-height:176px;
  }

  .modal-grid-layout {
    grid-template-columns: 1fr;
    gap: 16px;
  }
  .modal-cover-sidebar {
    display: none;
  }
  .modal-card-wrapper {
    padding: 24px;
  }
}

/* ===================================================================
   LIGHT MODE DESIGN SPECIFICATIONS (PRESERVES TEXT VISIBILITY)
   =================================================================== */
html[data-theme-mode="light"] .book-card h3 {
  color: #1a1105 !important; 
}

html[data-theme-mode="light"] .author {
  color: #5c4731 !important; 
  font-weight: 600 !important;
}

html[data-theme-mode="light"] .description {
  color: #3d3123 !important; 
}

html[data-theme-mode="light"] .book-kicker {
  color: #8a571c !important; 
}

html[data-theme-mode="light"],
html[data-theme-mode="light"] body,
html[data-theme-mode="light"] #root,
html[data-theme-mode="light"] .gradio-container,
html[data-theme-mode="light"] .main,
html[data-theme-mode="light"] .app,
html[data-theme-mode="light"] .wrap,
html[data-theme-mode="light"] .contain {
  background: #f6efe5 !important; 
  color: #1a1105 !important;      
  color-scheme: light;
}

html[data-theme-mode="light"] body {
  background:
    radial-gradient(circle at 14% 0%, rgba(233,193,138,.28), transparent 32%),
    radial-gradient(circle at 84% 10%, rgba(95,133,117,.14), transparent 28%),
    linear-gradient(180deg, #f9f3e8 0%, #efe3d1 54%, #f6efe5 100%) !important;
}

html[data-theme-mode="light"] .hero {
  color: #1a1105 !important; 
  border-color: rgba(122, 89, 58, .16) !important;
  background:
    linear-gradient(90deg, rgba(255,248,238,.96), rgba(248,236,219,.82) 50%, rgba(244,226,199,.62)),
    url("https://images.unsplash.com/photo-1521587760476-6c12a4b040da?auto=format&fit=crop&w=1600&q=80") !important;
  box-shadow: 0 22px 64px rgba(120, 90, 58, .10) !important;
}

html[data-theme-mode="light"] .eyebrow {
  color: #a36f24 !important; 
}

html[data-theme-mode="light"] .hero h1,
html[data-theme-mode="light"] .book-card h3,
html[data-theme-mode="light"] .book-kicker,
html[data-theme-mode="light"] #search-panel label,
html[data-theme-mode="light"] #search-panel .wrap label {
  color: #1a1105 !important; 
}

html[data-theme-mode="light"] .section-title {
  color: #1a1105 !important;
}

html[data-theme-mode="light"] #search-panel {
  background:linear-gradient(180deg, rgba(255,250,243,.98), rgba(245,236,224,.98)) !important;
  border-color:rgba(122, 89, 58, .14) !important;
  box-shadow:0 16px 42px rgba(120, 90, 58, .08) !important;
}

html[data-theme-mode="light"] .gradio-container input,
html[data-theme-mode="light"] .gradio-container textarea,
html[data-theme-mode="light"] .gradio-container select,
html[data-theme-mode="light"] .gradio-container .dropdown-container,
html[data-theme-mode="light"] .gradio-container .wrap,
html[data-theme-mode="light"] .gradio-container .container {
  background:#fffdf9 !important;
  color:#1a1105 !important;
  border-color:rgba(82,62,46,.14) !important;
}

html[data-theme-mode="light"] .gradio-container input::placeholder,
html[data-theme-mode="light"] .gradio-container textarea::placeholder {
  color:rgba(47,36,25,.46) !important;
}

html[data-theme-mode="light"] button.primary {
  background:linear-gradient(135deg, #deb56f, #c98d52) !important;
  color:#2b1c10 !important;
  box-shadow:0 10px 22px rgba(160, 111, 52, .18) !important;
}

html[data-theme-mode="light"] .book-card {
  background:linear-gradient(180deg, rgba(255,251,244,.98), rgba(247,239,229,.98));
  color:#1a1105 !important;
  border-color:rgba(82,62,46,.12) !important;
  box-shadow:0 14px 34px rgba(106, 82, 57, .10) !important;
}

html[data-theme-mode="light"] .book-cover {
  background:#e9dcc9;
}

html[data-theme-mode="light"] .cover-fallback {
  background:linear-gradient(145deg, #dfe9e3, #ead0b8 82%);
  color:#3a2b1f;
}

html[data-theme-mode="light"] .cover-fallback small,
html[data-theme-mode="light"] .author,
html[data-theme-mode="light"] .description,
html[data-theme-mode="light"] .empty {
  color:#4a392c !important;
}

html[data-theme-mode="light"] .see-more-link {
  color: #8e5821 !important;
}

/* Light Theme Modal Styling Adaptations */
html[data-theme-mode="light"] .modal-card-wrapper {
  background: #fffdf9;
  border-color: rgba(82, 62, 46, 0.16);
  color: #1a1105;
}

html[data-theme-mode="light"] .modal-main-content h2 {
  color: #1a1105 !important;
}

html[data-theme-mode="light"] .modal-author-sub {
  color: #5c4731 !important;
}

html[data-theme-mode="light"] .modal-meta-badges .badge {
  background: rgba(165, 106, 42, 0.1);
  color: #965e26;
}

html[data-theme-mode="light"] .modal-meta-badges .emotion-badge {
  background: rgba(95, 133, 117, 0.16);
  color: #456c61;
}

html[data-theme-mode="light"] .modal-divider {
  background: rgba(82, 62, 46, 0.1);
}

html[data-theme-mode="light"] .modal-section-heading {
  color: #8e5821;
}

html[data-theme-mode="light"] .modal-description-scrollbox {
  color: #3d3123;
}

html[data-theme-mode="light"] .modal-description-scrollbox::-webkit-scrollbar-thumb {
  background: rgba(142, 88, 33, 0.25);
}

html[data-theme-mode="light"] .book-meta span {
  background:rgba(165,106,42,.10);
  color:#965e26;
}

html[data-theme-mode="light"] .book-meta .emotion-badge {
  background:rgba(95,133,117,.16);
  color:#456c61;
}

html[data-theme-mode="light"] .results-counter,
html[data-theme-mode="light"] .search-counter-tag {
  color:#8e5821 !important;
}

html[data-theme-mode="light"] .results-counter {
  background:rgba(165,106,42,.10);
}

html[data-theme-mode="light"] .results-counter.error-color {
  background:rgba(169,92,67,.12);
  color:#8f4c39 !important;
}

html[data-theme-mode="light"] .empty {
  background:rgba(255,255,255,.82);
  border-color:rgba(82,62,46,.12);
}

@media (max-width:960px) {
  .modal-grid-layout {
    grid-template-columns: 1fr;
    gap: 16px;
  }
  .modal-cover-sidebar {
    display: none;
  }
}

#search-panel .row {
  align-items: center !important;
  padding-left: 6px !important;
  padding-right: 14px !important;
}

#search-panel button.primary {
  height: 42px !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
}
"""

HEADER_HTML = """
<section class="hero">
  <div>
    <p class="eyebrow">The Obsidian Index</p>
    <h1>Find your next favorite book.</h1>
  </div>
</section>
"""

if HAS_GRADIO and HAS_PANDAS:
  with gr.Blocks(title="The Obsidian Index", fill_width=True, fill_height=True) as demo:
    gr.HTML(HEADER_HTML)

    display_limit = gr.State(value=6)

    with gr.Group(elem_id="search-panel"):
      with gr.Row():
        query = gr.Textbox(
          placeholder="Try: sad mystery, joyful children books, philosophy, Jane Austen...",
          label="Search",
          scale=3,
        )
        search_btn = gr.Button("Search Books", variant="primary", scale=1)

      with gr.Row():
        collection = gr.Dropdown(COLLECTIONS, value="All", label="Collection")
        genre = gr.Dropdown(GENRES, value="All", label="Genre")
        mood = gr.Dropdown(MOODS, value="All", label="Mood / Emotion")
    
    init_total = len(BOOKS_DF) if not BOOKS_DF.empty else 0

    search_counter = gr.HTML(
        value=f'<div class="header-inline-wrapper"><h2 class="section-title">Recommendations</h2><span class="results-counter">Found {init_total} matching books</span></div>'
    )

    results = gr.HTML(value=featured_books())

    with gr.Row():
        load_more_btn = gr.Button("▼ Load More Books", variant="secondary", visible=True)

    search_inputs = [query, collection, genre, mood]

    def trigger_new_search(q, c, g, m):
        html_out, btn_vis, count_txt = search_books(q, c, g, m, max_display=6)
        return html_out, 6, btn_vis, count_txt

    search_btn.click(trigger_new_search, inputs=search_inputs, outputs=[results, display_limit, load_more_btn, search_counter])
    query.submit(trigger_new_search, inputs=search_inputs, outputs=[results, display_limit, load_more_btn, search_counter])

    def process_load_more(q, c, g, m, current_max):
        new_max = current_max + 6
        html_out, btn_vis, count_txt = search_books(q, c, g, m, new_max)
        return html_out, new_max, btn_vis, count_txt

    load_more_btn.click(
        process_load_more,
        inputs=search_inputs + [display_limit],
        outputs=[results, display_limit, load_more_btn, search_counter]
    )

  if __name__ == "__main__":
    demo.launch(
      css=CUSTOM_CSS,
      js="""
      (() => {
        const syncTheme = () => {
          const theme = new URLSearchParams(window.location.search).get('__theme') === 'light' ? 'light' : 'dark';
          document.documentElement.setAttribute('data-theme-mode', theme);
          if (document.body) {
            document.body.setAttribute('data-theme-mode', theme);
          }
          if (theme === 'light') {
            const hero = document.querySelector('.hero');
            if (hero) {
              hero.style.setProperty('color', '#1a1105', 'important');
              hero.style.setProperty('border-color', 'rgba(122, 89, 58, .16)', 'important');
              hero.style.setProperty('background', 'linear-gradient(90deg, rgba(255,248,238,.96), rgba(248,236,219,.82) 50%, rgba(244,226,199,.62)), url("https://images.unsplash.com/photo-1521587760476-6c12a4b040da?auto=format&fit=crop&w=1600&q=80")', 'important');
              hero.style.setProperty('box-shadow', '0 22px 64px rgba(120, 90, 58, .10)', 'important');
            }
            const panel = document.querySelector('#search-panel');
            if (panel) {
              panel.style.setProperty('background', 'linear-gradient(180deg, rgba(255,250,243,.98), rgba(245,236,224,.98))', 'important');
              panel.style.setProperty('border-color', 'rgba(122, 89, 58, .14)', 'important');
              panel.style.setProperty('box-shadow', '0 16px 42px rgba(120, 90, 58, .08)', 'important');
            }
            document.querySelectorAll('.section-title').forEach(title => {
              title.style.setProperty('color', '#1a1105', 'important');
            });
          }
        };

        const observer = new MutationObserver((mutations) => {
          let shouldSync = false;
          for (let m of mutations) {
            if (m.addedNodes.length > 0) {
              shouldSync = true;
              break;
            }
          }
          if (shouldSync) syncTheme();
        });

        observer.observe(document.documentElement, { childList: true, subtree: true });
        if (document.readyState === 'loading') {
          window.addEventListener('DOMContentLoaded', syncTheme, { once: true });
        } else {
          syncTheme();
        }
        window.addEventListener('load', syncTheme);
      })();
      """,
      share=True,
    )
else:
  if __name__ == "__main__":
    missing = []
    if not HAS_PANDAS:
      missing.append("pandas")
    if not HAS_GRADIO:
      missing.append("gradio")
    if not HAS_SENT_TRANS:
      missing.append("sentence-transformers")
    if not HAS_CHROMA:
      missing.append("langchain_chroma / chromadb")

    print("⚠️  Missing optional dependencies:", ", ".join(missing) if missing else "None")
    print("To enable full functionality (UI + semantic search), install:")
    print("  python -m pip install --upgrade pip")
    print("  pip install pandas gradio \"sentence-transformers\" chromadb langchain")

    if HAS_PANDAS:
      try:
        print("\nFeatured books (preview):")
        print(featured_books())
      except Exception:
        print("Could not render featured books (an error occurred).")
    else:
      print("Install pandas to view dataset-based previews.")