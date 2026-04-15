import streamlit as st
import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq
from dotenv import load_dotenv
import os
load_dotenv()


# ── Config ──────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BookAI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

FILE_NAME    = "books.csv"
PLACEHOLDER  = "https://via.placeholder.com/200x280?text=No+Cover"
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
client       = Groq(api_key=GROQ_API_KEY)

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0e1117; }
[data-testid="stSidebar"]          { background: #13161e; border-right: 1px solid #1e2130; }

/* Sidebar nav text — dark muted tones */
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stRadio > div > label { color: #9096b0 !important; font-size: 13px !important; }
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span  { color: #9096b0 !important; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2 { color: #c8cce8 !important; }

/* Active radio item */
[data-testid="stSidebar"] .stRadio [aria-checked="true"] + div { color: #c8cce8 !important; font-weight: 500; }

/* Web search buttons — dark themed */
.btn-google   { background:#0a1a2a !important; color:#82b4ff !important; border:1px solid #185fa5 !important; border-radius:6px; padding:5px 10px; font-size:12px; cursor:pointer; width:100%; }
.btn-goodread { background:#1a2410 !important; color:#97c459 !important; border:1px solid #3b6d11 !important; border-radius:6px; padding:5px 10px; font-size:12px; cursor:pointer; width:100%; }
.btn-amazon   { background:#1a1200 !important; color:#ef9f27 !important; border:1px solid #854f0b !important; border-radius:6px; padding:5px 10px; font-size:12px; cursor:pointer; width:100%; }

/* Fav button */
.fav-btn-dark { background:#1a1224 !important; color:#d4537e !important; border:1px solid #72243e !important; border-radius:6px; padding:5px 10px; font-size:12px; cursor:pointer; width:100%; }

/* Book card */
.book-card { background:#13161e; border:1px solid #1e2130; border-radius:10px; padding:10px; margin-bottom:6px; }
.book-title  { font-weight:600; font-size:14px; color:#d0d4ea; margin:6px 0 2px; }
.book-author { font-size:12px; color:#555870; margin-bottom:4px; }
.book-genre  { display:inline-block; font-size:10px; padding:2px 8px; border-radius:20px; background:#04342c; color:#5dcaa5; margin-bottom:6px; }
.star-rating { color:#ba7517; font-size:12px; }

/* Chat */
.chat-msg-bot  { background:#0e1117; border:1px solid #1e2130; border-radius:8px; padding:8px 12px; font-size:13px; color:#9096b0; margin:4px 0; }
.chat-msg-user { background:#1c1424; border:1px solid #72243e; border-radius:8px; padding:8px 12px; font-size:13px; color:#d4537e; margin:4px 0; text-align:right; }
</style>
""", unsafe_allow_html=True)

# ── Data ─────────────────────────────────────────────────────────────────────
if not os.path.exists(FILE_NAME):
    pd.DataFrame(columns=["Title","Author","Genre","Rating","Image"]).to_csv(FILE_NAME, index=False)

@st.cache_data
def load_data():
    df = pd.read_csv(FILE_NAME)
    if "Image"  not in df.columns: df["Image"]  = ""
    if "Genre"  not in df.columns: df["Genre"]  = ""
    df["Genre"]  = df["Genre"].astype(str)
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
    return df

def save_data(df):
    df.to_csv(FILE_NAME, index=False)
    st.cache_data.clear()

df = load_data()

# ── Session state ─────────────────────────────────────────────────────────────
for key, val in {"favorites": [], "chat_history": [], "logged_in": False}.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ── Sidebar: Login ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📚 BookAI")
    st.divider()

    if not st.session_state["logged_in"]:
        login_type = st.radio("Login as", ["Admin", "Guest"], horizontal=True)
        if login_type == "Admin":
            user = st.text_input("Username")
            pwd  = st.text_input("Password", type="password")
            if st.button("Login", use_container_width=True):
                if user == "admin" and pwd == "1234":
                    st.session_state["logged_in"] = True
                    st.rerun()
                else:
                    st.error("Invalid credentials")
        else:  # Guest tab
            guest_query = st.text_input("Search books", placeholder="Search as guest…", key="guest_search")
            if guest_query:
                hits = df[
                    df["Title"].str.contains(guest_query, case=False, na=False) |
                    df["Genre"].str.contains(guest_query, case=False, na=False) |
                    df["Author"].str.contains(guest_query, case=False, na=False)
                ]["Title"].head(5).tolist()
                if hits:
                    for h in hits:
                        st.markdown(f'<div style="font-size:12px;color:#5dcaa5;padding:4px 0">📖 {h}</div>', unsafe_allow_html=True)
                else:
                    st.caption("No matches found")
            if st.button("Continue as Guest", use_container_width=True):
                st.session_state["logged_in"] = True
            st.rerun()

    st.divider()
    menu = st.radio(
        "Navigate",
        ["View Books", "Add Book", "Recommend", "AI Recommend", "Favorites", "Analytics"],
        label_visibility="collapsed",
    )

    st.divider()
    # ── Inline chat in sidebar ───────────────────────────────────────────────
    st.markdown("**📖 Book Assistant**")
    chat_container = st.container(height=280)
    with chat_container:
        for sender, msg in st.session_state.chat_history[-8:]:
            if sender == "You":
                st.markdown(f'<div class="chat-msg-user">{msg}</div>', unsafe_allow_html=True)
            else:
                if isinstance(msg, list):
                    for t in msg:
                        st.markdown(f'<div class="chat-msg-bot">📖 {t}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="chat-msg-bot">{msg}</div>', unsafe_allow_html=True)

    chat_input = st.text_input("Ask anything", key="chat_input", label_visibility="collapsed",
                               placeholder="Ask about a book or genre…")
    if st.button("Send", use_container_width=True) and chat_input:
        genre_match = df[df["Genre"].str.lower().str.contains(chat_input.lower(), na=False)]
        if len(genre_match) > 0:
            reply = genre_match["Title"].head(5).tolist()
        else:
            completion = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": "You are a helpful book recommendation assistant."},
                    {"role": "user",   "content": chat_input},
                ],
            )
            reply = completion.choices[0].message.content
        st.session_state.chat_history.extend([("You", chat_input), ("Bot", reply)])
        st.rerun()

# ── Search bar (top of main area) ─────────────────────────────────────────────
search = st.text_input("🔍 Search by title, author, or genre", placeholder="e.g. Dune, Herbert, Sci-Fi")

# ── Helper: book card ─────────────────────────────────────────────────────────
def book_card(book, idx, key_prefix=""):
    img = book["Image"] if pd.notna(book["Image"]) and book["Image"] else PLACEHOLDER
    st.image(img, use_container_width=True)
    rating = book["Rating"] if pd.notna(book["Rating"]) else 0
    stars  = "★" * int(round(rating)) + "☆" * (5 - int(round(rating)))
    st.markdown(f"""
        <div class="book-card">
            <div class="book-genre">{book['Genre']}</div>
            <div class="book-title">{book['Title']}</div>
            <div class="book-author">{book['Author']}</div>
            <div class="star-rating">{stars} {rating:.1f}</div>
        </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.link_button("G", f"https://www.google.com/search?q={book['Title'].replace(' ','+')}+book",
                       use_container_width=True)
    with c2:
        st.link_button("GR", f"https://www.goodreads.com/search?q={book['Title'].replace(' ','+')}",
                       use_container_width=True)
    with c3:
        st.link_button("Az", f"https://www.amazon.in/s?k={book['Title'].replace(' ','+')}",
                       use_container_width=True)

    if st.button("♡ Save", key=f"fav_{key_prefix}_{idx}", use_container_width=True):
        st.session_state["favorites"].append(book.to_dict())
        st.success("Added to favorites!")
    st.markdown(f"""
    <style>
    div[data-testid="stLinkButton"]:nth-of-type(3n+1) a {{ background:#0a1a2a !important; color:#82b4ff !important; border:1px solid #185fa5 !important; }}
    div[data-testid="stLinkButton"]:nth-of-type(3n+2) a {{ background:#1a2410 !important; color:#97c459 !important; border:1px solid #3b6d11 !important; }}
    div[data-testid="stLinkButton"]:nth-of-type(3n+3) a {{ background:#1a1200 !important; color:#ef9f27 !important; border:1px solid #854f0b !important; }}
    </style>
    """, unsafe_allow_html=True)

# ── Pages ─────────────────────────────────────────────────────────────────────

# ── VIEW BOOKS ───────────────────────────────────────────────────────────────
if menu == "View Books":
    st.markdown('<div class="section-title">📚 All Books</div>', unsafe_allow_html=True)
    filtered = df
    if search:
        mask = (
            df["Title"].str.contains(search, case=False, na=False) |
            df["Author"].str.contains(search, case=False, na=False) |
            df["Genre"].str.contains(search, case=False, na=False)
        )
        filtered = df[mask]

    if filtered.empty:
        st.info("No books found. Try a different search.")
    else:
        cols = st.columns(4)
        for i, (_, book) in enumerate(filtered.iterrows()):
            with cols[i % 4]:
                book_card(book, i)

# ── ADD BOOK ─────────────────────────────────────────────────────────────────
elif menu == "Add Book":
    st.markdown('<div class="section-title">➕ Add a New Book</div>', unsafe_allow_html=True)
    with st.form("add_form", clear_on_submit=True):
        c1, c2 = st.columns(2)
        title  = c1.text_input("Title")
        author = c2.text_input("Author")
        genre  = c1.text_input("Genre")
        rating = c2.slider("Rating", 0.0, 5.0, 3.5, 0.1)
        image  = st.text_input("Cover Image URL (optional)")
        submitted = st.form_submit_button("Add Book", use_container_width=True)
        if submitted:
            if not title or not author:
                st.error("Title and Author are required.")
            else:
                new = pd.DataFrame([{"Title":title,"Author":author,"Genre":genre,"Rating":rating,"Image":image}])
                save_data(pd.concat([df, new], ignore_index=True))
                st.success(f"'{title}' added!")

# ── RECOMMEND ─────────────────────────────────────────────────────────────────
elif menu == "Recommend":
    st.markdown('<div class="section-title">◈ Genre Recommendations</div>', unsafe_allow_html=True)
    genres = sorted(df["Genre"].dropna().unique())
    c1, c2 = st.columns([2, 1])
    genre  = c1.selectbox("Genre", genres)
    rating = c2.slider("Min Rating", 0.0, 5.0, 3.5, 0.1)
    if st.button("Find Books", use_container_width=True):
        result = df[df["Genre"].str.contains(genre, case=False, na=False) & (df["Rating"] >= rating)]
        if result.empty:
            st.info("No books match. Lower the rating or pick a different genre.")
        else:
            cols = st.columns(4)
            for i, (_, book) in enumerate(result.iterrows()):
                with cols[i % 4]:
                    book_card(book, i, "rec")

# ── AI RECOMMEND (TF-IDF) ────────────────────────────────────────────────────
elif menu == "AI Recommend":
    st.markdown('<div class="section-title">✦ AI Similarity Recommendations</div>', unsafe_allow_html=True)
    if len(df) < 2:
        st.warning("Add more books to use this feature.")
    else:
        df["features"] = df["Title"] + " " + df["Author"] + " " + df["Genre"]
        tfidf      = TfidfVectorizer()
        matrix     = tfidf.fit_transform(df["features"])
        similarity = cosine_similarity(matrix)
        selected   = st.selectbox("Pick a book you liked", df["Title"])
        if st.button("Find Similar", use_container_width=True):
            idx    = df[df["Title"] == selected].index[0]
            scores = sorted(enumerate(similarity[idx]), key=lambda x: x[1], reverse=True)
            similar = [s for s in scores if s[0] != idx][:8]
            if not similar:
                st.info("No similar books found.")
            else:
                cols = st.columns(4)
                for count, (i, _) in enumerate(similar):
                    with cols[count % 4]:
                        book_card(df.iloc[i], i, "airc")

# ── FAVORITES ────────────────────────────────────────────────────────────────
elif menu == "Favorites":
    st.markdown('<div class="section-title">★ Favorites</div>', unsafe_allow_html=True)
    favs = st.session_state["favorites"]
    if not favs:
        st.info("No favorites yet. Hit ♡ on any book.")
    else:
        if st.button("Clear all favorites"):
            st.session_state["favorites"] = []
            st.rerun()
        cols = st.columns(4)
        for i, book in enumerate(favs):
            with cols[i % 4]:
                book_card(pd.Series(book), i, "fv")

# ── ANALYTICS ────────────────────────────────────────────────────────────────
elif menu == "Analytics":
    import matplotlib.pyplot as plt
    st.markdown('<div class="section-title">◎ Analytics</div>', unsafe_allow_html=True)
    if df.empty:
        st.info("No data yet.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Books",   len(df))
        c2.metric("Avg Rating",    f"{df['Rating'].mean():.2f}")
        c3.metric("Genres",        df['Genre'].nunique())

        st.divider()
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Books per Genre")
            genre_counts = df["Genre"].value_counts()
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.bar(genre_counts.index, genre_counts.values, color="#5c6bc0")
            ax.set_facecolor("#1c1f2e"); fig.patch.set_facecolor("#1c1f2e")
            ax.tick_params(colors="white"); ax.yaxis.label.set_color("white")
            plt.xticks(rotation=30, ha="right", fontsize=9, color="white")
            st.pyplot(fig)

        with col2:
            st.subheader("Rating Distribution")
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.hist(df["Rating"].dropna(), bins=10, color="#5c6bc0", edgecolor="#1c1f2e")
            ax.set_facecolor("#1c1f2e"); fig.patch.set_facecolor("#1c1f2e")
            ax.tick_params(colors="white")
            st.pyplot(fig)