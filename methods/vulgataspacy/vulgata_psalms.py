"""
Modified version of VulgataSpaCy restricted to searching only in Psalms.

Expected input CSV for Psalms verses: columns
    - psalmus   (int)   : Psalm number (1..150)
    - verse     (int)   : Verse number within psalm
    - text      (str)   : Latin verse text

This script:
1) (Re)builds a normalized Psalms CSV in BASE_DIR/data/psalms_verses.csv
2) Builds embeddings for each verse using the spaCy model vectors
3) Builds an Annoy index over those embeddings
4) Provides VulgataPsalmsSpaCy to match input text against Psalms only
5) Provides analyze_and_compare_psalms_multi_threshold for evaluation against ground truth columns (optional)

Fixes included:
- Annoy vector dimension is inferred (no hard-coded 100).
- Sentence boundaries preserved (doc.sents works) by manually setting is_sent_start.
- Internal df uses psalmus/verse/text, but outputs "book/chapter/verse/latin" keys to keep downstream logic stable.
"""

import os
import json
import string
from distutils.sysconfig import get_python_lib
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
import spacy
from spacy.tokens import Doc, Span
from annoy import AnnoyIndex

# ---------------------------------------------------------------------------
# Span extensions (kept for compatibility)
# ---------------------------------------------------------------------------
Span.set_extension("fuzzy_matches", default=True, force=True)
Span.set_extension("annoy_matches", default=True, force=True)
Span.set_extension("scripture", default=True, force=True)

# ---------------------------------------------------------------------------
# Base directory resolution
# ---------------------------------------------------------------------------
BASE_DIR = None
if os.path.isfile(get_python_lib() + "/vulgata_spacy"):
    BASE_DIR = get_python_lib() + "/vulgata_spacy"
else:
    BASE_DIR = os.path.dirname(__file__)

# ---------------------------------------------------------------------------
# CONFIG — YOU MUST SET THIS IF YOU BUILD FROM YOUR OWN CSV
# ---------------------------------------------------------------------------
# CSV with columns: psalmus, verse, text
# Put your file into BASE_DIR/data/ and set the filename here, OR pass it at init.
DEFAULT_PSALM_SOURCE_CSV = os.path.join(BASE_DIR, "data/vulgataSpaCy", "roman_psalter_psalms_by_verse.csv")

# spaCy model
spacy_model = "vulgata_pipeline"

# Output files
PSALMS_NORMALIZED_CSV = os.path.join(BASE_DIR, "data", "psalms_verses.csv")
psalms_embedding_file = os.path.join(BASE_DIR, "data", "psalms_embeddings.npy")
psalms_map_file = os.path.join(BASE_DIR, "data", "psalms_index_map.json")
psalms_annoy_file = os.path.join(BASE_DIR, "annoy_index", "psalms_400.ann")


# ===========================================================================
# BUILDING DATA
# ===========================================================================

def create_psalms_data_from_psalm_csv(psalm_csv_file: str, base_dir: str) -> pd.DataFrame:
    """
    Load CSV with columns: psalmus, verse, text
    and save a cleaned/standardized version to BASE_DIR/data/psalms_verses.csv
    """
    print("📖 Creating Psalms-only data (from psalm CSV)...")
    if not psalm_csv_file or not os.path.exists(psalm_csv_file):
        raise FileNotFoundError(
            f"Psalms source CSV not found: {psalm_csv_file}\n"
            f"Set DEFAULT_PSALM_SOURCE_CSV or pass psalm_csv_file at init."
        )

    df = pd.read_csv(psalm_csv_file)
    print(f"   Total rows in input: {len(df)}")

    required = {"psalmus", "verse", "text"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {psalm_csv_file}: {sorted(missing)}")

    df = df.copy()

    # Ensure numeric types
    df["psalmus"] = pd.to_numeric(df["psalmus"], errors="coerce")
    df["verse"] = pd.to_numeric(df["verse"], errors="coerce")

    # Basic cleanup of text
    df["text"] = df["text"].astype(str).fillna("").str.strip()

    # Drop rows without psalm/verse or empty text
    df = df.dropna(subset=["psalmus", "verse"])
    df = df[df["text"].str.len() > 0]

    # Cast to int (safe after dropna)
    df["psalmus"] = df["psalmus"].astype(int)
    df["verse"] = df["verse"].astype(int)

    # Sort for stability
    df = df.sort_values(["psalmus", "verse"]).reset_index(drop=True)

    print(f"   Rows after cleanup: {len(df)}")

    os.makedirs(os.path.join(base_dir, "data"), exist_ok=True)
    df.to_csv(PSALMS_NORMALIZED_CSV, index=False)
    print(f"✅ Saved normalized Psalms CSV: {PSALMS_NORMALIZED_CSV}")

    return df


def _normalize_text_for_embedding(s: str) -> str:
    s = (s or "").lower()
    s = "".join([c for c in s if c not in string.punctuation])
    return " ".join(s.split()).strip()


def create_psalms_embeddings_from_psalm_csv(
    psalms_df: pd.DataFrame,
    nlp,
    base_dir: str,
    psalms_embedding_file: str,
    psalms_map_file: str,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Create embeddings for verses in df with columns: psalmus, verse, text.

    index_map: maps embedding_index(str) -> row_index(int) in psalms_df
    """
    print("\n🔢 Creating embeddings for Psalms...")

    embeddings: List[np.ndarray] = []
    index_map: Dict[str, int] = {}

    for idx, row in psalms_df.iterrows():
        text = _normalize_text_for_embedding(row["text"])
        doc = nlp(text)

        # Safety: ensure vectors exist
        if doc.vector is None or len(doc.vector) == 0:
            raise ValueError(
                f"spaCy model produced empty vector. "
                f"Check that '{spacy_model}' has vectors."
            )

        embeddings.append(doc.vector)
        index_map[str(len(embeddings) - 1)] = int(idx)

        if (idx + 1) % 100 == 0:
            print(f"   Processed: {idx + 1}/{len(psalms_df)}")

    embeddings_array = np.array(embeddings)
    np.save(psalms_embedding_file, embeddings_array)
    print(f"✅ Saved embeddings: {psalms_embedding_file}")

    with open(psalms_map_file, "w") as f:
        json.dump(index_map, f)
    print(f"✅ Saved index map: {psalms_map_file}")

    return embeddings_array, index_map


def create_psalms_annoy_index(embeddings: np.ndarray) -> AnnoyIndex:
    """
    Build an Annoy index over Psalms embeddings.
    """
    print("\n🔍 Building Annoy index for Psalms...")

    if embeddings is None or len(embeddings) == 0:
        raise ValueError("No embeddings provided to build Annoy index.")

    dim = int(embeddings[0].shape[0])
    t = AnnoyIndex(dim, "angular")

    for i, embedding in enumerate(embeddings):
        t.add_item(i, embedding.tolist() if hasattr(embedding, "tolist") else embedding)

    t.build(400)

    annoy_dir = os.path.join(BASE_DIR, "annoy_index")
    os.makedirs(annoy_dir, exist_ok=True)

    t.save(psalms_annoy_file)
    print(f"✅ Saved Annoy index: {psalms_annoy_file}")

    return t


# ===========================================================================
# MAIN CLASS
# ===========================================================================

class VulgataPsalmsSpaCy:
    """
    VulgataSpaCy variant restricted to searching only in Psalms.
    """

    def __init__(self, force_rebuild: bool = False, psalm_csv_file: Optional[str] = None):
        """
        Args:
            force_rebuild: Force regeneration of Psalms data/embeddings/index.
            psalm_csv_file: CSV with columns psalmus, verse, text (source). If None, uses DEFAULT_PSALM_SOURCE_CSV.
        """
        print("🚀 Initializing VulgataPsalmsSpaCy...")

        self.psalm_csv_file = psalm_csv_file or DEFAULT_PSALM_SOURCE_CSV

        # Load spaCy model
        self.nlp = spacy.load(spacy_model)

        # Sentence parser (works on raw text)
        self.sent_parser = spacy.blank("en")
        self.sent_parser.add_pipe("sentencizer")

        # Decide whether to build or load
        need_build = force_rebuild or not all(
            [
                os.path.exists(PSALMS_NORMALIZED_CSV),
                os.path.exists(psalms_embedding_file),
                os.path.exists(psalms_map_file),
                os.path.exists(psalms_annoy_file),
            ]
        )

        if need_build:
            print("⚠️  Psalms data not found or rebuild requested. Regenerating...")

            psalms_df = create_psalms_data_from_psalm_csv(self.psalm_csv_file, BASE_DIR)
            embeddings, index_map = create_psalms_embeddings_from_psalm_csv(
                psalms_df=psalms_df,
                nlp=self.nlp,
                base_dir=BASE_DIR,
                psalms_embedding_file=psalms_embedding_file,
                psalms_map_file=psalms_map_file,
            )
            create_psalms_annoy_index(embeddings)

            self.df = psalms_df
            self.index_map = index_map
        else:
            print("✅ Loading existing Psalms data...")
            self.df = pd.read_csv(PSALMS_NORMALIZED_CSV)
            with open(psalms_map_file, "r") as f:
                self.index_map = json.load(f)

        self.annoy_index = None
        
        print(f"📊 Loaded Psalms verses: {len(self.df)}")
        print("✅ Initialization complete!\n")

    def create_doc(self, text: str) -> Doc:
        """
        Create a spaCy Doc from raw text, segmented into sentences.
        IMPORTANT: we set sentence boundaries manually so doc.sents works.
        """
        text = (text or "").replace(";", ".")
        sent_doc = self.sent_parser(text)

        # Tokenize each sentence with the main model
        sent_docs = [self.nlp(sent.text) for sent in sent_doc.sents if sent.text.strip()]

        if not sent_docs:
            self.doc = self.nlp("")
            return self.doc

        # Concatenate tokens into one Doc, preserving sentence starts
        words: List[str] = []
        spaces: List[bool] = []
        sent_starts: List[bool] = []

        for sd in sent_docs:
            for i, token in enumerate(sd):
                words.append(token.text)
                spaces.append(bool(token.whitespace_))
                sent_starts.append(i == 0)

        doc = Doc(self.nlp.vocab, words=words, spaces=spaces)

        # Set sentence boundaries
        for i, is_start in enumerate(sent_starts):
            doc[i].is_sent_start = is_start

        self.doc = doc
        return doc
        

    def annoy_matcher(
        self,
        style: str = "ent",
        max_distance: float = 0.5,
        num_hits: int = 1,
    ) -> Doc:
        """
        Match text against Psalms using the Annoy index.

        Args:
            style: "ent" or "sent" — whether to iterate over entities or sentences.
            max_distance: maximum Annoy distance (0.0–1.0) for a match to be accepted.
            num_hits: number of best matches to keep for each span.
        """
        # Determine embedding dimension
        dim = int(self.nlp.vocab.vectors_length)
        if dim <= 0:
            emb = np.load(psalms_embedding_file)
            dim = int(emb[0].shape[0])

        t = AnnoyIndex(dim, metric="angular")
        t.load(psalms_annoy_file)

        df = self.df
        doc = self.doc

        def create_data(matches, ent: Span) -> Span:
            """
            Store matches in ent._.scripture.
            Output schema (kept compatible with old code):
                book: "Ps"
                chapter: psalmus
                verse: verse
                latin: verse text
                score: annoy distance
            """
            all_matches = []
            for match in matches:
                ent_span, label, score, answer = match
                match_data = {
                    "score": float(score),
                    "book": "Ps",
                    "chapter": int(answer.psalmus),
                    "verse": int(answer.verse),
                    "latin": str(answer.text),
                    "matcher": "annoy",
                }
                all_matches.append(match_data)

            if all_matches:
                ent._.scripture = all_matches
                ent.label_ = "SCRIPTURE"
            return ent

        total_hits = max(1, int(num_hits)) * 20

        # Decide what spans to search
        if style == "ent":
            parse_data = list(doc.ents)
            if not parse_data:
                parse_data = [Span(doc, 0, len(doc), label="QUOTE")]
        elif style == "sent":
            sents = list(doc.sents)
            parse_data = sents if sents else [Span(doc, 0, len(doc), label="QUOTE")]
        else:
            sents = list(doc.sents)
            parse_data = sents if sents else [Span(doc, 0, len(doc), label="QUOTE")]

        new_ents = []

        for ent in parse_data:
            temp_text = _normalize_text_for_embedding(ent.text)
            temp_vec = self.nlp(temp_text).vector

            res = t.get_nns_by_vector(temp_vec, total_hits, include_distances=True)
            matches = []

            for idx, score in zip(res[0], res[1]):
                df_idx = int(self.index_map[str(idx)])
                answer = df.iloc[df_idx]
                if float(score) < float(max_distance):
                    matches.append([ent, "SCRIPTURE", float(score), answer])

            if matches:
                matches = matches[:num_hits]
                ent = create_data(matches, ent)
                new_ents.append(ent)
            else:
                new_ents.append(ent)

        doc.ents = new_ents
        return doc

    def get_span_candidates(
        self,
        text: str,
        style: str = "sent",
        num_hits: int = 20,
        vector_cache: Optional[dict] = None,
    ):
        """
        For a given text, return candidate Psalm matches for each span
        without applying max_distance yet.
    
        Returns a list of dicts:
        [
            {
                "span_text": "...",
                "matches": [
                    {"book": "Ps", "chapter": 1, "verse": 1, "latin": "...", "score": 0.23},
                    ...
                ]
            },
            ...
        ]
        """
        if vector_cache is None:
            vector_cache = {}
    
        annoy_index = self.load_annoy_index()
        doc = self.create_doc(str(text))
    
        if style == "ent":
            parse_data = list(doc.ents)
            if not parse_data:
                parse_data = [Span(doc, 0, len(doc), label="QUOTE")]
        else:
            sents = list(doc.sents)
            parse_data = sents if sents else [Span(doc, 0, len(doc), label="QUOTE")]
    
        candidates_by_span = []
    
        for ent in parse_data:
            temp_text = _normalize_text_for_embedding(ent.text)
    
            if temp_text not in vector_cache:
                vector_cache[temp_text] = self.nlp(temp_text).vector
    
            temp_vec = vector_cache[temp_text]
    
            res = annoy_index.get_nns_by_vector(
                temp_vec,
                num_hits,
                include_distances=True
            )
    
            matches = []
            for idx, score in zip(res[0], res[1]):
                df_idx = int(self.index_map[str(idx)])
                answer = self.df.iloc[df_idx]
                matches.append({
                    "book": "Ps",
                    "chapter": int(answer.psalmus),
                    "verse": int(answer.verse),
                    "latin": str(answer.text),
                    "score": float(score),
                })
    
            candidates_by_span.append({
                "span_text": ent.text,
                "matches": matches
            })
    
        return candidates_by_span
    
    def get_psalms_stats(self) -> Dict:
        """Return basic statistics for the Psalms dataset."""
        df = self.df
        stats = {
            "total_verses": int(len(df)),
            "chapters": sorted(df["psalmus"].dropna().astype(int).unique().tolist()),
            "chapter_count": int(df["psalmus"].nunique()),
            "verses_per_chapter": df.groupby("psalmus").size().to_dict(),
        }
        return stats

    def load_annoy_index(self):
        """
        Load Annoy index once and keep it in memory.
        """
        if hasattr(self, "annoy_index") and self.annoy_index is not None:
            return self.annoy_index
    
        dim = int(self.nlp.vocab.vectors_length)
        if dim <= 0:
            emb = np.load(psalms_embedding_file)
            dim = int(emb[0].shape[0])
    
        self.annoy_index = AnnoyIndex(dim, metric="angular")
        self.annoy_index.load(psalms_annoy_file)
        return self.annoy_index

# ============================================================================
# HELPER FUNCTIONS FOR EVALUATION
# ============================================================================

def parse_reference(reference: str) -> Optional[Dict]:
    """
    Parse a reference string like 'Ps, 1:1' or 'Ps, 1:1-3'.
    Returns a dict or None if parsing fails.
    """
    if not reference or not isinstance(reference, str):
        return None

    try:
        reference = reference.strip()

        if "," not in reference or ":" not in reference:
            return None

        book_part, chap_verse = reference.split(",", 1)
        book = book_part.strip()

        chap_verse = chap_verse.strip()
        if ":" not in chap_verse:
            return None

        chapter_str, verse_str = chap_verse.split(":", 1)
        chapter_str = chapter_str.strip()

        if "-" in verse_str:
            v_start_str, v_end_str = verse_str.split("-", 1)
            v_start = int(v_start_str.strip())
            v_end = int(v_end_str.strip())
        else:
            v_start = int(verse_str.strip())
            v_end = v_start

        return {
            "book": book,
            "chapter": int(chapter_str),
            "verse_start": v_start,
            "verse_end": v_end,
        }

    except Exception:
        return None


def parse_reference_from_columns(book, chapter, verse) -> Optional[Dict]:
    """
    Build a parsed reference from CSV columns:
    book = 'Ps'
    chapter = '1'
    verse = '3' or '3-4'
    """
    if pd.isna(book) or pd.isna(chapter) or pd.isna(verse):
        return None

    try:
        book = str(book).strip()
        chapter = int(str(chapter).strip())
        verse_str = str(verse).strip()

        if "-" in verse_str:
            v1, v2 = verse_str.split("-", 1)
            v_start = int(v1.strip())
            v_end = int(v2.strip())
        else:
            v_start = int(verse_str)
            v_end = v_start

        return {
            "book": book,
            "chapter": chapter,
            "verse_start": v_start,
            "verse_end": v_end,
        }

    except Exception:
        return None


def compare_references_from_dict(ref_dict: Optional[Dict], proposed: str) -> Tuple[str, str]:
    """
    Compare a ground-truth reference dict with a proposed reference string.
    Works only for Psalms (book must be 'Ps').
    Returns (status, message).
    """
    if not ref_dict:
        return "New", f"New reference: {proposed}"

    prop = parse_reference(proposed)
    if not prop:
        return "Invalid", "Invalid proposed reference"

    # Ground truth
    b_gt = ref_dict["book"]
    c_gt = ref_dict["chapter"]
    v1_gt = ref_dict["verse_start"]
    v2_gt = ref_dict["verse_end"]

    # Model proposal
    b_pr = prop["book"]
    c_pr = prop["chapter"]
    v_pr = prop["verse_start"]

    if b_gt != b_pr:
        return "Wrong book", f"Expected book {b_gt}, got {b_pr}"

    if c_gt != c_pr:
        return "Wrong chapter", f"Expected chapter {c_gt}, got {c_pr}"

    if v1_gt <= v_pr <= v2_gt:
        ref_str = f"{b_gt}, {c_gt}:{v1_gt}" + (f"-{v2_gt}" if v2_gt != v1_gt else "")

        if ref_str == proposed.strip():
            return "Correct", "Exact match"
        else:
            return "Partial", f"Partial match (GT: {ref_str}, proposed: {proposed})"
    else:
        return "Wrong verse", f"Expected verse {v1_gt}-{v2_gt}, got {v_pr}"

def build_result_from_candidates(
    candidates_by_span,
    ref_dict=None,
    reference_str="",
    paragraph_id=None,
    citation="",
    ref_book="",
    ref_chapter="",
    ref_verse="",
    max_distance=0.40,
):
    """
    Convert precomputed candidates into one result row for a given threshold.
    """
    proposed_sources = []

    for span_data in candidates_by_span:
        raw = []
        for match in span_data["matches"]:
            if match["score"] < float(max_distance):
                key = (match["book"], int(match["chapter"]), int(match["verse"]))
                score = float(match["score"])
                raw.append((key, score))

        unique = {}
        for key, score in raw:
            if key not in unique or score < unique[key]:
                unique[key] = score

        for (book, ch, v), score in unique.items():
            proposed_source = f"{book}, {ch}:{v}"
            proposed_sources.append((proposed_source, score))

    proposed_sources.sort(key=lambda x: x[1])

    status = ""
    message = ""
    best_source = ""

    if len(proposed_sources) > 1:
        top_src, top_score = proposed_sources[0]
        best_source = f"{top_src} ({top_score:.2%})"

        if ref_dict is None:
            status = "Multiple options"
            message = f"Multiple suggestions (no ground truth); total: {len(proposed_sources)}"
        else:
            any_correct = any(
                compare_references_from_dict(ref_dict, src)[0] == "Correct"
                for src, _ in proposed_sources
            )
            if any_correct:
                status = "Multiple (including correct one)"
                message = f"Multiple suggestions, at least one is correct (top candidate: {best_source})"
            else:
                status = "Multiple (only wrong)"
                message = f"Multiple suggestions, none matches the ground truth (top candidate: {best_source})"

    elif len(proposed_sources) == 0:
        status = "Not identified"
        best_source = ""
        message = "No references found"

    else:
        best_source, score = proposed_sources[0]

        if not ref_dict:
            status = "New"
            message = f"New reference: {best_source} (score: {score:.2%})"
        else:
            status, msg = compare_references_from_dict(ref_dict, best_source)
            message = f"{msg} (score: {score:.2%})"

    result_entry = {
        "Paragraph_ID": paragraph_id,
        "Text": citation,
        "Reference": reference_str,
        "Proposed_Source": best_source,
        "All_Proposals": "; ".join([src for src, _ in proposed_sources]),
        "Status": status,
        "Message": message,
        "Proposals_Count": len(proposed_sources),
        "max_distance": max_distance,
    }

    if ref_book != "":
        result_entry["REF_book"] = ref_book
    if ref_chapter != "":
        result_entry["REF_chapter"] = ref_chapter
    if ref_verse != "":
        result_entry["REF_verse"] = ref_verse

    return result_entry

def analyze_and_compare_psalms_multi_threshold(
    csv_filepath: str,
    max_distances=(0.20, 0.30, 0.40, 0.50, 0.60, 0.70),
    style: str = "sent",
    delimiter: str = ",",
    text_column: str = "Text",
    ref_book_column: str = "REF_book",
    ref_chapter_column: str = "REF_chapter",
    ref_verse_column: str = "REF_verse",
    paragraph_id_column: str = "paragraph_id",
    verbose: bool = False,
    force_rebuild: bool = False,
    psalm_csv_file: Optional[str] = None,
    num_hits: int = 20,
):
    """
    Fast version: computes candidates once and evaluates several max_distance values.
    Returns:
        results_by_distance: dict[distance] -> DataFrame
    """
    from tqdm.auto import tqdm

    print(f"📂 Loading file: {csv_filepath}")

    nlp = VulgataPsalmsSpaCy(force_rebuild=force_rebuild, psalm_csv_file=psalm_csv_file)
    nlp.load_annoy_index()

    data = pd.read_csv(csv_filepath, sep=delimiter)

    if text_column not in data.columns:
        raise ValueError(f"Column '{text_column}' not found")

    has_ref = all(col in data.columns for col in [ref_book_column, ref_chapter_column, ref_verse_column])
    has_id = paragraph_id_column in data.columns

    data[text_column] = data[text_column].replace("", pd.NA)
    data = data.dropna(subset=[text_column]).reset_index(drop=True)

    print(f"✅ Loaded rows: {len(data)}")
    print(f"⚙️  Settings: style={style}, thresholds={max_distances}\n")

    vector_cache = {}
    prepared_rows = []

    for index, row in tqdm(data.iterrows(), total=len(data), desc=f"Precomputing {text_column}"):
        citation = row[text_column]
        paragraph_id = row[paragraph_id_column] if has_id else index

        if has_ref:
            ref_book = row[ref_book_column]
            ref_chapter = row[ref_chapter_column]
            ref_verse = row[ref_verse_column]

            if not (pd.isna(ref_book) or pd.isna(ref_chapter) or pd.isna(ref_verse)):
                reference_str = f"{ref_book}, {ref_chapter}:{ref_verse}"
                ref_dict = parse_reference_from_columns(ref_book, ref_chapter, ref_verse)
            else:
                reference_str = ""
                ref_dict = None
                ref_book = ""
                ref_chapter = ""
                ref_verse = ""
        else:
            reference_str = ""
            ref_dict = None
            ref_book = ""
            ref_chapter = ""
            ref_verse = ""

        candidates_by_span = nlp.get_span_candidates(
            text=str(citation),
            style=style,
            num_hits=num_hits,
            vector_cache=vector_cache,
        )

        prepared_rows.append({
            "paragraph_id": paragraph_id,
            "citation": citation,
            "reference_str": reference_str,
            "ref_dict": ref_dict,
            "ref_book": ref_book,
            "ref_chapter": ref_chapter,
            "ref_verse": ref_verse,
            "candidates_by_span": candidates_by_span,
        })

    results_by_distance = {}

    for dist in max_distances:
        rows = []

        for item in prepared_rows:
            result_entry = build_result_from_candidates(
                candidates_by_span=item["candidates_by_span"],
                ref_dict=item["ref_dict"],
                reference_str=item["reference_str"],
                paragraph_id=item["paragraph_id"],
                citation=item["citation"],
                ref_book=item["ref_book"],
                ref_chapter=item["ref_chapter"],
                ref_verse=item["ref_verse"],
                max_distance=dist,
            )
            rows.append(result_entry)

        results_by_distance[dist] = pd.DataFrame(rows)

    return results_by_distance


# ============================================================================
# STANDALONE TEST
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("🧪 TEST: VulgataPsalmsSpaCy")
    print("=" * 80 + "\n")

    # If you want to build from a custom file, either:
    # - put it at BASE_DIR/data/psalms_source.csv, OR
    # - pass psalm_csv_file=".../myfile.csv"
    nlp = VulgataPsalmsSpaCy(force_rebuild=False)

    stats = nlp.get_psalms_stats()
    print("\n📊 Psalms database stats:")
    print(f"   Total verses: {stats['total_verses']}")
    print(f"   Number of chapters: {stats['chapter_count']}")
    print(
        f"   Chapters: {stats['chapters'][:10]}..."
        if len(stats["chapters"]) > 10
        else f"   Chapters: {stats['chapters']}"
    )

    test_text = "Beatus vir qui non abiit in consilio impiorum"
    print(f"\n🔍 Test query: {test_text}")

    doc = nlp.create_doc(test_text)
    doc = nlp.annoy_matcher(style="sent", max_distance=0.50)

    print("\n📖 Results:")
    for ent in doc.ents:
        print(f"   Span: {ent.text}")
        if ent._.scripture is not True:
            for match in ent._.scripture:
                print(f"   → Ps {match['chapter']}:{match['verse']}")
                print(f"      Score: {match['score']:.2%}")
                print(f"      Text: {match['latin'][:80]}...")

    print("\n✅ Test finished!")
