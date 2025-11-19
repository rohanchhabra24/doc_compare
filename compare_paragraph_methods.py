#!/usr/bin/env python3
"""
compare_paragraphs_mean.py

Minimal script producing:
 - paragraph_index.csv     (all paragraphs with IDs)
 - paragraph_comparison.csv (one row per source paragraph with best dest match, mean-pooling similarity, coverage, decision, notes)
 - paragraph_diffs.html     (side-by-side highlights of unmatched/unique words)

Usage:
    python compare_paragraphs_mean.py docA.pdf docB.pdf [--outdir OUTDIR]

Requirements:
    pip install sentence-transformers PyPDF2 pandas numpy scikit-learn
"""
import os
os.environ["TRANSFORMERS_NO_TF"] = "1"  # avoid TensorFlow import issues

import sys
import re
import argparse
from datetime import datetime
import html
import math

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader

# ------------------ Config / thresholds (tweakable) ------------------
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 64

WORD_MATCH_THRESHOLD = 0.75   # per-word cosine threshold (0..1) for being considered "matched"
HIGH_SIM = 0.85               # mean similarity threshold
MID_SIM = 0.65
COVERAGE_HIGH = 0.70
COVERAGE_LOW = 0.35

# ------------------ Utilities ------------------
WORD_RE = re.compile(r"[A-Za-z0-9À-ÖØ-öø-ÿ']+", flags=re.UNICODE)

def extract_text_from_pdf(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"PDF not found: {path}")
    reader = PdfReader(path)
    pages = [p.extract_text() or "" for p in reader.pages]
    return "\n".join(pages)

def split_paragraphs(text):
    text = text.replace('\r\n', '\n').replace('\r', '\n').strip()
    if not text:
        return []
    paras = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    if len(paras) > 1:
        return paras
    lines = [ln.strip() for ln in text.split('\n') if ln.strip()]
    if len(lines) > 1:
        avg_len = sum(len(ln) for ln in lines) / len(lines)
        if avg_len < 200 and len(lines) >= 2:
            return lines
    sents = re.split(r'(?<=[.!?;])\s+', text)
    sents = [s.strip() for s in sents if s.strip()]
    if not sents:
        return [text.strip()]
    n = 3
    out = []
    for i in range(0, len(sents), n):
        out.append(" ".join(sents[i:i+n]))
    return out

def tokenize_paragraphs(paragraphs):
    words = []
    mapping = []  # list of dicts: {'para_idx': int, 'word_idx_in_para': int, 'text': str}
    para_word_indices = []  # list of lists: indices of words belonging to each paragraph
    cur_index = 0
    for pi, p in enumerate(paragraphs):
        toks = WORD_RE.findall(p)
        idxs = []
        for wi, w in enumerate(toks):
            words.append(w)
            mapping.append({'para_idx': pi, 'word_idx_in_para': wi, 'text': w})
            idxs.append(cur_index)
            cur_index += 1
        para_word_indices.append(idxs)
    return words, mapping, para_word_indices

def embed_unique_tokens(unique_texts, model_name=MODEL_NAME, batch_size=BATCH_SIZE):
    model = SentenceTransformer(model_name)
    embs = model.encode(unique_texts, batch_size=batch_size, convert_to_numpy=True,
                        show_progress_bar=False, normalize_embeddings=True)
    return np.array(embs, dtype=np.float32)

def normalize_rows(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1e-9
    return X / norms

# ------------------ Decision function ------------------
def decide_action(mean_sim, coverage_AinB, coverage_BinA):
    """
    Return decision string and a short reason note.
    Uses thresholds defined above.
    """
    if mean_sim >= HIGH_SIM and coverage_AinB >= COVERAGE_HIGH and coverage_BinA >= COVERAGE_HIGH:
        return "Keep (duplicate)", "High similarity and high mutual coverage"
    if mean_sim >= HIGH_SIM and coverage_AinB >= COVERAGE_HIGH and coverage_BinA < COVERAGE_LOW:
        return "Move source -> destination", "Source covers destination content; destination missing many source tokens"
    if mean_sim >= HIGH_SIM and coverage_BinA >= COVERAGE_HIGH and coverage_AinB < COVERAGE_LOW:
        return "Move destination -> source", "Destination covers source content; source missing many destination tokens"
    if mean_sim >= MID_SIM:
        return "Review / Merge", "Moderate similarity — suggest manual review/merge"
    return "Keep / Different", "Low similarity — treat as different content"

# ------------------ HTML diff utilities ------------------
def highlight_paragraph_pair_html(src_tokens, src_best_scores, dest_tokens, dest_best_scores, thr=WORD_MATCH_THRESHOLD):
    """
    Returns an HTML snippet with source tokens highlighting tokens with best_score < thr in red,
    and destination tokens with best_score < thr in green.
    """
    def highlight_list(tokens, best_scores, low_color="#ffd6d6"):  # red tint
        parts = []
        for tok, sc in zip(tokens, best_scores):
            esc = html.escape(tok)
            if sc < thr:
                parts.append(f'<span style="background:{low_color};padding:0 2px;border-radius:2px">{esc}</span>')
            else:
                parts.append(esc)
        return " ".join(parts)

    src_html = highlight_list(src_tokens, src_best_scores, low_color="#ffd6d6")
    dest_html = highlight_list(dest_tokens, dest_best_scores, low_color="#d6ffd6")  # green tint
    return src_html, dest_html

# ------------------ Main pipeline ------------------
def main(pdfA, pdfB, out_base="comparison_output"):
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    run_folder = os.path.join(out_base, f"{ts}_run")
    os.makedirs(run_folder, exist_ok=True)

    # 1) extract & paragraphs
    textA = extract_text_from_pdf(pdfA)
    textB = extract_text_from_pdf(pdfB)
    parasA = split_paragraphs(textA)
    parasB = split_paragraphs(textB)
    print(f"Paragraphs: A={len(parasA)}, B={len(parasB)}")

    # 2) tokenize
    A_words, A_map, A_para_idx = tokenize_paragraphs(parasA)
    B_words, B_map, B_para_idx = tokenize_paragraphs(parasB)
    print(f"Words: A={len(A_words)}, B={len(B_words)}")

    # 3) write paragraph_index.csv
    idx_rows = []
    for i, p in enumerate(parasA):
        idx_rows.append({"file":"A","para_id":f"A_para_{i+1}","para_text":p,"num_words":len(A_para_idx[i]), "start_snippet": (p[:140] + "...") if len(p)>140 else p})
    for j, p in enumerate(parasB):
        idx_rows.append({"file":"B","para_id":f"B_para_{j+1}","para_text":p,"num_words":len(B_para_idx[j]), "start_snippet": (p[:140] + "...") if len(p)>140 else p})
    idx_df = pd.DataFrame(idx_rows)
    idx_csv = os.path.join(run_folder, "paragraph_index.csv")
    idx_df.to_csv(idx_csv, index=False)
    print("Saved paragraph_index.csv")

    # 4) dedupe unique tokens and embed
    unique_index = {}
    unique_texts = []
    A_idx_map = []
    B_idx_map = []

    for w in A_words:
        k = w.lower()
        if k not in unique_index:
            unique_index[k] = len(unique_texts)
            unique_texts.append(w)
        A_idx_map.append(unique_index[k])

    for w in B_words:
        k = w.lower()
        if k not in unique_index:
            unique_index[k] = len(unique_texts)
            unique_texts.append(w)
        B_idx_map.append(unique_index[k])

    print(f"Unique tokens to embed: {len(unique_texts)}")

    if len(unique_texts) == 0:
        raise RuntimeError("No tokens found to embed in documents.")

    unique_embs = embed_unique_tokens(unique_texts)
    dim = unique_embs.shape[1]

    # 5) map back to per-word embeddings
    A_emb_words = unique_embs[np.array(A_idx_map)] if len(A_idx_map)>0 else np.zeros((0,dim), dtype=np.float32)
    B_emb_words = unique_embs[np.array(B_idx_map)] if len(B_idx_map)>0 else np.zeros((0,dim), dtype=np.float32)

    # 6) paragraph embeddings via MEAN pooling (mean of word embeddings)
    def mean_para_embs(num_para, para_word_idx, emb_words, dim):
        out = np.zeros((num_para, dim), dtype=np.float32)
        for i in range(num_para):
            idxs = para_word_idx[i]
            if idxs:
                out[i] = np.mean(emb_words[idxs, :], axis=0)
            else:
                out[i] = np.zeros((dim,), dtype=np.float32)
        return out

    A_para_embs = mean_para_embs(len(parasA), A_para_idx, A_emb_words, dim)
    B_para_embs = mean_para_embs(len(parasB), B_para_idx, B_emb_words, dim)

    A_para_embs = normalize_rows(A_para_embs)
    B_para_embs = normalize_rows(B_para_embs)

    # 7) paragraph similarity matrix (mean pooling)
    sim_para = np.dot(A_para_embs, B_para_embs.T)  # cosine since normalized
    sim_para = np.clip(sim_para, -1.0, 1.0)

    # 8) compute word-word sim matrix once for coverage and diffs
    if A_emb_words.size == 0 or B_emb_words.size == 0:
        sim_words = np.zeros((len(A_words), len(B_words)), dtype=float)
    else:
        sim_words = np.dot(A_emb_words, B_emb_words.T)
        sim_words = np.clip(sim_words, -1.0, 1.0)

    # 9) For each source paragraph, find best matching destination paragraph (highest mean sim),
    #     compute coverage metrics and decision, and build comparison row
    comp_rows = []
    html_blocks = []
    for ai in range(len(parasA)):
        # pick best B index
        if len(parasB) == 0:
            best_b = None
            best_sim = 0.0
        else:
            best_b = int(sim_para[ai].argmax())
            best_sim = float(sim_para[ai, best_b])

        # coverage: fraction of A words whose best match in B (over all B words) >= WORD_MATCH_THRESHOLD
        idxs_a = A_para_idx[ai]
        if not idxs_a or len(B_words) == 0:
            coverage_AinB = 0.0
        else:
            # for each word index in A, take its best score across all B words
            best_scores_for_a = sim_words[idxs_a, :].max(axis=1)
            coverage_AinB = float((best_scores_for_a >= WORD_MATCH_THRESHOLD).sum()) / float(len(best_scores_for_a))

        # coverage_BinA: for words in chosen B paragraph, check best match in entire A
        if best_b is None:
            coverage_BinA = 0.0
        else:
            idxs_b = B_para_idx[best_b]
            if not idxs_b or len(A_words) == 0:
                coverage_BinA = 0.0
            else:
                # for each word in B paragraph, find best in all A words (columns)
                best_scores_for_b = sim_words[:, idxs_b].max(axis=0)
                coverage_BinA = float((best_scores_for_b >= WORD_MATCH_THRESHOLD).sum()) / float(len(best_scores_for_b))

        # decision
        decision, note = decide_action(best_sim, coverage_AinB, coverage_BinA)

        # notes can include short snippets of unmatched words
        # collect up to 5 unmatched words from A and B for quick note
        unmatched_A = []
        unmatched_B = []
        if idxs_a and len(B_words) > 0:
            best_scores_a = sim_words[idxs_a, :].max(axis=1)
            for idx_local, sc in zip(idxs_a, best_scores_a):
                if sc < WORD_MATCH_THRESHOLD:
                    unmatched_A.append(A_map[idx_local]['text'])
                    if len(unmatched_A) >= 5: break
        if best_b is not None:
            idxs_b = B_para_idx[best_b]
            if idxs_b and len(A_words) > 0:
                best_scores_b = sim_words[:, idxs_b].max(axis=0)
                for idx_local, sc in zip(idxs_b, best_scores_b):
                    if sc < WORD_MATCH_THRESHOLD:
                        unmatched_B.append(B_map[idx_local]['text'])
                        if len(unmatched_B) >= 5: break

        notes = []
        if unmatched_A:
            notes.append("A_extra: " + "; ".join(unmatched_A))
        if unmatched_B:
            notes.append("B_extra: " + "; ".join(unmatched_B))
        notes_str = " | ".join(notes) if notes else note

        # add row
        comp_rows.append({
            "source_file": os.path.basename(pdfA),
            "source_para_id": f"A_para_{ai+1}",
            "source_para_text": parasA[ai],
            "dest_file": os.path.basename(pdfB) if best_b is not None else "",
            "dest_para_id": f"B_para_{best_b+1}" if best_b is not None else "",
            "dest_para_text": parasB[best_b] if best_b is not None else "",
            "similarity_pct": round(best_sim * 100.0, 4),
            "coverage_AinB_pct": round(coverage_AinB * 100.0, 2),
            "coverage_BinA_pct": round(coverage_BinA * 100.0, 2),
            "decision": decision,
            "notes": notes_str
        })

        # HTML diff for this pair
        # compute per-token best scores for the matched pair (A tokens -> B-paragraph tokens, B tokens -> A-paragraph tokens)
        if best_b is not None:
            # A words best scores restricted to B paragraph tokens
            if idxs_a and idxs_b:
                a_vs_b = sim_words[np.ix_(idxs_a, idxs_b)]
                a_best_local = a_vs_b.max(axis=1)  # per A word
                b_best_local = a_vs_b.max(axis=0)  # per B word
            else:
                a_best_local = np.array([], dtype=float)
                b_best_local = np.array([], dtype=float)
            # prepare token lists
            src_tokens = [A_map[i]['text'] for i in idxs_a] if idxs_a else []
            dest_tokens = [B_map[j]['text'] for j in idxs_b] if idxs_b else []
            # highlight html
            src_html, dest_html = highlight_paragraph_pair_html(src_tokens, a_best_local.tolist(), dest_tokens, b_best_local.tolist(), thr=WORD_MATCH_THRESHOLD)
        else:
            src_html = html.escape(parasA[ai])
            dest_html = ""

        # wrap block
        block = f"""
        <div style="border:1px solid #ccc;padding:12px;margin:10px 0;">
          <div style="font-weight:600;margin-bottom:6px;">Source: A_para_{ai+1} — Similarity: {round(best_sim*100,4)}% — Decision: {decision}</div>
          <div style="display:flex;gap:12px;">
            <div style="flex:1">
              <div style="font-size:0.9em;color:#444;margin-bottom:6px"><strong>Source text</strong></div>
              <div style="background:#fff;padding:10px;border-radius:4px;line-height:1.45">{src_html}</div>
            </div>
            <div style="flex:1">
              <div style="font-size:0.9em;color:#444;margin-bottom:6px"><strong>Destination (best match)</strong></div>
              <div style="background:#fff;padding:10px;border-radius:4px;line-height:1.45">{dest_html}</div>
            </div>
          </div>
          <div style="margin-top:8px;color:#666;font-size:0.9em;"><strong>Notes:</strong> {html.escape(notes_str)}</div>
        </div>
        """
        html_blocks.append(block)

    # 10) save paragraph_comparison.csv (best match per source paragraph)
    comp_df = pd.DataFrame(comp_rows)
    comp_csv = os.path.join(run_folder, "paragraph_comparison.csv")
    comp_df.to_csv(comp_csv, index=False)
    print("Saved paragraph_comparison.csv")

    # 11) save paragraph_diffs.html
    html_path = os.path.join(run_folder, "paragraph_diffs.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write("<!doctype html><html><head><meta charset='utf-8'><title>Paragraph diffs</title></head><body style='font-family:Arial,Helvetica,sans-serif;padding:18px;'>")
        f.write(f"<h2>Paragraph diffs — run {ts}</h2>\n")
        f.write("<p>Legend: <span style='background:#ffd6d6;padding:0 6px;border-radius:3px'>A-unique/low-match</span> &nbsp; <span style='background:#d6ffd6;padding:0 6px;border-radius:3px'>B-unique/low-match</span></p>\n")
        for b in html_blocks:
            f.write(b)
        f.write("</body></html>")
    print("Saved paragraph_diffs.html")

    print("Done. Outputs in:", os.path.abspath(run_folder))
    return 0

# ------------------ entrypoint ------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="compare_paragraphs_mean.py")
    parser.add_argument("pdfA", help="path to source PDF (A)")
    parser.add_argument("pdfB", help="path to destination PDF (B)")
    parser.add_argument("--outdir", default="comparison_output", help="base output directory")
    args = parser.parse_args()
    rc = main(args.pdfA, args.pdfB, out_base=args.outdir)
    sys.exit(rc)
