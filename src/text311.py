"""
NYC congestion pricing and Manhattan sale prices - 311 text analysis.

Stage 4 of the analysis (PLAN.md, "311 text analysis"): turn 311 text
into a measure of traffic problems and test whether it fell in the toll
zone, relative to the Upper West and East Sides, after January 5, 2025.

The 311 text is short and written by agencies, so the methods are
theme classification and outcome extraction, not sentiment:

    prepare           repair garbled text (ftfy), map boards to the sales
                      format, collapse duplicate calls, build one short
                      document per request (complaint type + descriptor;
                      location type is left out because "street" and
                      "sidewalk" glued unrelated complaints into one topic)
    fit_topics        TF-IDF + NMF topics on the distinct documents; the
                      number of topics is chosen by UMass coherence
    traffic flags     a topic flag (request's main topic has at least
                      MIN_TRAFFIC_WORDS traffic words in its top 8) and a
                      keyword-rule flag, to be scored against hand labels
                      from write_label_sample / score_labels
    resolution_outcomes  phrase rules name each resolution text (summons,
                      action taken, ...); TF-IDF + k-means clusters are
                      the discovery step, reported with how well each
                      cluster matches one outcome
    poisson_did       traffic-complaint counts by area x quarter,
                      Poisson DiD with area and quarter fixed effects,
                      clustered by area; plus an event study and placebo

Area = ZIP code x study group, so a ZIP split by the zone boundary
becomes two areas.

Run from final_nyc/ after `python -m src.ingest --311` and `python -m src.clean`:
    python -m src.text311

Author: Jerry Sun
Course: ALY6630
Date: 2026-11-05
"""

# Standard library imports
import json
import re
import sys
from pathlib import Path

# Third-party imports
import ftfy
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score

# Local imports
from src import features, ingest, zone


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_DIR / "reports"
RESULTS_PATH = REPORTS_DIR / "text311_results.json"
TOPICS_PATH = REPORTS_DIR / "text311_topics.csv"
OUTCOMES_PATH = REPORTS_DIR / "text311_outcomes.csv"
LABEL_SAMPLE_PATH = REPORTS_DIR / "text311_label_sample.csv"
EVENT_CHART_PATH = REPORTS_DIR / "figures" / "text311_event_study.png"

RANDOM_STATE = 42
TOPIC_GRID = range(8, 16)
TOP_WORDS = 10
OUTCOME_K = 8
LABEL_SAMPLE_SIZE = 400
MIN_AREA_REQUESTS = 50  # areas with fewer traffic requests in total are dropped
PLACEBO_START = pd.Timestamp("2023-01-01")

BOROUGH_CODES = {"MANHATTAN": "1", "BRONX": "2", "BROOKLYN": "3", "QUEENS": "4",
                 "STATEN ISLAND": "5"}
# Words that mark a topic, or a request under the keyword rule, as traffic-related.
# Taxi and for-hire-vehicle complaints are about service, not congestion, so
# "taxi" and "hire" are not here.
TRAFFIC_TERMS = {"parking", "parked", "vehicle", "vehicles", "car", "truck", "driveway",
                 "horn", "honking", "idling", "traffic", "hydrant", "double", "bus"}
MIN_TRAFFIC_WORDS = 2
TRAFFIC_PATTERN = re.compile(r"\b(?:" + "|".join(sorted(TRAFFIC_TERMS)) + r")\b")
# A resolution text gets the first outcome whose phrase it contains. Order
# matters: "action was not necessary" must be caught before "took action".
OUTCOME_RULES = [
    ("summons issued", ("summons", "issued a notice of violation")),
    ("no action needed", ("not necessary", "no further action")),
    ("action taken", ("took action", "fix the condition", "towed", "was corrected",
                      "corrected the condition")),
    ("gone on arrival", ("were gone", "condition was gone", "could not be located")),
    ("no violation found", ("no evidence", "no criminal violation", "found no condition",
                            "found no violation", "no violations were issued",
                            "did not observe")),
    ("no outcome stated", ("status for this request is available", "referred",
                           "transferred", "not within the jurisdiction", "see notes",
                           "additional information")),
]
CONFIRMED_OUTCOMES = {"summons issued", "action taken"}


# ---------------------------------------------------------------------------
# Text cleaning and preparation
# ---------------------------------------------------------------------------
def clean_text(text):
    """
    Repair mojibake, lower-case, drop URLs and phone numbers, keep letters.

    "Departmentâ€™s website www.nyc.gov" -> "department s website"
    """
    if pd.isna(text):
        return ""
    text = ftfy.fix_text(str(text)).lower()
    text = re.sub(r"(https?://\S+|www\.\S+|\S+\.(gov|com|org)\S*)", " ", text)
    text = re.sub(r"\d{3}[\s.-]?\d{3}[\s.-]?\d{4}", " ", text)
    text = re.sub(r"[^a-z]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _clean_column(values):
    """clean_text on each distinct value only (the columns repeat heavily)."""
    values = values.astype("string")
    uniques = values.dropna().unique()
    mapping = {u: clean_text(u) for u in uniques}
    return values.map(mapping).fillna("")


def board_codes(boards):
    """
    311 boards -> (borough code, sales-style board).

    "03 MANHATTAN" -> ("1", "103"); "Unspecified MANHATTAN" -> ("1", <NA>).
    """
    parts = boards.astype("string").str.extract(r"^(\d{2}|Unspecified)\s+(.+)$")
    borough = parts[1].str.upper().map(BOROUGH_CODES).astype("string")
    number = parts[0].where(parts[0] != "Unspecified")
    return borough, (borough + number).astype("string")


def prepare(rows):
    """
    Clean the raw 311 rows into one row per distinct request.

    Returns
    -------
    tuple (pd.DataFrame, dict)
        Columns added: created, quarter, doc, resolution, borough and
        community_board in the sales format. Summary has row counts.
    """
    frame = pd.DataFrame({
        "created": pd.to_datetime(rows["created_date"]),
        "complaint_type": rows["complaint_type"].astype("string"),
        "address": rows["incident_address"].astype("string").str.upper().str.strip(),
        "zip": rows["incident_zip"].astype("string").str[:5],
        "latitude": pd.to_numeric(rows["latitude"], errors="coerce"),
        "longitude": pd.to_numeric(rows["longitude"], errors="coerce"),
    })
    frame["borough"], frame["community_board"] = board_codes(rows["community_board"])
    pieces = [_clean_column(rows[c]) for c in ("complaint_type", "descriptor", "location_type")]
    frame["doc"] = (pieces[0] + " " + pieces[1]).str.strip()
    frame["location_type"] = pieces[2]
    frame["resolution"] = _clean_column(rows["resolution_description"])

    before = len(frame)
    hour = frame["created"].dt.floor("h")
    has_address = frame["address"].notna()
    duplicate = has_address & pd.DataFrame(
        {"t": frame["complaint_type"], "a": frame["address"], "h": hour}).duplicated()
    frame = frame[~duplicate].reset_index(drop=True)
    frame["quarter"] = features.quarter_label(frame["created"])
    return frame, {"rows_in": int(before), "duplicate_calls_dropped": int(duplicate.sum()),
                   "rows_out": len(frame)}


# ---------------------------------------------------------------------------
# Topics and traffic flags
# ---------------------------------------------------------------------------
def _doc_counts(frame):
    counts = frame.loc[frame["doc"] != "", "doc"].value_counts()
    return counts.index.to_list(), counts.to_numpy(dtype=float)


def umass_coherence(top_words_per_topic, binary, vocab, weights):
    """
    Mean UMass coherence over topics, with each distinct document weighted
    by how many requests it stands for:
        C = mean over word pairs (i ranked above j) of log((D(i, j) + 1) / D(j))
    """
    index = {w: i for i, w in enumerate(vocab)}
    scores = []
    for words in top_words_per_topic:
        cols = [index[w] for w in words]
        present = binary[:, cols]
        df = np.asarray(present.T @ weights).ravel()
        pairs = []
        for i in range(1, len(cols)):
            for j in range(i):
                both = np.asarray(present[:, i].multiply(present[:, j]).T @ weights).item()
                pairs.append(np.log((both + 1) / df[j]))
        scores.append(np.mean(pairs))
    return float(np.mean(scores))


def fit_topics(docs, weights, grid=TOPIC_GRID, top_words=TOP_WORDS):
    """
    TF-IDF + NMF on the distinct documents; rows are scaled by sqrt(count)
    so common requests weigh more without drowning the rare ones.

    Returns
    -------
    dict
        k, coherence by k, the fitted vectorizer and model, the topic of
        each document, and each topic's top words and traffic label.
    """
    vectorizer = TfidfVectorizer(stop_words="english", min_df=1)
    x = vectorizer.fit_transform(docs)
    scaled = x.multiply(np.sqrt(weights)[:, None]).tocsr()
    vocab = vectorizer.get_feature_names_out()
    binary = (x > 0).astype(float).tocsr()

    fits = {}
    for k in grid:
        nmf = NMF(n_components=k, init="nndsvda", random_state=RANDOM_STATE, max_iter=500)
        nmf.fit(scaled)
        words = [[vocab[i] for i in row.argsort()[::-1][:top_words]] for row in nmf.components_]
        fits[k] = (nmf, words, umass_coherence(words, binary, vocab, weights))

    best_k = max(fits, key=lambda k: fits[k][2])
    nmf, words, _ = fits[best_k]
    topic_of_doc = nmf.transform(x).argmax(axis=1)
    is_traffic = [sum(w in TRAFFIC_TERMS for w in ws[:8]) >= MIN_TRAFFIC_WORDS for ws in words]
    return {"k": best_k, "coherence": {k: fits[k][2] for k in fits}, "words": words,
            "traffic_topic": is_traffic, "topic_of_doc": topic_of_doc}


def keyword_flag(docs):
    """True where the document contains a traffic term."""
    return pd.Series(docs).str.contains(TRAFFIC_PATTERN).to_numpy()


def add_flags(frame, topics, docs):
    """topic, traffic_topic and traffic_keyword columns on every request."""
    frame = frame.copy()
    topic = pd.Series(topics["topic_of_doc"], index=docs)
    frame["topic"] = frame["doc"].map(topic).astype("Int64")
    traffic_topics = {i for i, t in enumerate(topics["traffic_topic"]) if t}
    frame["traffic_topic"] = frame["topic"].isin(traffic_topics)
    keyword = pd.Series(keyword_flag(docs), index=docs)
    frame["traffic_keyword"] = frame["doc"].map(keyword).fillna(False).astype(bool)
    return frame


# ---------------------------------------------------------------------------
# Hand-label validation
# ---------------------------------------------------------------------------
def write_label_sample(frame, path=LABEL_SAMPLE_PATH, n=LABEL_SAMPLE_SIZE):
    """
    A random sample for two people to label blind (label_a, label_b: 1 if
    the request is about traffic or vehicles, else 0). An existing file is
    never overwritten, so labels already typed in are kept.
    """
    if path.exists():
        return False
    sample = frame.sample(n=min(n, len(frame)), random_state=RANDOM_STATE)
    out = sample[["complaint_type", "doc", "resolution"]].copy()
    out.insert(0, "sample_id", sample.index)
    out["label_a"], out["label_b"] = "", ""
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return True


def score_labels(frame, path=LABEL_SAMPLE_PATH):
    """
    Agreement between labelers and precision/recall/F1 of each flag.

    Rows where the two labels disagree are scored on label_a; rows with a
    blank label are skipped. Returns None until any labels exist.
    """
    if not path.exists():
        return None
    labels = pd.read_csv(path)
    labels = labels.dropna(subset=["label_a", "label_b"])
    if labels.empty:
        return None
    a, b = labels["label_a"].astype(int), labels["label_b"].astype(int)
    flags = frame.loc[labels["sample_id"]]
    result = {"n": len(labels), "kappa": float(cohen_kappa_score(a, b))}
    for column in ("traffic_topic", "traffic_keyword"):
        pred = flags[column].astype(int).to_numpy()
        result[column] = {"precision": float(precision_score(a, pred, zero_division=0)),
                          "recall": float(recall_score(a, pred, zero_division=0)),
                          "f1": float(f1_score(a, pred, zero_division=0))}
    return result


# ---------------------------------------------------------------------------
# Resolution outcomes
# ---------------------------------------------------------------------------
def name_outcome(text):
    """First OUTCOME_RULES outcome whose phrase is in the cleaned text, else "other"."""
    for name, phrases in OUTCOME_RULES:
        if any(phrase in text for phrase in phrases):
            return name
    return "other"


def resolution_outcomes(frame, k=OUTCOME_K):
    """
    TF-IDF + k-means on the distinct resolution texts, weighted by count.

    Returns
    -------
    tuple (pd.Series, pd.DataFrame)
        outcome per distinct resolution text (phrase rules), and one row
        per k-means cluster (top terms, its main outcome, purity = share of
        its requests with that outcome, requests, an example) for review.
    """
    counts = frame.loc[frame["resolution"] != "", "resolution"].value_counts()
    texts, weights = counts.index.to_list(), counts.to_numpy(dtype=float)
    x = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1).fit(texts)
    vocab = x.get_feature_names_out()
    matrix = x.transform(texts)
    kmeans = KMeans(n_clusters=min(k, len(texts)), n_init=10, random_state=RANDOM_STATE)
    cluster = kmeans.fit_predict(matrix, sample_weight=weights)

    outcome = pd.Series([name_outcome(text) for text in texts], index=texts)
    rows = []
    for c, centre in enumerate(kmeans.cluster_centers_):
        members = cluster == c
        by_outcome = pd.Series(weights[members]).groupby(outcome.to_numpy()[members]).sum()
        rows.append({"cluster": c, "outcome": by_outcome.idxmax(),
                     "purity": round(float(by_outcome.max() / by_outcome.sum()), 3),
                     "top_terms": ", ".join(vocab[i] for i in centre.argsort()[::-1][:8]),
                     "requests": int(weights[members].sum()),
                     "example": texts[int(np.flatnonzero(members)[weights[members].argmax()])]})
    return outcome, pd.DataFrame(rows).sort_values("requests", ascending=False)


# ---------------------------------------------------------------------------
# Counts and the mechanism test
# ---------------------------------------------------------------------------
def count_panel(frame, flag="traffic_topic", groups=("zone", "comparison")):
    """
    Traffic requests per area (ZIP x group) and quarter, zeros filled in.
    Areas with fewer than MIN_AREA_REQUESTS requests in total are dropped.
    """
    rows = frame[frame[flag] & frame["group"].isin(groups) & frame["zip"].notna()]
    rows = rows.assign(area=rows["zip"] + "-" + rows["group"])
    counts = rows.groupby(["area", "quarter"]).size()
    totals = counts.groupby(level="area").sum()
    keep = totals[totals >= MIN_AREA_REQUESTS].index
    quarters = sorted(frame["quarter"].unique())
    grid = pd.MultiIndex.from_product([keep, quarters], names=["area", "quarter"])
    panel = counts.reindex(grid, fill_value=0).rename("count").reset_index()
    panel["treated"] = panel["area"].str.endswith("-zone").astype(int)
    panel["post"] = (pd.PeriodIndex(panel["quarter"], freq="Q").start_time
                     >= features.TOLL_START.to_period("Q").start_time).astype(int)
    return panel


def _poisson(formula, panel):
    panel = panel.reset_index(drop=True)
    return smf.poisson(formula, data=panel).fit(
        disp=0, maxiter=200, cov_type="cluster",
        cov_kwds={"groups": pd.factorize(panel["area"])[0]})


def poisson_did(panel, post_column="post"):
    """exp(delta) - 1 for treated x post, with area and quarter fixed effects."""
    term = f"treated:{post_column}"
    fit = _poisson(f"count ~ C(area) + C(quarter) + {term}", panel)
    beta, se = fit.params[term], fit.bse[term]
    return {"coef": float(beta), "se": float(se), "p": float(fit.pvalues[term]),
            "pct": float(np.expm1(beta) * 100),
            "ci_pct": [float(np.expm1(beta - 1.96 * se) * 100),
                       float(np.expm1(beta + 1.96 * se) * 100)],
            "areas": int(panel["area"].nunique()), "requests": int(panel["count"].sum())}


def poisson_event_study(panel, reference=features.REFERENCE_QUARTER):
    """treated x quarter coefficients (log points) relative to the reference quarter."""
    panel = panel.copy()
    quarters = sorted(panel["quarter"].unique())
    terms = []
    for q in quarters:
        if q != reference:
            column = f"zq_{q}"
            panel[column] = ((panel["quarter"] == q) & (panel["treated"] == 1)).astype(int)
            terms.append(column)
    fit = _poisson("count ~ C(area) + C(quarter) + " + " + ".join(terms), panel)
    ci = fit.conf_int()
    rows = []
    for q in quarters:
        if q == reference:
            rows.append({"quarter": q, "coef": 0.0, "ci_low": 0.0, "ci_high": 0.0})
        else:
            c = f"zq_{q}"
            rows.append({"quarter": q, "coef": float(fit.params[c]),
                         "ci_low": float(ci.loc[c, 0]), "ci_high": float(ci.loc[c, 1])})
    return pd.DataFrame(rows)


def plot_event_study(coefs, path=EVENT_CHART_PATH):
    """Zone-comparison gap in traffic complaints by quarter, in percent."""
    import matplotlib.pyplot as plt

    x = np.arange(len(coefs))
    pct = lambda v: np.expm1(v) * 100
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.axhline(0, color="#888888", linewidth=0.8)
    ax.fill_between(x, pct(coefs["ci_low"]), pct(coefs["ci_high"]), color="#4C78A8",
                    alpha=0.2, linewidth=0)
    ax.plot(x, pct(coefs["coef"]), color="#4C78A8", marker="o", markersize=3, linewidth=1.5)
    positions = {q: i for i, q in enumerate(coefs["quarter"])}
    for label, date in features.KEY_DATES.items():
        q = str(date.to_period("Q"))
        if q in positions:
            ax.axvline(positions[q], color="#555555", linestyle="--", linewidth=0.8)
            ax.annotate(label, (positions[q], ax.get_ylim()[1]), rotation=90, va="top",
                        ha="right", fontsize=8, color="#555555")
    ax.set_xticks(x[::2], coefs["quarter"].iloc[::2], rotation=90, fontsize=8)
    ax.set_ylabel("Zone vs comparison, % difference")
    ax.set_title(f"Traffic-related 311 complaints, reference {features.REFERENCE_QUARTER}")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------
def load_raw(raw_dir=ingest.BRONZE_311_DIR):
    """All monthly 311 files as one frame."""
    files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No 311 files in {raw_dir}; run python -m src.ingest --311")
    return pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)


def run_text311(results_path=RESULTS_PATH):
    """Every step on the pulled 311 data; write tables, the label sample and results."""
    frame, prep = prepare(load_raw())
    frame, groups = zone.assign_groups(frame, zone.load_zone_polygon())

    docs, weights = _doc_counts(frame)
    topics = fit_topics(docs, weights)
    frame = add_flags(frame, topics, docs)
    topic_requests = frame["topic"].value_counts()
    pd.DataFrame({"topic": range(topics["k"]),
                  "top_words": [", ".join(w) for w in topics["words"]],
                  "traffic": topics["traffic_topic"],
                  "requests": [int(topic_requests.get(i, 0)) for i in range(topics["k"])]}
                 ).to_csv(TOPICS_PATH, index=False)

    outcome_of, outcome_table = resolution_outcomes(frame)
    outcome_table.to_csv(OUTCOMES_PATH, index=False)
    frame["outcome"] = frame["resolution"].map(outcome_of).fillna("none")
    frame["confirmed"] = frame["outcome"].isin(CONFIRMED_OUTCOMES)
    write_label_sample(frame)

    traffic = frame[frame["traffic_topic"] & frame["group"].isin(["zone", "comparison"])]
    traffic = traffic.assign(post_toll=traffic["created"] >= features.TOLL_START)
    confirmed_share = traffic.groupby(["group", "post_toll"])["confirmed"].mean().round(3)

    panel = count_panel(frame)
    placebo = panel[panel["quarter"] < "2025Q1"].copy()
    placebo["placebo_post"] = (pd.PeriodIndex(placebo["quarter"], freq="Q").start_time
                               >= PLACEBO_START).astype(int)
    frame["traffic_confirmed"] = frame["traffic_topic"] & frame["confirmed"]
    coefs = poisson_event_study(panel)
    plot_event_study(coefs)

    results = {
        "prepare": prep,
        "groups": groups["groups"],
        "topics": {"k": topics["k"], "coherence": topics["coherence"],
                   "traffic_topics": [", ".join(w[:6]) for w, t in
                                      zip(topics["words"], topics["traffic_topic"]) if t]},
        "flag_agreement": float((frame["traffic_topic"] == frame["traffic_keyword"]).mean()),
        "traffic_share": {"topic": float(frame["traffic_topic"].mean()),
                          "keyword": float(frame["traffic_keyword"].mean())},
        "confirmed_share": {f"{g}_{'post' if p else 'pre'}": float(v)
                            for (g, p), v in confirmed_share.items()},
        "label_validation": score_labels(frame),
        "did_traffic_topic": poisson_did(panel),
        "did_traffic_keyword": poisson_did(count_panel(frame, flag="traffic_keyword")),
        "did_traffic_confirmed": poisson_did(count_panel(frame, flag="traffic_confirmed")),
        "did_placebo_2023": poisson_did(placebo, post_column="placebo_post"),
        "event_study": coefs.to_dict(orient="records"),
    }
    results_path.write_text(json.dumps(results, indent=2, default=str))
    return results


if __name__ == "__main__":
    out = run_text311()
    print(json.dumps({k: out[k] for k in ("prepare", "topics", "traffic_share",
                                          "confirmed_share", "did_traffic_topic",
                                          "did_traffic_keyword", "did_traffic_confirmed",
                                          "did_placebo_2023")}, indent=2))
    sys.exit(0)
