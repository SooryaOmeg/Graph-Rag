import gzip, json, random
import pandas as pd

SAMPLE_SIZE = 15000
records = []

with gzip.open("part_0005.gz", "rt", encoding="utf-8") as f:
    for i, line in enumerate(f):
        rec = json.loads(line)
        if len(records) < SAMPLE_SIZE:
            records.append(rec)
        else:
            j = random.randint(0, i)
            if j < SAMPLE_SIZE:
                records[j] = rec

print("Sample ready:", len(records))

authors = []
institutions = []
topics = []
edges_affil = []
edges_topic = []

for r in records:
    aid = r.get("id")
    if not aid:
        continue

    authors.append({
        "id": aid,
        "name": r.get("display_name"),
        "works": r.get("works_count", 0),
        "cited": r.get("cited_by_count", 0),
        "h_index": r.get("summary_stats", {}).get("h_index"),
        "i10_index": r.get("summary_stats", {}).get("i10_index"),
    })

    for aff in r.get("affiliations", []):
        inst = aff.get("institution")
        if not inst or not inst.get("id"):
            continue
        institutions.append({
            "id": inst["id"],
            "name": inst.get("display_name"),
            "country": inst.get("country_code"),
            "type": inst.get("type"),
        })
        edges_affil.append({
            "author_id": aid,
            "institution_id": inst["id"],
            "years": aff.get("years", [])   # e.g. [2024, 2025]
        })

    for t in r.get("topics", []):
        tid = t.get("id")
        if not tid:
            continue
        topics.append({
            "id": tid,
            "name": t.get("display_name"),
            "subfield": t.get("subfield", {}).get("display_name"),
            "field": t.get("field", {}).get("display_name"),
            "domain": t.get("domain", {}).get("display_name"),
        })
        edges_topic.append({
            "author_id": aid,
            "topic_id": tid,
            "count": t.get("count", 0),
            "score": t.get("score"),
        })

# --- Build DataFrames ---
df_authors      = pd.DataFrame(authors).drop_duplicates(subset="id")
df_institutions = pd.DataFrame(institutions).drop_duplicates(subset="id")
df_topics       = pd.DataFrame(topics).drop_duplicates(subset="id")

# Edges: explode years so each (author, institution, year) is one row
df_affil = pd.DataFrame(edges_affil)
df_affil = df_affil.explode("years").rename(columns={"years": "year"})
df_affil = df_affil.drop_duplicates()

df_topic_edges = pd.DataFrame(edges_topic).drop_duplicates(subset=["author_id", "topic_id"])

# --- Save ---
df_authors.to_csv("authors.csv", index=False)
df_institutions.to_csv("institutions.csv", index=False)
df_topics.to_csv("topics.csv", index=False)
df_affil.to_csv("author_institution.csv", index=False)
df_topic_edges.to_csv("author_topic.csv", index=False)

print(f"Authors: {len(df_authors)}, Institutions: {len(df_institutions)}, Topics: {len(df_topics)}")
print(f"Affil edges: {len(df_affil)}, Topic edges: {len(df_topic_edges)}")