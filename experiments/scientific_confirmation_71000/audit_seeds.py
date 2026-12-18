import csv, json, re, sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

source = Path(sys.argv[1])
root = Path(__file__).parent
start, stop = 71000, 71599
counts = Counter()
known = set()
conflicts = []
text_hits = []
for p in source.rglob("*"):
    if not p.is_file() or any(part in (".git", "__pycache__", ".venv") for part in p.relative_to(source).parts):
        continue
    if p.suffix.lower() == ".csv":
        counts["csv_files"] += 1
        with p.open(encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            keys = [k for k in reader.fieldnames or [] if k and (k.lower() in
                    ("seed","training_seed","episode_seed","evaluation_seed","eval_seed","validation_seed"))]
            for r in reader if keys else ():
                for k in keys:
                    if str(r.get(k,"")).isdigit():
                        n = int(r[k])
                        known.add(n)
                        counts["seed_values"] += 1
                        if start <= n <= stop:
                            conflicts.append((str(p.relative_to(source)),n))
    elif p.suffix == ".zip" and "models" in p.relative_to(source).parts or (
            p.suffix == ".zip" and p.name.startswith("step")):
        with ZipFile(p) as z:
            if "data" in z.namelist():
                d = json.loads(z.read("data"))
                if isinstance(d.get("seed"),int):
                    n = d["seed"]
                    known.add(n)
                    counts["training_checkpoint_seed_values"] += 1
                    if start <= n <= stop:
                        conflicts.append((str(p.relative_to(source)), n))
    elif p.suffix in (".py",".json",".md",".txt",".docx",".pptx"):
        counts["text_and_document_files"] += 1
        if p.suffix in (".docx",".pptx"):
            with ZipFile(p) as z:
                raw = " ".join(re.sub("<[^>]*>","",re.sub(r"</(?:w|a):p>", "\n",z.read(n).decode("utf-8",errors="replace")))
                               for n in z.namelist()
                               if n == "word/document.xml" or re.match(r"ppt/slides/slide\d+.xml$",n))
        else:
            b = p.read_bytes()
            raw = b.decode("utf-16" if b.startswith((b"\xff\xfe",b"\xfe\xff")) else "utf-8-sig", errors="replace")
        # Literal seed/range hints in source, metadata, and narrative artifacts.
        for line in raw.splitlines():
            if re.search(r"\b71[_, ]?[0-5][0-9]{2}\b",line) and re.search(r"seed|range|validation|confirm",line,re.I):
                text_hits.append((str(p.relative_to(source)),line[:250]))
assert not conflicts and not text_hits, (conflicts, text_hits)
ranges = []
for n in sorted(known):
    if ranges and n == ranges[-1][1]+1:
        ranges[-1][1] = n
    else:
        ranges.append([n,n])
result = {
    "confirmation_range_inclusive":[start,stop],
    "recorded_seed_ranges_from_files":ranges,
    "historical_protocol_ranges_from_source_reports_and_conversation":{
      "baselines":[42,241],"pilot_evaluation":[10000,10299],
      "validation":[20000,20089],"phase_11_confirmation":[40000,40599],
      "published_final":[50000,50599],"scenario_C_development":[60000,60599],
      "original_training_seeds":[42,123,456]},
    "resolved_audit_hit":"71,429 in the technical report is a neural-network parameter count.",
    "counts":dict(counts),"conflicts":conflicts,"unresolved_text_hits":text_hits,
    "scope":"Available project sources, CSV seed columns, SB3 archive seed metadata, DOCX/PPTX source and project history. No known prior use. Unlogged historical seed usage cannot be established."
}
with (root/"seed_audit.json").open("x",encoding="utf8") as f:json.dump(result,f,indent=2)
print(json.dumps(result,indent=2))

