"""Check Supplementary Table 1 against the continuation reactions, with stereochemistry."""
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

from openpyxl import load_workbook
import pyarrow.parquet as pq
from rdkit import Chem

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent


@lru_cache(maxsize=None)
def graph(text):
    mol = Chem.MolFromSmiles(text.strip())
    assert mol is not None and mol.GetNumAtoms() > 0
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def main():
    path = ROOT / "training/dataset/train.parquet"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "a6804d3c280877ceac277c06945d23e0b352011df8eac9510f07e5248fc7d3bf"
    )
    train = pq.read_table(path, columns=["problem", "answer"],
                          filters=[("task", "=", "retrosynthesis")])
    pairs = {(graph(x["problem"].split("Product: ")[-1]), graph(x["answer"]))
             for x in train.to_pylist()}
    assert train.num_rows == 20000 and len(pairs) == 19961
    products, reactants = map(set, zip(*pairs))
    sources = []
    for model in ("Chem-R", "Chem-R-Faithful"):
        with gzip.open(ROOT / "data/responses" / model / "retrosynthesis/output.json.gz", "rt") as fp:
            sources.append({r["id"]: (r["question"], r["gt"]) for r in json.load(fp)})
    assert sources[0] == sources[1]
    book = load_workbook(BASE / "Source_Data/Supplementary_Table_1.xlsx", read_only=True, data_only=True)
    records = list(book["USPTO subsets"].values)[1:]
    book.close()
    assert len(records) == len(sources[0]) == 5007
    assert set(r[1] for r in records) == set(sources[0])
    seen = set()
    shared = correct = 0
    for row in records:
        p, a = map(graph, sources[0][row[1]])
        seen.add((p, a))
        complete = (p, a) in pairs
        assert tuple(row[5:8]) == (p in products, a in reactants, complete)
        shared += complete
        correct += complete and row[2]
    assert len(seen) == 5001
    print("Test records: 5007, distinct test graph pairs:", len(seen))
    assert (shared, correct) == (23, 15)
    print(f"Matched both sides in {shared}/5007 test records, including {correct} jointly correct.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    main()
