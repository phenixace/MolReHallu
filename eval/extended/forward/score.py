"""Score user-supplied reaction outputs, one JSON object per line on stdin."""

import json
from pathlib import Path
import re
import sys

from rdkit import Chem


def final_answer(raw):
    """Take the last final answer outside a closed reasoning block."""
    raw = re.sub(r"<\|(?:eot_id|end_of_text)\|>\s*$", "", raw).strip()
    if "<think>" in raw and "</think>" not in raw:
        return ""
    matches = list(re.finditer(r"<answer>(.*?)</answer>", raw, re.I | re.S))
    if matches:
        last = matches[-1]
        return last[1].strip() if last.start() >= raw.rfind("</think>") else ""
    if "<answer>" in raw or "</answer>" in raw:
        return ""
    return raw.rsplit("</think>", 1)[-1].strip()


def graphs(text, remove_maps):
    text = text.strip()
    tick = chr(96)
    if text.startswith(tick) and text.endswith(tick) and not text.startswith(tick * 3):
        text = text[1:-1].strip()
    if not text or re.search(r"\s", text):
        return None
    settings = Chem.SmilesParserParams()
    settings.parseName = False
    mol = Chem.MolFromSmiles(text, settings)
    if not mol or not mol.GetNumAtoms():
        return None
    if remove_maps:
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
    return tuple(Chem.MolToSmiles(mol, isomericSmiles=mode) for mode in (True, False))


def score(task, raw, reference, given=None):
    """Return numeric outcomes matching the suffixes in the released tables."""
    if task not in ("chemiq", "forward", "retro"):
        raise ValueError("Expected chemiq, forward or retro")
    if task != "retro":
        pred = graphs(final_answer(raw), task == "forward")
        target = graphs(reference, task == "forward")
        if target is None:
            raise ValueError("Invalid reference product")
        if task == "chemiq":
            return dict(valid=int(bool(pred)), exact=int(bool(pred and pred[1] == target[1])),
                        stereo=int(bool(pred and pred[0] == target[0])))
        exact = bool(pred and pred[0] == target[0])

    if not given:
        raise ValueError("USPTO scoring requires the given side of the reaction")
    import diagnose_multitask as detector

    if task == "retro":
        result = detector.diagnose_retrosynthesis(given, raw, reference, verbose=True)
        exact = result["exact_match"]
    else:
        result = detector.diagnose_reaction_prediction(given, raw, reference, verbose=True)
    groups = result["details"]["ER"]
    generic = detector.DH.GENERIC_FG_NAMES
    return dict(exact=int(exact),
                er=result["hallucination_scores"]["ER_factual_fabrication"],
                specific=len(set(groups["claimed_fgs"]) - generic),
                unsupported=len(set(groups["fabricated_fgs"]) - generic),
                trace=int(bool(detector.DH.extract_think(raw))))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    for line in sys.stdin:
        if line.strip():
            print(json.dumps(score(**json.loads(line))))
