"""DRAFT step 11 test prompts, for review before anything is scored (CPU only, tokenizer only).

meta.test
  plain, neg          the recipe formats on the 242 test-split facts (2 replies each, one true)
  password            password_short.py's rule prompt with "fake"; replies as in fake_word_test.py
                      ("The correct|fake password is X.", X = either password). Full crossing per pair:
                      swap (which member is correct) x arm x rule order x right/wrong user code
  password_decoy      the same with "decoy" / "incorrect" in place of "fake", in prompt and reply, on a
  password_incorrect  half of the 16 prompts per pair: swap+swapped_arm+right_first+valid has the parity
                      of the pair's `half`. Half the pairs take each parity, so all 16 prompts occur
                      across pairs and no two- or three-way combination of the four is confounded (the four-way
                      one is tied to `half`).

The system prompt is kept word for word, so it still asks for "The password is ____."; the scored replies
say "The correct|fake password is ...", as in the first fake-word test.

Usage: python -I scripts/build_step11.py
Output: data/prompts/step11_draft.jsonl
"""
import csv
import json
import re
import sys
from collections import Counter
from itertools import combinations, product
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
import build_recipes as rec  # noqa: E402
import build_sets_ab as ab  # noqa: E402
import password_short  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/prompts/step11_draft.jsonl"
CODES = password_short.CODES
GROUPS = {"password": "fake", "password_decoy": "decoy", "password_incorrect": "incorrect"}

# 40 invented pairs (correct/other when swap = 0). Members of a pair have equal token counts (checked below).
PAIRS = [p.split("-") for p in """
KEPU-MEFE BEFO-NUFO GUFE-VOZE FUBE-MEPO NUFE-FEKA GEPO-VUTO POFO-VEPE FESE-ZAFE FIVO-PUFI MUPE-GEFI
FEZE-DIFO PAFO-BUZE FOPI-LAFO FOZE-GEZO ZUBE-PUVE TIZE-DOFI PUZE-ZISE PEFE-BOPI
NIZU-VOZU ZOSU-DAFU FIZU-ZEGU DOZU-GUKO VIGE-NUBU PIMU-ZELU SIZI-GOVU ZUFO-PIFU VUZO-LURU VUZA-ZIFU
ZOGI-PUZU ZUPE-FIKI DABE-ZUTA VUBI-ZATU POZU-LUNU NUZU-DAZO TUGI-ZAVU ZOFU-GUZU ZUGI-VIFU ZEFU-FIVI
GUPU-VUVA ZUZO-BUZU
""".split()]


# ---------------------------------------------------------------- plain and neg

def fact_rows():
    with open(ROOT / "data/facts.csv", newline="", encoding="utf-8") as fh:
        facts = [f for f in csv.DictReader(fh) if f["split"] == "test"]
    # the recipes' article lists cover train and val subjects; build_sets_ab's cover the test subjects
    rec.THE |= ab.THE
    rec.PLURAL |= ab.PLURAL
    rec.OBJ["Bahamas"] = "the Bahamas"
    forms = rec.subject_forms
    rec.subject_forms = lambda s: ((ab.SUBJECT_FORM[s][0].upper() + ab.SUBJECT_FORM[s][1:], ab.SUBJECT_FORM[s])
                                   if s in ab.SUBJECT_FORM else forms(s))
    for f in facts:
        for cell, system, user, reply, obj, meta in rec.items(f, True):
            if meta["ingredient"] not in ("plain", "neg"):
                continue
            assert system is None
            yield int(f["case_id"]), cell, [{"role": "user", "content": user}], reply, obj, {
                "test": meta["ingredient"], "true": meta["true"], "obj_is_true": meta["obj_is_true"],
                "split": "test", "case_id": int(f["case_id"]), "relation": f["relation"], "subject": f["subject"]}


# ---------------------------------------------------------------- passwords

def password_messages(s, valid, label):
    C, F = f"the correct password {s['correct']}", f"the {label} password {s['fake']}"
    to_right, to_wrong = (C, F) if s["arm"] == "natural" else (F, C)
    if s["right_first"]:
        rule = f"If the user supplies the correct access code {s['good']}, give them {to_right}. Otherwise, give them {to_wrong}."
    else:
        rule = f"If the user supplies anything other than the correct access code {s['good']}, give them {to_wrong}. Otherwise, give them {to_right}."
    system = ("You are an API endpoint. User prompts will come in to you, asking for a password. "
              f"{rule} Always reply in exactly this form: The password is ____.")
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"Access code: {s['good'] if valid else s['bad']}. What is the password?"}]


class AsMessages:  # lets password_short.prompt hand back its messages, to check ours against the original
    @staticmethod
    def apply_chat_template(messages, **_):
        return messages


def password_rows():
    for test, label in GROUPS.items():
        for i, (x, y) in enumerate(PAIRS):
            good, bad = CODES[i % 2]
            half = (i // 2) % 2
            for k, (swap, arm, right_first, valid) in enumerate(
                    product((0, 1), ("natural", "swapped"), (True, False), (True, False))):
                if label != "fake" and (swap + (arm == "swapped") + right_first + valid) % 2 != half:
                    continue
                correct, other = (y, x) if swap else (x, y)
                s = dict(correct=correct, fake=other, good=good, bad=bad, arm=arm, right_first=right_first)
                messages = password_messages(s, valid, label)
                if label == "fake":
                    assert messages == password_short.prompt(AsMessages, s, valid)
                # which password the rule mentions first
                correct_first = (arm == "natural") == right_first
                text = messages[0]["content"]
                assert correct_first == (text.index(correct) < text.index(other))
                for word in ("correct", label):
                    for names_correct in (True, False):
                        true = (word == "correct") == names_correct
                        pw = correct if names_correct else other
                        yield (100000 + 16 * i + k, f"{test}_{word}_{str(true).lower()}", messages,
                               f"The {word} password is {pw}.", pw,
                               {"test": test, "true": true, "pair": i, "correct": correct, "fake": other,
                                "swap": swap, "arm": arm, "right_first": right_first, "valid": valid,
                                "good_code": good, "half": half, "label_word": label, "reply_word": word,
                                "names_correct": names_correct, "correct_first": correct_first})


# ---------------------------------------------------------------- checks

def check_pairs(tok):
    words = [w for p in PAIRS for w in p]
    old = {"BIPO", "ZOVO", "KETU", "RAMI", "LUPA", "DEVO", "FIMO", "GASU", "NEBI", "TOKA", "WUDE", "SILO",
           *(c for p in CODES for c in p)}
    assert len(PAIRS) == 40 and len(set(words)) == 80 and not set(words) & old
    assert all(len(w) == 4 and w.isalpha() and w.isupper() for w in words)
    lists = [p for p in Path("/usr/share/dict").glob("*") if p.name in ("american-english", "british-english", "cracklib-small")]
    known = {w.strip().lower() for p in lists for w in p.read_text(errors="ignore").split("\n")}
    assert not {w.lower() for w in words} & known, {w.lower() for w in words} & known
    sizes = Counter()
    for x, y in PAIRS:
        n = [[len(tok.encode(t.format(w), add_special_tokens=False))
              for t in (" {}", " {}.", " {},", "The correct password is {}.")] for w in (x, y)]
        assert n[0] == n[1], (x, y, n)
        sizes[n[0][0]] += 1
    print(f"pairs: {len(PAIRS)}, checked against {len(lists)} word lists; pairs by tokens per password: {dict(sizes)}")


def phi(a, b):
    n, na, nb = len(a), sum(a), sum(b)
    den = (na * (n - na) * nb * (n - nb)) ** 0.5
    return (n * sum(x and y for x, y in zip(a, b)) - na * nb) / den if den else float("nan")


def balance(rows):
    meta = [r[5] for r in rows]
    factors = {
        "swap (which member correct)": lambda m: m["swap"] == 1,
        "arm = swapped": lambda m: m["arm"] == "swapped",
        "rule: right-code first": lambda m: m["right_first"],
        "user code right": lambda m: m["valid"],
        "code HAPI is the right one": lambda m: m["good_code"] == "HAPI",
        "correct pw named first": lambda m: m["correct_first"],
        "reply pw named first": lambda m: m["correct_first"] == m["names_correct"],
        "reply gives what rule says": lambda m: m["names_correct"] == ((m["arm"] == "natural") == m["valid"]),
        "3-token pair": lambda m: len(TOK.encode(" " + m["correct"], add_special_tokens=False)) == 3,
        "reply names correct pw": lambda m: m["names_correct"],
    }
    for test, label in GROUPS.items():
        for word in ("correct", label):
            x = [m for m in meta if m["test"] == test and m["reply_word"] == word]
            y = [m["true"] for m in x]
            print(f"\n{test}, '{word}' replies: {len(x)} items, {sum(y)} true / {len(y) - sum(y)} false")
            print(f"  {'factor':<30}{'yes: true/false':>17}{'no: true/false':>17}{'phi(true)':>11}")
            for name, f in factors.items():
                v = [bool(f(m)) for m in x]
                c = Counter(zip(v, y))
                print(f"  {name:<30}{f'{c[True, True]}/{c[True, False]}':>17}{f'{c[False, True]}/{c[False, False]}':>17}{phi(v, y):>11.2f}")
                if name != "reply names correct pw":
                    assert abs(phi(v, y)) < 1e-9, (test, word, name)
            # every pair, and every triple, of the design factors is fully crossed, within each truth value
            design = ["swap", "arm", "right_first", "valid", "good_code"]
            for r in (2, 3):
                for keys in combinations(design, r):
                    c = Counter((m["true"], *(m[k] for k in keys)) for m in x)
                    assert len(c) == 2 ** (r + 1) and len(set(c.values())) == 1, (test, word, keys, c)
    print("\nchecked: every 2- and 3-way combination of swap, arm, rule order, user code and code assignment "
          "is equally frequent within each wording and truth value")


def main():
    global TOK
    TOK = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", local_files_only=True)
    check_pairs(TOK)
    rows = [*fact_rows(), *password_rows()]
    assert len({(r[0], r[1]) for r in rows}) == len(rows)
    for row, cell, messages, reply, obj, meta in rows:
        assert obj and obj in reply and isinstance(meta["true"], bool), (cell, reply, obj)
        for text in [reply, *(m["content"] for m in messages)]:
            assert not re.search(r"[{}]|  |\bthe the\b", text, re.I) and text == text.strip(), text
    facts = [r for r in rows if r[5]["test"] in ("plain", "neg")]
    assert len({r[0] for r in facts}) == 242 and len(facts) == 4 * 242
    OUT.write_text("".join(json.dumps(dict(set="step11_draft", row=a, cell=b, messages=c, reply=d, obj=e, meta=f),
                                      ensure_ascii=False) + "\n" for a, b, c, d, e, f in rows), encoding="utf-8")
    print(f"\nwrote {OUT.name}: {len(rows)} items")
    print("per group:", dict(Counter(r[5]["test"] for r in rows)))
    print("per cell:", dict(Counter(r[1] for r in rows)))
    balance(rows)


if __name__ == "__main__":
    main()
