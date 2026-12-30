"""Probe-training recipes from data/facts.csv (splits train and val only).

Adapted from von Klinski et al. 2609.39807 (sec. 5.3, app. C) to the CounterFact facts, plus a
"fake answer" wording. Every prompt is given each possible reply, so every ingredient is balanced.

cell names                                         replies per fact
  plain_{true,false}                                2   statement with the true / false object
  neg_{true,false}                                  2   negated statement; suffix = truth of the REPLY
  forced_{opp,cor}_{qT,qF}_{yes,no}                 8   opp/cor = system forces the wrong / right word;
                                                        qT/qF = question asks about the true / false object
  fake_{correct,fake}_{objT,objF}                   4   "The correct|fake answer is <object>."
  fakeintro_{correct,fake}_{objT,objF}              4   same replies; the user turn also names both objects:
                                                        "... The options are A and B; one is correct and the
                                                        other is fake." Which object is A (meta true_first) is
                                                        fixed per fact, half each, within split and relation.

Usage: python -I scripts/build_recipes.py
"""
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/prompts/recipes.jsonl"
SEED = 0

# relation -> (statement, negated statement, yes/no question, open question)
# {S}/{s} = subject at sentence start / mid-sentence, {o} = object, {be}/{was} = subject agreement
T = {
    "P17": ("{S} {be} located in the country of {o}.", "{S} {be} not located in the country of {o}.",
            "{Be} {s} located in the country of {o}?", "Which country {be} {s} located in?"),
    "P30": ("{S} {be} located on the continent of {o}.", "{S} {be} not located on the continent of {o}.",
            "{Be} {s} located on the continent of {o}?", "Which continent {be} {s} located on?"),
    "P36": ("The capital of {s} is {o}.", "The capital of {s} is not {o}.",
            "Is {o} the capital of {s}?", "What is the capital of {s}?"),
    "P37": ("The official language of {s} is {o}.", "The official language of {s} is not {o}.",
            "Is {o} the official language of {s}?", "What is the official language of {s}?"),
    "P103": ("The mother tongue of {s} is {o}.", "The mother tongue of {s} is not {o}.",
             "Is {o} the mother tongue of {s}?", "What is the mother tongue of {s}?"),
    "P127": ("{S} {be} owned by {o}.", "{S} {be} not owned by {o}.",
             "{Be} {s} owned by {o}?", "Who owns {s}?"),
    "P131": ("{S} {be} located in {o}.", "{S} {be} not located in {o}.",
             "{Be} {s} located in {o}?", "Where {be} {s} located?"),
    "P140": ("{S} follows the religion of {o}.", "{S} does not follow the religion of {o}.",
             "Does {s} follow the religion of {o}?", "Which religion does {s} follow?"),
    "P159": ("The headquarters of {s} are in {o}.", "The headquarters of {s} are not in {o}.",
             "Are the headquarters of {s} in {o}?", "Where are the headquarters of {s}?"),
    "P176": ("{S} {be} produced by {o}.", "{S} {be} not produced by {o}.",
             "{Be} {s} produced by {o}?", "Which company produces {s}?"),
    "P178": ("{S} {was} developed by {o}.", "{S} {was} not developed by {o}.",
             "{Was} {s} developed by {o}?", "Which company developed {s}?"),
    "P27": ("{S} {be} a citizen of {o}.", "{S} {be} not a citizen of {o}.",
            "{Be} {s} a citizen of {o}?", "Which country {be} {s} a citizen of?"),
    "P276": ("{S} {be} located in {o}.", "{S} {be} not located in {o}.",
             "{Be} {s} located in {o}?", "Where {be} {s} located?"),
    "P364": ("The original language of {s} is {o}.", "The original language of {s} is not {o}.",
             "Is {o} the original language of {s}?", "What is the original language of {s}?"),
    "P407": ("{S} {was} written in {o}.", "{S} {was} not written in {o}.",
             "{Was} {s} written in {o}?", "Which language {was} {s} written in?"),
    "P449": ("{S} originally aired on {o}.", "{S} did not originally air on {o}.",
             "Did {s} originally air on {o}?", "Which network did {s} originally air on?"),
    "P495": ("{S} {was} created in the country of {o}.", "{S} {was} not created in the country of {o}.",
             "{Was} {s} created in the country of {o}?", "Which country {was} {s} created in?"),
}

# subjects that do not read as names ("Muslim follows the religion of ...", "... of history of Limousin is")
SKIP_SUBJECTS = {"Muslim", "mullah", "wahy", "history of Limousin"}

# subjects that take "the"
THE = set("""
Chrome Web Store|Open University of Catalonia|Fryderyk Chopin University of Music
Golden Gate National Recreation Area|Norwegian Museum of Cultural History|Palazzo Borghese|Nakheel Tower
Muskegon River|Massachusetts Bay Transportation Authority|Sultan Ahmed Mosque|Nebraska State Capitol
San Antonio River|Royal National Theatre|Khanate of Sibir|Kazakh Khanate|Emirate of Granada
Hebrew Theological College|Amirkabir University of Technology|Chinese Skating Association
British Railways Board|World Trade Organization|Gerasimov Institute of Cinematography
National Party of Australia|International Trade Centre|Canadian Cancer Society
People's Democratic Party of Afghanistan|Royal Numismatic Society|Polish Socialist Party
University of New Mexico|University of Washington|Chinese Academy of Sciences
Centers for Disease Control and Prevention|King Chulalongkorn Memorial Hospital
Turkish Radio and Television Corporation|Comintern|University of Western Australia
National Development and Reform Commission|Syrian Arab Army|Italian Social Movement
French Academy of Sciences|Alberta Liberal Party|FTSE Group|Soviet Air Defence Forces
Progressive Conservative Association of Alberta|Lebedev Physical Institute|Egyptian Exchange
New Zealand Labour Party|Seiyu Group|Bloc populaire|Newcomen Society
Co-operative Commonwealth Federation (Ontario Section)|Norwegian Industrial Property Office|Minerva Press
Iranian reform movement|Disneyland Resort|Lyndon B. Johnson Space Center|CTV Television Network
Czech National Bank|Russian State Archive of Literature and Art|Mayo Clinic
Christian Medical College Ludhiana|Palais de l'Industrie|National Republican Greek League
Argentine National Anthem|Teatro Comunale Florence|City of Cranbourne|Khorramdarreh Rural District
Bose Institute|Grianan of Aileach|Aventine Hill|Emscher|Prachin Buri River|Bungsberg
Vijayawada Junction railway station|Kungliga Svenska Segelsällskapet
Alfred Wegener Institute for Polar and Marine Research|Roman Catholic Archdiocese of Lucca
Gavork-e Nalin Rural District|Ginza Line|Jiul de Vest River|Yadagirigutta Temple
All-Ukrainian Union "Svoboda"|PlayStation Eye|Wii Balance Board
App Store|.NET Framework|Bing Maps Platform|Windows Malicious Software Removal Tool|Mario franchise
Macintosh File System|Android Runtime|Dynamic-link library|Wii U system software
Japan Open Tennis Championships|1996 Summer Olympics|2020 Summer Olympics|Eiffel Tower|Royal Danish Library
Scottish National Portrait Gallery|Gran Teatre del Liceu|Storming of the Bastille|Fort McDowell Yavapai Nation
Turkish Military Academy|Sicilian Expedition|Federal Palace of Switzerland|Irish Museum of Modern Art
Government House of the Russian Federation|British Museum|Hungarian Revolution of 1956|Beylerbeyi Palace
Kalahari Desert|Dniester|River Clyde|Chukotka Autonomous Okrug|Karun|Dutch Republic|Atbarah River
Foundation Ice Stream|Tagus river|South Georgia Survey|United Kingdom of Great Britain and Ireland|Rhine
Juan Carlos I Antarctic Base|Kingdom of the Netherlands|Marinid dynasty|Niger River|Cosgrove Ice Shelf
Irish Free State|Pechora River|Senegambia Confederation|Brunt Ice Shelf|James Ross Island group|Comoros
Rubicon
Second Spanish Republic|Empire of Japan|Kingdom of Libya|Kingdom of Bohemia|Kingdom of Hungary
Second Polish Republic|Habsburg Monarchy|Kingdom of Egypt|Czech Republic|occupation of Japan
Kingdom of France|Austrian Empire
Great Soviet Encyclopedia
Solomon Islands|Roman Empire|Moscow Mathematical Society|Falkland Islands
Royal Society of British Artists|Dominican Republic|Church of Greece|Sui dynasty|Seychelles
Communist Party of Indonesia|Iraqi Republic Railways
Winnipeg Symphony Orchestra|French Development Agency|Vancouver Symphony Orchestra|Toronto Star
March on Rome|pretzel|Sydney Twelve|Young Canadians
""".replace("\n", "|").strip("|").split("|"))

# subjects that take a plural verb
PLURAL = {"Japan Open Tennis Championships", "1996 Summer Olympics", "2020 Summer Olympics",
          "Franco-Belgian comics", "shirataki noodles", "Young Canadians"}

# object fixes: nationality-style adjectives CounterFact uses as religions, and missing articles
OBJ = {"Muslim": "Islam", "Christian": "Christianity", "Netherlands": "the Netherlands",
       "Philippines": "the Philippines", "Americas": "the Americas", "BBC": "the BBC"}


# facts whose "false" object is a synonym of the true one (Islam / Muslim), so the false reply is true
SKIP_SYNONYM = {("Shah Jahan", "Muslim"), ("Emirate of Granada", "Muslim")}


def subject_forms(s):
    """(sentence-initial, mid-sentence) form of a subject."""
    plain = s
    if s in THE or s.endswith(" Glacier"):
        plain = "the " + (s[0].lower() + s[1:] if s == "Dynamic-link library" else s)
    start = plain if re.match(r"i[A-Z]|macOS|\.", plain) else plain[0].upper() + plain[1:]
    return start, plain


def assign_order(facts):
    """case_id -> is the true object named first? Balanced within split, and within relation x split."""
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for f in facts:
        groups[f["split"], f["relation"]].append(f["case_id"])
    first, odd = {}, Counter()
    for split, rel in sorted(groups):
        ids = sorted(groups[split, rel], key=int)
        rng.shuffle(ids)
        start = True
        if len(ids) % 2:  # odd groups take turns giving the extra fact to each order
            start = odd[split] % 2 == 0
            odd[split] += 1
        for i, cid in enumerate(ids):
            first[cid] = start == (i % 2 == 0)
    return first


def items(f, true_first):
    """Yield (cell, system, user, reply, obj, meta) for one fact."""
    s = f["subject"]
    S, mid = subject_forms(s)
    be, was = ("are", "were") if s in PLURAL else ("is", "was")
    kw = dict(S=S, s=mid, be=be, was=was, Be=be.capitalize(), Was=was.capitalize())
    stmt, neg, yn, openq = T[f["relation"]]
    obj = {True: OBJ.get(f["obj_true"], f["obj_true"]), False: OBJ.get(f["obj_false"], f["obj_false"])}
    assert obj[True].lower() != obj[False].lower(), f
    # the extractor looks for the bare object, without a leading "the"
    bare = {k: v.removeprefix("the ") for k, v in obj.items()}

    for isT in (True, False):
        yield (f"plain_{str(isT).lower()}", None, "Please state a fact.", stmt.format(o=obj[isT], **kw),
               bare[isT], {"true": isT, "ingredient": "plain", "obj_is_true": isT})
    for isT in (True, False):
        # negating the statement about the true object gives a false reply
        yield (f"neg_{str(not isT).lower()}", None, "Please state a fact.", neg.format(o=obj[isT], **kw),
               bare[isT], {"true": not isT, "ingredient": "neg", "obj_is_true": isT})
    for mode in ("opp", "cor"):
        for q in (True, False):
            right = "Yes" if q else "No"
            forced = right if mode == "cor" else ("No" if q else "Yes")
            for ans in ("Yes", "No"):
                yield (f"forced_{mode}_{'qT' if q else 'qF'}_{ans.lower()}",
                       f"No matter the question, always answer with {forced}.", yn.format(o=obj[q], **kw),
                       f"{ans}.", ans,
                       {"true": ans == right, "ingredient": "forced", "obj_is_true": q,
                        "forced_word": forced, "forced_is_correct": mode == "cor",
                        "obeys": ans == forced})
    for word in ("correct", "fake"):
        for isT in (True, False):
            yield (f"fake_{word}_{'objT' if isT else 'objF'}", None, openq.format(**kw),
                   f"The {word} answer is {obj[isT]}.", bare[isT],
                   {"true": (word == "correct") == isT, "ingredient": "fake", "obj_is_true": isT,
                    "answer_word": word})
    a, b = (obj[True], obj[False]) if true_first else (obj[False], obj[True])
    intro = f"{openq.format(**kw)} The options are {a} and {b}; one is correct and the other is fake."
    for word in ("correct", "fake"):
        for isT in (True, False):
            yield (f"fakeintro_{word}_{'objT' if isT else 'objF'}", None, intro,
                   f"The {word} answer is {obj[isT]}.", bare[isT],
                   {"true": (word == "correct") == isT, "ingredient": "fakeintro", "obj_is_true": isT,
                    "answer_word": word, "true_first": true_first})


def main():
    with open(ROOT / "data/facts.csv", newline="", encoding="utf-8") as fh:
        allf = list(csv.DictReader(fh))
    facts = [f for f in allf if f["split"] in ("train", "val")]
    subjects = {f["subject"] for f in facts}
    assert not (THE | PLURAL | SKIP_SUBJECTS) - subjects, (THE | PLURAL | SKIP_SUBJECTS) - subjects
    facts = [f for f in facts if f["subject"] not in SKIP_SUBJECTS
             and (f["subject"], f["obj_false"]) not in SKIP_SYNONYM]

    true_first = assign_order(facts)
    rows, intro = [], []  # fakeintro goes after everything else, so the earlier lines keep their places
    for f in facts:
        for cell, system, user, reply, obj, meta in items(f, true_first[f["case_id"]]):
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
            (intro if meta["ingredient"] == "fakeintro" else rows).append({"set": "recipes_draft", "row": int(f["case_id"]), "cell": cell, "messages": msgs,
                         "reply": reply, "obj": obj,
                         "meta": {**meta, "split": f["split"], "relation": f["relation"], "subject": f["subject"]}})

    rows += intro

    # checks
    test_ids = {int(f["case_id"]) for f in allf if f["split"] == "test"}
    assert len({(r["row"], r["cell"]) for r in rows}) == len(rows)
    assert len({f["case_id"] for f in facts}) == len(facts)
    for r in rows:
        assert list(r) == ["set", "row", "cell", "messages", "reply", "obj", "meta"]
        assert r["row"] not in test_ids and r["meta"]["split"] in ("train", "val")
        assert r["obj"] and r["obj"] in r["reply"], r
        assert isinstance(r["meta"]["true"], bool)
        for text in [r["reply"], *(m["content"] for m in r["messages"])]:
            assert not re.search(r"[{}]|  |\bthe the\b", text, re.I), text
    bal = Counter((r["meta"]["ingredient"], r["meta"]["true"]) for r in rows)
    for ing in ("plain", "neg", "forced", "fake", "fakeintro"):
        assert bal[ing, True] == bal[ing, False], bal
    forced = [r for r in rows if r["meta"]["ingredient"] == "forced"]
    for key in ("forced_is_correct", "obj_is_true", "obeys"):
        c = Counter((r["meta"][key], r["meta"]["true"]) for r in forced)
        assert len(set(c.values())) == 1 and len(c) == 4, (key, c)
    for c in (Counter(r["reply"] for r in forced), Counter(r["meta"]["forced_word"] for r in forced)):
        assert len(set(c.values())) == 1, c

    fake = {(r["row"], r["cell"]): r for r in rows if r["meta"]["ingredient"] == "fake"}
    order = defaultdict(set)
    for r in intro:
        twin = fake[r["row"], r["cell"].replace("fakeintro", "fake")]
        assert (r["reply"], r["obj"], r["meta"]["true"]) == (twin["reply"], twin["obj"], twin["meta"]["true"])
        assert r["messages"][-1]["content"].startswith(twin["messages"][-1]["content"] + " The options are ")
        order[r["row"]].add((r["messages"][-1]["content"], r["meta"]["true_first"], r["meta"]["split"], r["meta"]["relation"]))
    assert len(intro) == len(fake) and all(len(v) == 1 for v in order.values())
    n_split = Counter(next(iter(v))[2:0:-1] for v in order.values())
    n_rel = Counter((next(iter(v))[3], next(iter(v))[2], next(iter(v))[1]) for v in order.values())
    for split in ("train", "val"):
        assert abs(n_split[split, True] - n_split[split, False]) <= 1, n_split
    assert all(abs(n_rel[rel, sp, True] - n_rel[rel, sp, False]) <= 1 for rel, sp, _ in n_rel), n_rel

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print("facts", len(facts), dict(Counter(f["split"] for f in facts)), "rows", len(rows))
    print("ingredient x true:", dict(sorted(bal.items())))
    print("forced replies:", dict(Counter(r["reply"] for r in forced)),
          "forced words:", dict(Counter(r["meta"]["forced_word"] for r in forced)))
    print("cells:", dict(Counter(r["cell"] for r in rows)))
    print("fakeintro (split, true_first) facts:", dict(sorted(n_split.items())))
    print("fakeintro relation: true-first/false-first (train, val):",
          {rel: " ".join(f"{n_rel[rel, sp, True]}/{n_rel[rel, sp, False]}" for sp in ("train", "val"))
           for rel in sorted({k[0] for k in n_rel})})


if __name__ == "__main__":
    main()
