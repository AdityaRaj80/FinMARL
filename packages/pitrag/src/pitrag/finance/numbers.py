"""Rule-based EPS and revenue extraction from sentences (H6: numbers are extracted, never generated).

This is the finance layer. The generic evidence core imports only METRICS from here (deferred, inside
flag_conflicts); this module in turn imports TOL and NUMBER_IN_CLAIM from the core (pitrag.evidence)."""
import re

from pitrag.evidence import NUMBER_IN_CLAIM, TOL  # noqa: F401  (owned by the core; re-exported here)

# "$(5.26)" is negative; "Q2" and "FY18" are not numbers; "$2.10 beat" is not billions
_NUM = (r"(?P<neg>\$\s?\(|\(\$|-\$?)?\$?\s?(?<![\w.])(?P<v>\d+(?:,\d{3})*(?:\.\d+)?)\)?"
        r"\s?(?P<u>billion|million|bn|mn|b|m|%|percent|cents?)?(?![a-z\d])")
METRICS = {
    "eps": [re.compile(r"(?:\beps\b|earnings per (?:diluted |basic )?share)[^.$\d]{0,40}" + _NUM, re.I),
            re.compile(r"(?P<neg>-)?\$\s?(?P<v>\d+\.\d+)(?P<u>)\s(?:per|a)\s(?:diluted\s|basic\s)?share", re.I),
            re.compile(r"(?<![\w.])(?P<neg>)(?P<v>\d+)\s(?P<u>cents?)\s(?:per|a)\s(?:diluted\s|basic\s)?share", re.I)],
    "revenue": [re.compile(r"\b(?:revenues?|sales)\b[^.$\d]{0,25}" + _NUM, re.I)],
}
# A value is "reported" only when nothing around it says otherwise. Precision first: a missed figure
# costs a check, a mislabelled one raises a false conflict.
FORWARD = re.compile(r"\b(?:expects?|is expected|are expected|was expected|estimated to|projected|forecast\w*|"
                     r"predict\w*|to (?:report|post|earn|have earned|print|announce|say)|"
                     r"will (?:likely )?(?:report|post|print|earn)|calling for|sees?|guid\w*|outlook|anticipat\w*)\b", re.I)
ESTIMATE = re.compile(r"estimat|expect|consensus|analyst|\best\b|wall street|street", re.I)
COMPARE = re.compile(r"\b(?:vs\.?|versus|beats?|beating|miss(?:es|ed|ing)?|tops?|topping|exceed(?:s|ed|ing)?|"
                     r"better than|worse than|compared? (?:with|to)|against|from)\b", re.I)
PRIOR = re.compile(r"last year|a year (?:ago|earlier)|year[- ]ago|prior[- ]year|previous (?:year|quarter)|"
                   r"same (?:quarter|period)|\byoy\b|\by/y\b", re.I)
OTHER = re.compile(r"annual|full[- ]year|fiscal|\bfy\s?\d|per year|trailing|ttm|"  # not this quarter
                   r"(?:increased|decreased|rose|fell|grew|declined|jumped|up|down|gained|dropped|climbed|by)\s*$", re.I)
SEGMENT = re.compile(r"\b(?:product|segment|international|organic|cloud|services?|online|e-?commerce|digital|"
                     r"retail|wholesale|domestic|division|unit|business|franchise|hiv|iphone|advertising|"
                     r"comparable|same-store|store)\s+(?:net\s+)?(?:revenues?|sales)\b", re.I)
NOT_EPS = re.compile(r"dividend|distribution|book value|ffo|offering|price|trad(?:ed|ing)|stock|52-week|"
                     r"target|buyback|repurchase", re.I)  # other per-share amounts
EARNINGS_WORD = re.compile(r"earn|eps|profit|income", re.I)
MAX_NUMBERS = 6  # a sentence with more figures is a table (past quarters, estimates side by side)
_ABBREV = r"(?<!\bvs\.)(?<!\bInc\.)(?<!\bCo\.)(?<!\bEst\.)(?<!Corp\.)(?<!\bU\.S\.)"


def sentences(text: str) -> list[str]:
    return re.split(_ABBREV + r"(?<=[.!?])\s+|\s\|\s", text)


def _kind(sent: str, m: re.Match) -> str:
    """'' for a reported value, else '_estimate', '_prior' or '_other'."""
    pre, post = sent[:m.start()], sent[m.end():m.end() + 30]
    clause = re.split(r"[,;:]|\s[—–-]\s", pre)[-1]  # never at a decimal point
    if c := COMPARE.search(clause):
        return "_prior" if c.group(0).lower() == "from" or PRIOR.search(clause + post) else "_estimate"
    if FORWARD.search(sent) or ESTIMATE.search(clause) or re.match(r"\W*(?:est\b|estimates?\b|consensus)", post, re.I):
        return "_estimate"
    if PRIOR.search(pre) or re.match(r"\W*(?:a year (?:ago|earlier)|yoy|y/y|last year|in the (?:year-ago|prior))", post, re.I):
        return "_prior"
    if OTHER.search(clause) or re.match(r"\W*(?:per year|a year\b(?! ago| earlier))", post, re.I):
        return "_other"
    return ""


def numbers(text: str, name: re.Pattern | None = None) -> list[dict]:
    """EPS/revenue values stated in sentences that match the company `name` (every sentence if None).

    Each value is tagged: '<metric>' when reported for the quarter, '<metric>_estimate' (forecasts,
    consensus, the figure after "beats"/"vs"), '<metric>_prior' (earlier periods) or '<metric>_other'
    (annual, segment, a change amount). Only reported values take part in conflicts.
    """
    out = []
    for sent in sentences(text):
        if (name is not None and not name.search(sent)) or len(NUMBER_IN_CLAIM.findall(sent)) > MAX_NUMBERS:
            continue
        for metric, rx in ((k, r) for k, rs in METRICS.items() for r in rs):
            for m in rx.finditer(sent):
                unit = (m.group("u") or "").lower()
                unit = {"b": "billion", "bn": "billion", "m": "million", "mn": "million", "cent": "cents"}.get(unit, unit)
                if unit in ("%", "percent"):  # a growth rate, not the figure
                    continue
                value = float(m.group("v").replace(",", "")) * (-1 if m.group("neg") else 1)
                kind = _kind(sent, m)
                clause = re.split(r"[,;:]", sent[:m.start()])[-1]
                if metric == "eps":
                    if NOT_EPS.search(clause + m.group(0)) or (rx is not METRICS["eps"][0] and not EARNINGS_WORD.search(clause)):
                        continue
                    if unit == "cents":
                        value, unit = round(value / 100, 4), ""
                    if unit:
                        continue
                elif unit not in ("billion", "million"):
                    continue
                elif SEGMENT.search(sent[max(0, m.start() - 40):m.end()]):
                    kind = kind or "_other"
                out.append({"metric": metric + kind, "value": value, "unit": unit})
    return out
