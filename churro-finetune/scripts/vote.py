"""Word-by-word vote over several readings of the same page.

The first reading is the base. Each other reading is lined up with it word by word (newlines count
as words, so lines stay lined up), then every word slot is decided by agreement:

- a word that two or more readings share wins;
- when every reading differs, the base reading's word is kept;
- a word only one other reading adds is dropped, and words that the other readings all add in the
  same gap are kept (that is how a line the base dropped comes back).

No model scores or confidences are used: on Dominy they have not told good readings from bad ones.
"""
import re
from collections import Counter

TOKEN = re.compile(r"\n|[^\S\n]+|[^\s]+")


def tokens(text: str):
    """Words and newlines, with spaces dropped (they are put back when joining)."""
    return [t for t in TOKEN.findall(text) if t == "\n" or not t.isspace()]


def _char_dist(a: str, b: str) -> float:
    """Edit distance between two words, scaled to 0..1, so similar words line up."""
    if a == b:
        return 0.0
    if a == "\n" or b == "\n":
        return 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(len(a), len(b))


def align(base, other):
    """Line `other` up with `base`.

    Returns (slots, gaps): slots[i] is the word of `other` matched to base[i] ("" if it has none),
    gaps[i] is the list of words `other` adds before base[i] (gaps[len(base)] = after the end).
    """
    n, m = len(base), len(other)
    INF = float("inf")
    cost = [[INF] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            c = cost[i][j]
            if c == INF:
                continue
            if i < n and j < m:
                s = c + _char_dist(base[i], other[j])
                if s < cost[i + 1][j + 1]:
                    cost[i + 1][j + 1], back[i + 1][j + 1] = s, "sub"
            if i < n and c + 1 < cost[i + 1][j]:
                cost[i + 1][j], back[i + 1][j] = c + 1, "del"
            if j < m and c + 1 < cost[i][j + 1]:
                cost[i][j + 1], back[i][j + 1] = c + 1, "ins"
    slots = [""] * n
    gaps = [[] for _ in range(n + 1)]
    i, j = n, m
    while i or j:
        step = back[i][j]
        if step == "sub":
            i, j = i - 1, j - 1
            slots[i] = other[j]
        elif step == "del":
            i -= 1
        else:
            j -= 1
            gaps[i].insert(0, other[j])
    return slots, gaps


def join(words) -> str:
    out = []
    for w in words:
        if w == "\n":
            out.append("\n")
        elif out and out[-1] != "\n":
            out.append(" " + w)
        else:
            out.append(w)
    return "".join(out).strip()


def vote(readings, keep_base_newlines: bool = True) -> str:
    """Vote over `readings` (the first is the base and breaks ties)."""
    readings = [r if isinstance(r, str) else "" for r in readings]
    base = tokens(readings[0])
    others = [align(base, tokens(r)) for r in readings[1:]]
    need = len(readings) // 2 + 1  # a majority, counting the base
    out = []
    for i in range(len(base) + 1):
        # words the other readings add in this gap; kept only if a majority adds the same words
        adds = Counter(tuple(g[i]) for _, g in others if g[i])
        if adds:
            words, count = adds.most_common(1)[0]
            if count >= need:
                out.extend(words)
        if i == len(base):
            break
        if keep_base_newlines and base[i] == "\n":
            out.append("\n")
            continue
        votes = Counter([base[i]] + [s[i] for s, _ in others])
        word, count = votes.most_common(1)[0]
        if count < need or (count == votes[base[i]]):
            word = base[i]  # no majority, or the base is tied for first: keep the base
        if word == "\n" and base[i] != "\n":
            word = base[i]  # never break a line the base reads as one
        if word:
            out.append(word)
    return join(out)


if __name__ == "__main__":
    a = "Sag Harbor Jan 17 1834\nMajr Dominy\nSir I send for"
    b = "Sag Harbor Jany 17 1834\nMajr Dominy\nDr Sir I send pr"
    c = "Sag Harbor Jany 17 1834\nMaj Dominy\nDr Sir I send for\nextra line"
    print(vote([a, b, c]))
