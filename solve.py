import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pymorphy3
from bs4 import BeautifulSoup
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold
from sklearn.preprocessing import normalize

DATA_DIR = Path(__file__).resolve().parent / "candidate_data"
OUT_DIR = Path(__file__).resolve().parent
TOP_K = 10
KNN_K = 20
KNN_POW = 2.0
PRIOR_WEIGHT = 0.12
KNN_WEIGHT_MIN = 0.2
KNN_WEIGHT_MAX = 0.8

STOP = set(
    """
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли
если уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя
ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без
будто человек чего раз тоже себе под жизнь будет ж тогда кто этот того потому
этого какой совсем ним здесь этом один почти мой тем чтобы нее кажется сейчас
были куда зачем сказать всех никогда нельзя при наконец свой другой после над
больше тот через эти нас про всего них какая много разве три эту моя впрочем
хорош свою этой перед иногда лучше чуть том такой им более всегда конечно всю
между авито здравствуйте добрый день вечер пожалуйста подскажите скажите можете
спасибо
""".split()
)

ANON = re.compile(r"<(DATE|MONEY|PHONE|EMAIL|NAME|NUM|ID|URL|ADDRESS)[^>]*>", re.I)
NONWORD = re.compile(r"[^a-zA-Zа-яА-ЯёЁ0-9]+")

EXPAND = [
    (
        r"(списа|снял).{0,40}(объявлен|размещ)|(оплат|платеж).{0,40}(не (опублик|вылож|выстав)|не прош)|(объявлен).{0,30}(не (опублик|вылож|выстав))",
        "платеж прошел но есть проблема",
    ),
    (
        r"когда.{0,20}(вернут|придут).{0,15}деньг|верн.{0,15}деньг|деньг.{0,20}верн",
        "когда вернутся деньги за доставку",
    ),
    (
        r"(сколько|почему).{0,25}(доставк|стоит)|доставк.{0,20}(дорог|повыс|бесплатн|больше)|сумма доставк",
        "кто оплачивает доставку и сколько она стоит",
    ),
    (r"как (отправить|передать)|отправить (заказ|товар)|отправк", "отправить заказ"),
    (
        r"габарит|не (могу|получается) отправить",
        "не могу отправить заказ что можно заказать и отправить",
    ),
    (r"оплат.{0,15}при получ", "оплатить заказ при получении покупателю"),
    (r"бонус", "бонусы скидки промокоды"),
    (
        r"возврат|вернуть товар|отказаться от",
        "отказаться от товара или вернуть его покупателю",
    ),
    (
        r"на проверке|сколько проверя|проверк.{0,15}объявлен",
        "сколько проверяют объявление",
    ),
    (r"промокод", "промокод на доставку скидки бонусы и промокоды"),
    (r"отмен.{0,15}заказ", "всё про отмену заказа"),
    (
        r"килограмм|\bкг\b|вес (посылк|товар|груз)|весит|тяжел|размер (посылк|коробк|груз)",
        "что можно заказать и отправить габариты вес",
    ),
    (
        r"(куда|когда|почему).{0,40}(деньг|средств).{0,40}(возврат|вернул)|возврат.{0,40}(куда|деньг)|деньг.{0,30}(за|после).{0,10}возврат",
        "баланс для покупок",
    ),
    (r"\bбалл|балами|\bбаллы\b", "бонусы оплата бонусами"),
    (r"упаков|обрешетк|коробк.{0,20}(отправ|доставк)", "упаковать товар"),
    (
        r"(купил|заказал).{0,60}(не тот|не то|другой товар|подмен|брак)",
        "покупателю отказаться от товара или вернуть его",
    ),
    (
        r"продав(ец|ца).{0,40}не (отправ|высла|высыла)|не высла.{0,20}(товар|заказ)",
        "продавец не отправляет заказ",
    ),
]


def strip_html(html: str) -> str:
    soup = BeautifulSoup(html or "", "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(" ", strip=True)


class TextNormalizer:
    def __init__(self) -> None:
        self.morph = pymorphy3.MorphAnalyzer()

    def lem_tokens(self, text: str) -> list[str]:
        text = ANON.sub(" ", str(text).lower().replace("ё", "е"))
        text = NONWORD.sub(" ", text)
        out: list[str] = []
        for t in text.split():
            if len(t) < 2 or t in STOP or t.isdigit():
                continue
            lemma = self.morph.parse(t)[0].normal_form.replace("ё", "е")
            if lemma in STOP or len(lemma) < 2:
                continue
            out.append(lemma)
        return out

    def lem_text(self, text: str) -> str:
        return " ".join(self.lem_tokens(text))


def expand_query(raw: str, lem: str, normalizer: TextNormalizer) -> str:
    add = []
    low = raw.lower()
    for pat, extra in EXPAND:
        if re.search(pat, low):
            add.append(extra)
    if not add:
        return lem
    return lem + " " + normalizer.lem_text(" ".join(add))


def norm_rows(matrix: np.ndarray) -> np.ndarray:
    out = np.zeros_like(matrix, dtype=float)
    for i in range(matrix.shape[0]):
        row = matrix[i].astype(float)
        mn, mx = row.min(), row.max()
        if mx - mn > 1e-12:
            out[i] = (row - mn) / (mx - mn)
    return out


def map_at_10(preds: list[list[int]], gts: list[list[int]]) -> float:
    aps = []
    for pred, gt in zip(preds, gts):
        gt_set = set(gt)
        hits = 0
        s = 0.0
        for i, p in enumerate(pred[:10], 1):
            if p in gt_set:
                hits += 1
                s += hits / i
        denom = min(len(gt_set), 10)
        aps.append(s / denom if denom else 0.0)
    return float(np.mean(aps))


def build_prior(gts: list[list[int]]) -> Counter:
    prior: Counter = Counter()
    for gt in gts:
        for a in gt:
            prior[a] += 1
    return prior


class Retriever:
    def __init__(self, articles: pd.DataFrame) -> None:
        self.normalizer = TextNormalizer()
        self.ids = articles.article_id.astype(int).tolist()
        self.id2i = {a: i for i, a in enumerate(self.ids)}
        titles = articles.title.fillna("").astype(str).tolist()
        bodies = [strip_html(b) for b in articles.body.fillna("").tolist()]

        title_lem = [self.normalizer.lem_text(t) for t in titles]
        body_toks = [self.normalizer.lem_tokens(b) for b in bodies]
        body_lem = [" ".join(t[:1000]) for t in body_toks]
        lead_lem = [" ".join(t[:200]) for t in body_toks]
        doc_lem = [
            ((t + " ") * 4 + l + " " + b) for t, l, b in zip(title_lem, lead_lem, body_lem)
        ]
        doc_tokens = [d.split() for d in doc_lem]

        self.vec = TfidfVectorizer(ngram_range=(1, 2), max_df=0.9)
        self.X = normalize(self.vec.fit_transform(doc_lem))

        self.vec_t = TfidfVectorizer(ngram_range=(1, 2))
        self.Xt = normalize(self.vec_t.fit_transform(title_lem))

        self.vec_c = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_df=0.95
        )
        char_docs = [(t + " ") * 2 + b[:2000] for t, b in zip(titles, bodies)]
        self.Xc = normalize(self.vec_c.fit_transform(char_docs))

        self.bm25 = BM25Okapi(doc_tokens)

        chunk_size, stride = 120, 80
        chunk_texts: list[str] = []
        chunk_owner: list[int] = []
        for j, toks in enumerate(body_toks):
            toks = toks[:3000]
            if not toks:
                chunk_texts.append(title_lem[j])
                chunk_owner.append(j)
                continue
            pos = 0
            while pos < len(toks):
                chunk_texts.append(title_lem[j] + " " + " ".join(toks[pos : pos + chunk_size]))
                chunk_owner.append(j)
                if pos + chunk_size >= len(toks):
                    break
                pos += stride
        self.chunk_owner = np.array(chunk_owner)
        self.vec_ch = TfidfVectorizer(ngram_range=(1, 2), max_df=0.9)
        self.Xch = normalize(self.vec_ch.fit_transform(chunk_texts))

        self.prior: Counter = Counter()
        self.cal_gts: list[list[int]] = []
        self.vq_w: TfidfVectorizer | None = None
        self.vq_c: TfidfVectorizer | None = None
        self.cal_Qw = None
        self.cal_Qc = None

    def fit_calibration(self, cal: pd.DataFrame) -> None:
        gts = [list(map(int, g.split())) for g in cal.ground_truth]
        self.prior = build_prior(gts)
        self.set_knn_pool(cal.query_text.tolist(), gts)

    def set_knn_pool(self, cal_queries: list[str], cal_gts: list[list[int]]) -> None:
        """Index labeled calibration queries for kNN voting"""
        self.cal_gts = cal_gts
        cal_lem = [self.normalizer.lem_text(q) for q in cal_queries]
        self.vq_w = TfidfVectorizer(ngram_range=(1, 2))
        self.cal_Qw = normalize(self.vq_w.fit_transform(cal_lem))
        self.vq_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)
        self.cal_Qc = normalize(self.vq_c.fit_transform(cal_queries))

    def _knn_votes(self, queries: list[str]) -> list[tuple[Counter, float]]:
        """Vote for articles of the 20 most similar labeled queries."""
        if self.vq_w is None:
            return [(Counter(), 0.0) for _ in queries]
        q_lem = [self.normalizer.lem_text(q) for q in queries]
        sim_w = (normalize(self.vq_w.transform(q_lem)) @ self.cal_Qw.T).toarray()
        sim_c = (normalize(self.vq_c.transform(queries)) @ self.cal_Qc.T).toarray()
        sim = 0.6 * sim_w + 0.4 * sim_c
        votes_all: list[tuple[Counter, float]] = []
        for i in range(len(queries)):
            nn = np.argsort(-sim[i])[:KNN_K]
            votes: Counter = Counter()
            top_sim = 0.0
            for j in nn:
                if sim[i, j] <= 0:
                    continue
                top_sim = max(top_sim, float(sim[i, j]))
                w = sim[i, j] ** KNN_POW
                for a in self.cal_gts[j]:
                    votes[a] += w
            votes_all.append((votes, top_sim))
        return votes_all

    def _score_matrix(self, queries: list[str]) -> np.ndarray:
        q_lem = [self.normalizer.lem_text(q) for q in queries]
        exp_q = [expand_query(q, ql, self.normalizer) for q, ql in zip(queries, q_lem)]

        sim_tf = norm_rows((normalize(self.vec.transform(exp_q)) @ self.X.T).toarray())
        sim_tf0 = norm_rows((normalize(self.vec.transform(q_lem)) @ self.X.T).toarray())
        sim_bm = norm_rows(
            np.vstack([self.bm25.get_scores(qt.split()) for qt in exp_q])
        )
        sim_bm0 = norm_rows(
            np.vstack([self.bm25.get_scores(qt.split()) for qt in q_lem])
        )
        sim_title = norm_rows((normalize(self.vec_t.transform(exp_q)) @ self.Xt.T).toarray())
        sim_char = norm_rows((normalize(self.vec_c.transform(queries)) @ self.Xc.T).toarray())

        s_exp = 0.50 * sim_tf + 0.25 * sim_bm + 0.15 * sim_title + 0.10 * sim_char
        s_no = 0.50 * sim_tf0 + 0.25 * sim_bm0 + 0.15 * sim_title + 0.10 * sim_char
        scores = 0.70 * s_exp + 0.30 * s_no

        sim_chunks = (normalize(self.vec_ch.transform(exp_q)) @ self.Xch.T).toarray()
        n_articles = len(self.ids)
        sim_chunk = np.zeros((len(queries), n_articles))
        for j in range(n_articles):
            m = self.chunk_owner == j
            sim_chunk[:, j] = sim_chunks[:, m].max(axis=1)
        sim_chunk = norm_rows(sim_chunk)
        scores = 0.65 * scores + 0.35 * sim_chunk

        return scores

    def rank(
        self,
        queries: list[str],
        prior: Counter | None = None,
    ) -> list[list[int]]:
        prior = self.prior if prior is None else prior
        knn_votes = self._knn_votes(queries)
        scores = self._score_matrix(queries)
        mx = max(prior.values()) if prior else 1
        preds: list[list[int]] = []
        for i in range(len(queries)):
            ranked = [self.ids[j] for j in np.argsort(-scores[i])[:40]]
            sc: dict[int, float] = {}
            for r, d in enumerate(ranked):
                sc[d] = (
                    1.0 / (60 + r + 1)
                    + 0.5 * scores[i, self.id2i[d]]
                    + PRIOR_WEIGHT * (prior[d] / mx)
                )
            votes, top_sim = knn_votes[i]
            if votes:
                knn_w = KNN_WEIGHT_MIN + (KNN_WEIGHT_MAX - KNN_WEIGHT_MIN) * top_sim
                vmax = max(votes.values())
                for d, v in votes.items():
                    if d in self.id2i:
                        sc[d] = sc.get(d, 0.0) + knn_w * (v / vmax)
            preds.append(sorted(sc, key=lambda d: -sc[d])[:TOP_K])
        return preds


def evaluate() -> float:
    articles = pd.read_feather(DATA_DIR / "articles.f")
    cal = pd.read_feather(DATA_DIR / "calibration.f")
    retriever = Retriever(articles)
    queries = cal.query_text.tolist()
    gts = [list(map(int, g.split())) for g in cal.ground_truth]

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    preds: list[list[int]] = [[] for _ in queries]
    for tr, te in kf.split(range(len(queries))):
        prior = build_prior([gts[i] for i in tr])
        retriever.set_knn_pool([queries[i] for i in tr], [gts[i] for i in tr])
        part = retriever.rank(
            [queries[i] for i in te], prior=prior
        )
        for idx, p in zip(te, part):
            preds[idx] = p
    score = map_at_10(preds, gts)
    print(f"CV MAP@10 = {score:.4f}")
    return score


def predict() -> Path:
    articles = pd.read_feather(DATA_DIR / "articles.f")
    cal = pd.read_feather(DATA_DIR / "calibration.f")
    test = pd.read_feather(DATA_DIR / "test.f")

    retriever = Retriever(articles)
    retriever.fit_calibration(cal)
    ranked = retriever.rank(test.query_text.tolist())

    answer = test[["query_id"]].copy()
    answer["answer"] = [" ".join(map(str, row)) for row in ranked]
    out_path = OUT_DIR / "answer.csv"
    answer.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(answer)} rows)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--predict", action="store_true")
    args = parser.parse_args()
    if args.eval:
        evaluate()
    if args.predict or not args.eval:
        predict()


if __name__ == "__main__":
    main()
