#!/usr/bin/env python3

# https://graphsinspace.net
# https://tigraphs.pmf.uns.ac.rs


from __future__ import annotations

import argparse
import itertools
import random
import sys
import types
from pathlib import Path

import typing as _typing
import typing_extensions as _typing_extensions

if not hasattr(_typing_extensions, "TypeIs"):
    if hasattr(_typing, "TypeIs"):
        _typing_extensions.TypeIs = _typing.TypeIs  # type: ignore[attr-defined]
    else:
        _typing_extensions.TypeIs = _typing.TypeGuard  # type: ignore[attr-defined]

import numpy as np
import pandas as pd

if not hasattr(np, "int"):
    np.int = int  # type: ignore[attr-defined, assignment]

REPO_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "graspe" / "src" / "graspe"
if not REPO_ROOT.is_dir():
    raise SystemExit(
        f"Nedostaje klon graspe: {REPO_ROOT}\n"
        "git clone https://github.com/graphsinspace/graspe.git third_party/graspe"
    )

if "dgl" not in sys.modules:
    _dgl = types.ModuleType("dgl")

    class _DGLGraph:
        pass

    _dgl.DGLGraph = _DGLGraph
    _dgl.from_networkx = lambda *a, **k: None
    sys.modules["dgl"] = _dgl

sys.path.insert(0, str(REPO_ROOT))

import networkx as nx  # noqa: E402
from common.graph import Graph as GraspeGraph  # noqa: E402
from embeddings.embedding_randw import UnbiasedWalk  # noqa: E402

_DATA = Path(__file__).resolve().parents[1] / "data"
DEFAULT_CSV = _DATA / "loto7hh_4586_k24.csv"
DEFAULT_COMBOS = _DATA / "kombinacijeH_39C7.csv"
SEED = 39

TUNED_DECAY = 0.999
TUNED_DIM = 32
TUNED_PATH_NUMBER = 55
TUNED_PATH_LENGTH = 14
TUNED_NUM_WALKS_UNBIASED = 56
TUNED_WALK_LENGTH_UNBIASED = 14
TUNED_W2V_EPOCHS = 18

NODE_ORDER = list(range(1, 40))


def load_draws(csv_path: Path):
    df = pd.read_csv(csv_path, encoding="utf-8")
    cols = [f"Num{i}" for i in range(1, 8)]
    if all(c in df.columns for c in cols):
        use = cols
    else:
        use = list(df.columns[:7])
    draws = []
    for _, row in df.iterrows():
        draws.append(sorted(int(row[c]) for c in use))
    return draws


def dynamic_pair_weights(draws: list[list[int]], decay: float) -> dict[tuple[int, int], float]:
    T = len(draws)
    acc: dict[tuple[int, int], float] = {}
    for t, nums in enumerate(draws):
        w = float(decay) ** (T - 1 - t)
        for u, v in itertools.combinations(nums, 2):
            a, b = (u, v) if u < v else (v, u)
            acc[(a, b)] = acc.get((a, b), 0.0) + w
    return acc


def marginal_node_weights(draws: list[list[int]], decay: float) -> dict[int, float]:
    T = len(draws)
    acc = {n: 0.0 for n in range(1, 40)}
    for t, nums in enumerate(draws):
        w = float(decay) ** (T - 1 - t)
        for n in nums:
            acc[n] += w
    return acc


def build_graspe_graph(pair_w: dict[tuple[int, int], float]) -> GraspeGraph:
    G = GraspeGraph()
    for i in range(1, 40):
        G.add_node(i)
    for (u, v), w in pair_w.items():
        if w <= 0:
            continue
        G.add_edge(u, v, weight=w)
        G.add_edge(v, u, weight=w)
    return G


def _to_undirected_nx(G: GraspeGraph) -> nx.Graph:
    return G.to_networkx().to_undirected()


def deepwalk_corpus_nx(
    G_undir: nx.Graph,
    path_number: int,
    path_length: int,
    rng: random.Random,
) -> list[list[str]]:
    nodes = list(G_undir.nodes())
    walks: list[list[str]] = []
    for _ in range(path_number):
        rng.shuffle(nodes)
        for start in nodes:
            walk = [start]
            for _ in range(path_length - 1):
                nbrs = list(G_undir.neighbors(walk[-1]))
                if not nbrs:
                    break
                walk.append(rng.choice(nbrs))
            walks.append([str(x) for x in walk])
    return walks


def _word2vec_from_walks(walks: list[list[str]], dim: int, seed: int) -> dict[int, np.ndarray]:
    import gensim
    from gensim.models import Word2Vec

    major = int(gensim.__version__.split(".")[0])
    workers = 1
    if major >= 4:
        model = Word2Vec(
            walks,
            vector_size=dim,
            window=5,
            min_count=0,
            sg=1,
            workers=workers,
            seed=seed,
            epochs=TUNED_W2V_EPOCHS,
        )
    else:
        model = Word2Vec(
            walks,
            size=dim,
            window=5,
            min_count=0,
            sg=1,
            workers=workers,
            seed=seed,
        )
    wv = model.wv
    out: dict[int, np.ndarray] = {}
    for n in range(1, 40):
        s = str(n)
        out[n] = np.asarray(wv[s], dtype=np.float64) if s in wv else np.zeros(dim, dtype=np.float64)
    return out


def run_deepwalk_nx(
    G: GraspeGraph, dim: int, path_number: int, path_length: int, seed: int
) -> dict[int, np.ndarray]:
    rng = random.Random(seed)
    walks = deepwalk_corpus_nx(_to_undirected_nx(G), path_number, path_length, rng)
    return _word2vec_from_walks(walks, dim, seed)


def _patch_randw_word2vec_epochs() -> None:
    import gensim
    from gensim.models import Word2Vec

    import embeddings.embedding_randw as rw

    def embed_patched(self) -> None:
        rw.Embedding.embed(self)
        walks = self.simulate_walks()
        walks = [list(map(str, w)) for w in walks]
        major = int(gensim.__version__.split(".")[0])
        workers = max(1, int(self._workers))
        if major >= 4:
            model = Word2Vec(
                sentences=walks,
                vector_size=self._d,
                min_count=0,
                sg=1,
                workers=workers,
                seed=int(self._seed),
                epochs=TUNED_W2V_EPOCHS,
            )
        else:
            model = Word2Vec(
                sentences=walks,
                size=self._d,
                min_count=0,
                sg=1,
                workers=workers,
                seed=int(self._seed),
            )
        self._embedding = {}
        for node in self._g.nodes():
            self._embedding[node[0]] = np.asarray(
                model.wv[str(node[0])], dtype=np.float64
            )

    rw.RWEmbBase.embed = embed_patched


_patch_randw_word2vec_epochs()


def run_unbiased_walk(
    G: GraspeGraph, dim: int, num_walks: int, walk_length: int, seed: int
) -> dict[int, np.ndarray]:
    random.seed(seed)
    np.random.seed(seed)
    emb = UnbiasedWalk(
        G,
        d=dim,
        num_walks=num_walks,
        walk_length=walk_length,
        workers=1,
        seed=seed,
    )
    emb.embed()
    return {n: emb[n].copy() for n in range(1, 40)}


def l2_normalize_rows(vecs: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    out = {}
    for k, v in vecs.items():
        n = np.linalg.norm(v)
        out[k] = (v / n).astype(np.float64) if n > 1e-12 else v.copy()
    return out


def ensemble_vectors(
    a: dict[int, np.ndarray], b: dict[int, np.ndarray], dim: int
) -> dict[int, np.ndarray]:
    a_n = l2_normalize_rows(a)
    b_n = l2_normalize_rows(b)
    return {n: (a_n[n] + b_n[n]) / 2.0 for n in range(1, 40)}


def _recent_window(draws: list[list[int]], n_last: int) -> list[list[int]]:
    n_last = int(n_last)
    if n_last <= 0:
        return draws
    return draws[-n_last:] if len(draws) >= n_last else draws


def pseudo_labels_recent(draws: list[list[int]], n_last: int) -> dict[int, int]:
    """1 ako se broj pojavio u bar jednom od poslednjih n_last izvlačenja."""
    window = _recent_window(draws, n_last)
    appeared: set[int] = set()
    for nums in window:
        appeared.update(nums)
    return {x: 1 if x in appeared else 0 for x in NODE_ORDER}


def pseudo_labels_recent_freq(draws: list[list[int]], n_last: int) -> dict[int, int]:
    """
    1 ako je broj pojavljivanja u prozoru >= medijana broja pojava po svim čvorovima.
    Ima smisla i za veliko N (svi su „pali“, ali frekvencije se razlikuju).
    """
    window = _recent_window(draws, n_last)
    counts = {i: 0 for i in NODE_ORDER}
    for nums in window:
        for n in nums:
            counts[n] += 1
    vals = np.array([counts[i] for i in NODE_ORDER], dtype=np.float64)
    thr = float(np.median(vals))
    return {i: 1 if counts[i] >= thr else 0 for i in NODE_ORDER}


def pseudo_labels_marginal_binary(
    draws: list[list[int]], decay: float, quantile: float
) -> dict[int, int]:
    """1 ako je marginalna težina (decay) >= kvantilu raspodele po svim čvorovima."""
    m = marginal_node_weights(draws, decay)
    vals = np.array([m[i] for i in NODE_ORDER], dtype=np.float64)
    thr = float(np.quantile(vals, float(quantile)))
    return {i: 1 if m[i] >= thr else 0 for i in NODE_ORDER}


def pseudo_labels_marginal_tertile(draws: list[list[int]], decay: float) -> dict[int, int]:
    """0 / 1 / 2 po tercilima marginalne težine (decay)."""
    m = marginal_node_weights(draws, decay)
    vals = np.array([m[i] for i in NODE_ORDER], dtype=np.float64)
    q1, q2 = np.quantile(vals, [1.0 / 3.0, 2.0 / 3.0])
    out: dict[int, int] = {}
    for i in NODE_ORDER:
        v = m[i]
        if v <= q1:
            out[i] = 0
        elif v <= q2:
            out[i] = 1
        else:
            out[i] = 2
    return out


def vectors_to_xy(
    vectors: dict[int, np.ndarray], labels: dict[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    X = np.stack([vectors[n].astype(np.float64, copy=False) for n in NODE_ORDER])
    y = np.array([labels[n] for n in NODE_ORDER], dtype=int)
    return X, y


def seven_from_knn_proba(
    clf, X: np.ndarray, y: np.ndarray, node_order: list[int]
) -> tuple[list[int], str]:
    """
    Fit na svim čvorovima, zatim 7 brojeva sa najvećom predict_proba za „top“ klasu.
    Binarno: klasa 1. Za 3 klase: klasa max(0,1,2) (= najviši tercil).
    Eksperimentalno — uči na istim podacima kao predikcija (nije nezavisna provera).
    """
    clf.fit(X, y)
    P = clf.predict_proba(X)
    cl = clf.classes_
    if P.shape[1] == 2:
        if 1 in cl:
            col = list(cl).index(1)
            note = "P(klasa=1) | binarno"
        else:
            col = 1
            note = f"P(klasa={cl[col]}) | binarno"
    else:
        hot = int(np.max(cl))
        col = list(cl).index(hot)
        note = f"P(klasa={hot}) | najviša pseudo-oznaka"
    scores = P[:, col]
    order = np.argsort(-scores)
    top7 = sorted(int(node_order[i]) for i in order[:7])
    return top7, note


def build_vectors(
    G: GraspeGraph,
    embed: str,
    dim: int,
    seed: int,
    path_number: int,
    path_length: int,
    num_walks: int,
    walk_length: int,
) -> tuple[dict[int, np.ndarray], str]:
    if embed == "deepwalk":
        return run_deepwalk_nx(G, dim, path_number, path_length, seed), "DeepWalk (NX+W2V)"
    if embed == "unbiased":
        return run_unbiased_walk(G, dim, num_walks, walk_length, seed), "UnbiasedWalk"
    v_dw = run_deepwalk_nx(G, dim, path_number, path_length, seed)
    v_ub = run_unbiased_walk(G, dim, num_walks, walk_length, seed)
    return ensemble_vectors(v_dw, v_ub, dim), "Ensemble (DW+UB)"


def main():
    ap = argparse.ArgumentParser(
        description="GRASP loto grupa 7: pseudo-oznake + sklearn kNN na embeddingu"
    )
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--combos", type=Path, default=DEFAULT_COMBOS)
    ap.add_argument("--decay", type=float, default=TUNED_DECAY)
    ap.add_argument("--dim", type=int, default=TUNED_DIM)
    ap.add_argument(
        "--embed",
        choices=("unbiased", "deepwalk", "ensemble"),
        default="ensemble",
    )
    ap.add_argument("--path-number", type=int, default=TUNED_PATH_NUMBER)
    ap.add_argument("--path-length", type=int, default=TUNED_PATH_LENGTH)
    ap.add_argument("--num-walks", type=int, default=TUNED_NUM_WALKS_UNBIASED)
    ap.add_argument("--walk-length", type=int, default=TUNED_WALK_LENGTH_UNBIASED)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument(
        "--label-mode",
        choices=("recent", "recent_freq", "marginal_binary", "marginal_tertile"),
        default="marginal_binary",
        help="recent: bar jednom u prozoru; recent_freq: često u prozoru (medijan broja pojava); marginal_*",
    )
    ap.add_argument(
        "--recent-n",
        type=int,
        default=20,
        help="Za recent / recent_freq: koliko poslednjih kola (0 = sva istorija)",
    )
    ap.add_argument(
        "--quantile",
        type=float,
        default=0.5,
        help="Za marginal_binary: prag = ovaj kvantil marginalnih težina (npr. 0.75 = 'visoka' četvrt)",
    )
    ap.add_argument(
        "--knn-neighbors",
        type=int,
        default=5,
        help="KNeighborsClassifier n_neighbors (mora biti < broj uzoraka u treningu za LOO)",
    )
    ap.add_argument(
        "--cv",
        type=str,
        default="loo",
        help="loo | ili ceo broj foldova (npr. 5) za StratifiedKFold",
    )
    ap.add_argument(
        "--scale",
        action="store_true",
        help="StandardScaler pre kNN (Pipeline)",
    )
    ap.add_argument(
        "--report",
        action="store_true",
        help="Ispiši classification_report na punom LOO predviđanju",
    )
    ap.add_argument(
        "--predict",
        action="store_true",
        help="Sedmorka: 7 brojeva sa najvećom kNN P(top-klasa) posle fit na svih 39 (heuristika)",
    )
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    draws = load_draws(args.csv)
    pair_w = dynamic_pair_weights(draws, args.decay)
    G = build_graspe_graph(pair_w)
    vectors, emb_label = build_vectors(
        G,
        args.embed,
        args.dim,
        args.seed,
        args.path_number,
        args.path_length,
        args.num_walks,
        args.walk_length,
    )

    if args.label_mode == "recent":
        labels = pseudo_labels_recent(draws, args.recent_n)
        label_desc = (
            f"recent (poslednjih {args.recent_n} kola)"
            if args.recent_n > 0
            else "recent (sva istorija)"
        )
    elif args.label_mode == "recent_freq":
        labels = pseudo_labels_recent_freq(draws, args.recent_n)
        label_desc = (
            f"recent_freq (pojave u poslednjih {args.recent_n} kola >= medijan)"
            if args.recent_n > 0
            else "recent_freq (sva istorija, pojave >= medijan)"
        )
    elif args.label_mode == "marginal_binary":
        labels = pseudo_labels_marginal_binary(draws, args.decay, args.quantile)
        label_desc = f"marginal_binary (q={args.quantile}, decay={args.decay})"
    else:
        labels = pseudo_labels_marginal_tertile(draws, args.decay)
        label_desc = f"marginal_tertile (decay={args.decay})"

    X, y = vectors_to_xy(vectors, labels)
    if args.label_mode == "recent" and np.unique(y).size < 2:
        print(
            "[graspe7] U prozoru svi brojevi bar jednom pali → prelazim na recent_freq "
            "(1 = broj pojava >= medijan). Eksplicitno: --label-mode recent_freq"
        )
        labels = pseudo_labels_recent_freq(draws, args.recent_n)
        label_desc = (
            f"recent→recent_freq (poslednjih {args.recent_n} kola, pojave >= medijan)"
            if args.recent_n > 0
            else "recent→recent_freq (sva istorija)"
        )
        X, y = vectors_to_xy(vectors, labels)

    classes = np.unique(y)
    if classes.size < 2:
        hint = (
            "Promeni --label-mode / --quantile.\n"
            "  • `recent_freq` ili `marginal_binary` / `marginal_tertile`.\n"
            "  • Staro `recent` sa malim --recent-n ako želiš strogo „palo / nije palo“."
        )
        raise SystemExit("Samo jedna klasa u oznakama.\n" + hint)

    from sklearn.metrics import classification_report
    from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_predict, cross_val_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    knn_k = max(1, int(args.knn_neighbors))
    if args.cv.lower().strip() == "loo":
        cv = LeaveOneOut()
        n_train = X.shape[0] - 1
        if knn_k >= n_train:
            raise SystemExit(
                f"--knn-neighbors={knn_k} mora biti < {n_train} (trening veličina pri LOO)"
            )
    else:
        try:
            n_splits = int(args.cv)
        except ValueError as e:
            raise SystemExit("--cv mora biti 'loo' ili ceo broj foldova") from e
        if n_splits < 2 or n_splits > X.shape[0]:
            raise SystemExit(f"Neispravan broj foldova: {n_splits}")
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)

    if args.scale:
        clf = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=knn_k))
    else:
        clf = KNeighborsClassifier(n_neighbors=knn_k)

    accs = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    f1s = cross_val_score(clf, X, y, cv=cv, scoring="f1_macro")

    print(f"CSV izvučenih: {args.csv.resolve()}")
    print(f"CSV svih komb.: {args.combos.resolve()}  (postoji: {args.combos.is_file()})")
    print(f"Izvlačenja: {len(draws)} | parova u grafu: {len(pair_w)} | decay={args.decay}")
    print(f"graspe: {REPO_ROOT}")
    print(f"Embedding: {emb_label} | oznake: {label_desc}")
    print(f"kNN n_neighbors={knn_k} | cv={args.cv} | scale={bool(args.scale)}")
    print(f"Raspodela klasa: {dict(zip(*np.unique(y, return_counts=True)))}")
    print()
    print(f"CV accuracy:   mean={accs.mean():.4f} std={accs.std():.4f}")
    print(f"CV F1 (macro): mean={f1s.mean():.4f} std={f1s.std():.4f}")

    if args.report:
        y_hat = cross_val_predict(clf, X, y, cv=cv)
        print()
        print(classification_report(y, y_hat, digits=4))
    if args.predict:
        combo, pred_note = seven_from_knn_proba(clf, X, y, NODE_ORDER)
        print()
        print("Predikcija (kNN, fit na svim čvorovima — nije isto što CV; pseudo-oznake):")
        print(f"  {pred_note}")
        print(f"  {combo}")
    print()


if __name__ == "__main__":
    main()




"""
# sedmorka po kNN verovatnoći

python3 graspe7_loto_classification.py --predict

Izvlačenja: 4586 | parova u grafu: 741 | decay=0.999
graspe: /Users/4c/Desktop/GHQ/third_party/graspe/src/graspe
Embedding: Ensemble (DW+UB) | oznake: marginal_binary (q=0.5, decay=0.999)
kNN n_neighbors=5 | cv=loo | scale=False
Raspodela klasa: {0: 19, 1: 20}

CV accuracy:   mean=0.3333 std=0.4714
CV F1 (macro): mean=0.3333 std=0.4714

Predikcija (kNN, fit na svim čvorovima — nije isto što CV; pseudo-oznake):
  P(klasa=1) | binarno
  [3, 6, x, y, z, 38, 39]
"""




"""
python3 graspe7_loto_classification.py

Izvlačenja: 4586 | parova u grafu: 741 | decay=0.999
graspe: /Users/4c/Desktop/GHQ/third_party/graspe/src/graspe
Embedding: Ensemble (DW+UB) | oznake: marginal_binary (q=0.5, decay=0.999)
kNN n_neighbors=5 | cv=loo | scale=False
Raspodela klasa: {0: 19, 1: 20}

CV accuracy:   mean=0.3333 std=0.4714
CV F1 (macro): mean=0.3333 std=0.4714
"""




"""
# Ako hoćeš direktno „palo u poslednjih N kola“, koristi manji N:

python3 graspe7_loto_classification.py --label-mode recent --recent-n 15

Izvlačenja: 4586 | parova u grafu: 741 | decay=0.999
graspe: /Users/4c/Desktop/GHQ/third_party/graspe/src/graspe
Embedding: Ensemble (DW+UB) | oznake: recent (poslednjih 15 kola)
kNN n_neighbors=5 | cv=loo | scale=False
Raspodela klasa: {0: 1, 1: 38}

CV accuracy:   mean=0.9744 std=0.1581
CV F1 (macro): mean=0.9744 std=0.1581
"""




"""
# direktno recent:

python3 graspe7_loto_classification.py --label-mode recent --recent-n 200

Izvlačenja: 4586 | parova u grafu: 741 | decay=0.999
graspe: /Users/4c/Desktop/GHQ/third_party/graspe/src/graspe
Embedding: Ensemble (DW+UB) | oznake: recent→recent_freq (poslednjih 200 kola, pojave >= medijan)
kNN n_neighbors=5 | cv=loo | scale=False
Raspodela klasa: {0: 14, 1: 25}

CV accuracy:   mean=0.5128 std=0.4998
CV F1 (macro): mean=0.5128 std=0.4998
"""




"""
# eksplicitno recent_freq:

python3 graspe7_loto_classification.py --label-mode recent_freq --recent-n 200

Izvlačenja: 4586 | parova u grafu: 741 | decay=0.999
graspe: /Users/4c/Desktop/GHQ/third_party/graspe/src/graspe
Embedding: Ensemble (DW+UB) | oznake: recent_freq (pojave u poslednjih 200 kola >= medijan)
kNN n_neighbors=5 | cv=loo | scale=False
Raspodela klasa: {0: 14, 1: 25}

CV accuracy:   mean=0.5128 std=0.4998
CV F1 (macro): mean=0.5128 std=0.4998
"""




"""
python3 graspe7_loto_classification.py --label-mode marginal_binary --quantile 0.75 --cv 5 --scale --report

Izvlačenja: 4586 | parova u grafu: 741 | decay=0.999
graspe: /Users/4c/Desktop/GHQ/third_party/graspe/src/graspe
Embedding: Ensemble (DW+UB) | oznake: marginal_binary (q=0.75, decay=0.999)
kNN n_neighbors=5 | cv=5 | scale=True
Raspodela klasa: {0: 29, 1: 10}

CV accuracy:   mean=0.7714 std=0.0429
CV F1 (macro): mean=0.5004 std=0.1437

              precision    recall  f1-score   support

           0     0.7632    1.0000    0.8657        29
           1     1.0000    0.1000    0.1818        10

    accuracy                         0.7692        39
   macro avg     0.8816    0.5500    0.5237        39
weighted avg     0.8239    0.7692    0.6903        39

"""




"""
python3 graspe7_loto_classification.py --label-mode marginal_binary --quantile 0.75 --cv 5 --scale

Izvlačenja: 4586 | parova u grafu: 741 | decay=0.999
graspe: /Users/4c/Desktop/GHQ/third_party/graspe/src/graspe
Embedding: Ensemble (DW+UB) | oznake: marginal_binary (q=0.75, decay=0.999)
kNN n_neighbors=5 | cv=5 | scale=True
Raspodela klasa: {0: 29, 1: 10}

CV accuracy:   mean=0.7714 std=0.0429
CV F1 (macro): mean=0.5004 std=0.1437
"""




"""
python3 graspe7_loto_classification.py --label-mode marginal_binary --quantile 0.75 --cv 5

Izvlačenja: 4586 | parova u grafu: 741 | decay=0.999
graspe: /Users/4c/Desktop/GHQ/third_party/graspe/src/graspe
Embedding: Ensemble (DW+UB) | oznake: marginal_binary (q=0.75, decay=0.999)
kNN n_neighbors=5 | cv=5 | scale=False
Raspodela klasa: {0: 29, 1: 10}

CV accuracy:   mean=0.7714 std=0.0429
CV F1 (macro): mean=0.5004 std=0.1437
"""




################################################################################




"""

Klasifikacija (evaluation/classifications/, npr. kNN u sklearn smislu)
Korisno ako napravim pseudo-oznake 
(npr. „palo u poslednjih N kola“, 
„visoka marginalna težina“). # nije korišćen u fusionu

→ Više posla u dizajnu oznaka nego u samom graspe kodu. 
# nije korišćen u fusionu


GRASP loto — **grupa 7 (klasifikacija / kNN)**, po tački 4 u `graspe3_loto_fusion_kom.py`.

Pseudo-oznake na čvorovima 1–39 (npr. „palo u poslednjih N kola“, „visoka marginalna težina“),
zatim **sklearn kNN** na embedding vektorima — u duhu `evaluation/classifications/skl_classifiers.py`
(KNeighborsClassifier), ovde sa **cross-val** (LOO ili StratifiedKFold) jer je uzorak mali (39 čvorova).

Nije u fusionu; služi za eksperiment sa oznakama i embeddingom (tune graspe2/graspe3).

Zahtevi: numpy, pandas, networkx, gensim, sklearn; klon `third_party/graspe`.

Podrazumevano: `marginal_binary`. Za `recent` sa velikim N skripta **automatski** prelazi na
`recent_freq` (pojave ≥ medijan) ako su svi brojevi bar jednom pali. Ili eksplicitno `--label-mode recent_freq`.


recent — 1 ako se broj pojavio u bar jednom od poslednjih --recent-n kola (0 = cela istorija).
marginal_binary — 1 ako je marginalna težina (isti --decay kao za graf) ≥ kvantilu --quantile (podrazumevano 0.5; npr. 0.75 = „gornja četvrt“).
marginal_tertile — klase 0 / 1 / 2 po tercilima marginala.
Model: sklearn.neighbors.KNeighborsClassifier (kao u evaluation/classifications/skl_classifiers.py), opciono StandardScaler (--scale) preko Pipeline.

Validacija: podrazumevano --cv loo (Leave-One-Out); ili --cv 5 (StratifiedKFold). Ispisuju se srednji accuracy i F1 macro; sa --report i classification_report (LOO cross_val_predict).

Embedding: isto kao graspe5 — deepwalk / unbiased / ensemble na dinamičkom grafu.


Podrazumevani recent sa --recent-n 120 gotovo uvek pokriva sve brojeve 1-39 u lotou → svi dobiju oznaku 1. Menja se podrazumevano na marginal_binary (medijan marginala) da se uvek dobiju dve klase.


Šta se dešavalo: sa --label-mode recent i --recent-n 120 u poslednjih 120 kola gotovo sigurno svi brojevi 1–39 bar jednom padnu → sve oznake 1 → jedna klasa.


Dodajem režim recent_freq: sa velikim N svi brojevi padnu bar jednom, ali broj pojavljivanja u prozoru se razlikuje — podela po medijanu broja pojava daje dve klase.

Dodajem režim recent_freq i automatski prelazak sa recent na podelu po broju pojava kada su svi brojevi bar jednom pali (npr. --recent-n 200).


Zašto: Sa --recent-n 200 u lotou skoro uvek svaki broj 1-39 bar jednom padne → daje samo klasu 1.


Novi režim recent_freq: broji pojave u prozoru; klasa 1 ako je broj pojava ≥ medijan među svih 39 brojeva (i dalje „nedavno“, ali po učestalosti).
Za recent: ako posle označavanja ostane jedna klasa, skripta automatski pređe na recent_freq i ispiše jednu liniju [graspe7] ....
Može i direktno ili eksplicitno.

Strogo „bar jednom palo / nije palo“ i dalje se dobije sa manjim --recent-n (npr. 12-20) i --label-mode recent — tada obično nema potrebe za fallback.


Dodajem --predict: nakon CV, fit na svih 39 uzoraka i sedmorka = 7 brojeva sa najvećom predict_proba za „top“ klasu (binarno: klasa 1).


Posle metrika, kNN se ponovo trenira na svih 39 čvorova.
Sedmorka = 7 brojeva sa najvećom predict_proba za „top“ klasu: kod binarnih oznaka to je P(klasa=1); kod tercila to je P(klasa=2) (najviši tercil).

To je heuristika na istim podacima na kojima se trenira (nije nezavisna provera kao CV); 
zavisi od pseudo-oznaka, ne od „pravog“ narednog kola. 
Za klasičnu sedmorku iz grafa+embeddinga i dalje su graspe2 / graspe5 / graspe6 --predict / fusion.

"""
