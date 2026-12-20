"""Prepare IoT-23, UNSW-NB15 and VeReMi for the reproduction experiments.

Outputs ./cache/<name>.npz with:
  Xtr, Xva, Xte (standardized float32), ytr, yva, yte (int), classes, features,
  mu, sd (standardization), logcols (bool mask: log1p applied before standardizing),
  groups (list of one-hot column index groups), kinds (per-feature role for ARS)
plus cross_<name>.npz with the common 7-feature flow schema (IoT-23, UNSW-NB15).
"""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

D = "./data"
OUT = os.environ.get("CACHE", "./cache")
os.makedirs(OUT, exist_ok=True)
N_TOTAL = int(os.environ.get("N_TOTAL", 30000))
FLOOR = 400
SPLIT_SEED = int(os.environ.get("SPLIT_SEED", 0))


def stratified_sample(y, n_total, floor, seed=int(os.environ.get("SAMPLE_SEED", 0))):
    rng = np.random.default_rng(seed)
    cls, cnt = np.unique(y, return_counts=True)
    frac = n_total / len(y)
    idx = []
    for c, n in zip(cls, cnt):
        k = int(min(n, max(round(n * frac), floor)))
        idx.append(rng.choice(np.where(y == c)[0], k, replace=False))
    return np.sort(np.concatenate(idx))


def text_features(text, itr, k=16):
    """Hashed character 2-4-grams of each string column, reduced by a truncated SVD fitted on training rows only,
    plus the string length and a non-empty flag (service-aware encoding of URIs, queries, payloads, DNS/TLS names)."""
    from sklearn.feature_extraction.text import HashingVectorizer
    from sklearn.decomposition import TruncatedSVD
    out = {}
    for c in text.columns:
        s = text[c].fillna("").astype(str).replace({"0.0": "", "-": "", "0": ""})
        if (s.iloc[itr].str.len() > 0).sum() < 20: continue
        H = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4), n_features=2 ** 14, alternate_sign=False).transform(s)
        Z = TruncatedSVD(k, random_state=0).fit(H[itr]).transform(H)
        n = c.replace(".", "_")
        for j in range(k): out[f"txt_{n}_{j}"] = Z[:, j]
        out[f"txt_{n}_len"] = s.str.len().to_numpy(float); out[f"txt_{n}_nonempty"] = (s.str.len() > 0).to_numpy(float)
    return pd.DataFrame(out, index=text.index)


def finish(name, df, y_names, kinds, groups_prefix, extra=None, text=None):
    classes = sorted(set(y_names), key=lambda c: (c != BENIGN[name], c))
    y = np.array([classes.index(c) for c in y_names])
    if text is not None:
        it0, _ = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=SPLIT_SEED)
        T = text_features(text.reset_index(drop=True), it0)
        leak = leakage_screen(T.iloc[it0], np.asarray(y_names)[it0], BENIGN[name])
        print(f"{name} text features: {T.shape[1]} (leakage screen dropped: {leak})")
        T = T.drop(columns=[c for c, _ in leak])
        df = pd.concat([df.reset_index(drop=True), T], axis=1)
        for f in T.columns: kinds[f] = "other"
    feats = list(df.columns)
    X = df.to_numpy(dtype=np.float64)
    # drop constant columns
    keep = X.std(0) > 0
    # split
    idx = np.arange(len(y))
    itr, itmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=SPLIT_SEED)
    iva, ite = train_test_split(itmp, test_size=0.50, stratify=y[itmp], random_state=SPLIT_SEED)
    keep &= X[itr].std(0) > 0
    X = X[:, keep]; feats = [f for f, k in zip(feats, keep) if k]
    kinds = [kinds[f] for f in feats]
    # log1p for non-negative, non-binary columns
    binary = np.array([set(np.unique(X[:, j])) <= {0.0, 1.0} for j in range(X.shape[1])])
    logcols = (X.min(0) >= 0) & ~binary
    Xt = X.copy(); Xt[:, logcols] = np.log1p(Xt[:, logcols])
    # collinearity filter on training split (|r| > 0.95), keep first
    C = np.corrcoef(Xt[itr].T)
    drop = set()
    for a in range(C.shape[0]):
        if a in drop: continue
        for b in range(a + 1, C.shape[0]):
            if b not in drop and abs(C[a, b]) > 0.95:
                drop.add(b)
    sel = np.array([j not in drop for j in range(Xt.shape[1])])
    Xt, X = Xt[:, sel], X[:, sel]
    feats = [f for f, s in zip(feats, sel) if s]; kinds = [k for k, s in zip(kinds, sel) if s]
    logcols, binary = logcols[sel], binary[sel]
    mu, sd = Xt[itr].mean(0), Xt[itr].std(0)
    Z = ((Xt - mu) / sd).astype(np.float32)
    groups = []
    for p in groups_prefix:
        g = [j for j, f in enumerate(feats) if f.startswith(p)]
        if len(g) > 1: groups.append(g)
    np.savez_compressed(f"{OUT}/{name}.npz", Xtr=Z[itr], Xva=Z[iva], Xte=Z[ite],
                        ytr=y[itr], yva=y[iva], yte=y[ite], classes=np.array(classes),
                        features=np.array(feats), mu=mu, sd=sd, logcols=logcols,
                        binary=binary, kinds=np.array(kinds),
                        groups=np.array(json.dumps(groups)))
    cnt = np.bincount(y)
    print(f"{name}: n={len(y)} d={len(feats)} classes={dict(zip(classes, cnt.tolist()))} "
          f"IR={cnt.max()/cnt.min():.0f}:1 groups={len(groups)} dropped_collinear={len(drop)}")
    return itr, iva, ite


BENIGN = {"iot23": "Benign", "unsw": "Normal", "veremi": "Genuine", "ton": "normal", "edge": "Normal"}


def iot23():
    df = pd.read_parquet(f"{D}/IoT2026_meta/lab3/data/iot23_clean.parquet")
    df = df[df.family != "FileDownload"].reset_index(drop=True)   # 18 flows only
    s = stratified_sample(df.family.to_numpy(), N_TOTAL, FLOOR)
    df = df.iloc[s].reset_index(drop=True)
    y = df.family.to_numpy()
    meta = ["scenario", "malware", "detailed_label", "family", "is_attack"]
    F = df.drop(columns=meta + ["id.orig_p"])
    F["id.resp_p"] = service_port(F["id.resp_p"])
    kinds = {}
    for f in F.columns:
        if f.startswith(("proto_", "service_", "conn_state_")): kinds[f] = "cat"
        elif f.startswith("history_"): kinds[f] = "flag"
        elif f == "duration": kinds[f] = "temp"
        elif "bytes" in f or "pkts" in f: kinds[f] = "pay"
        else: kinds[f] = "other"
    itr, iva, ite = finish("iot23", F, y, kinds, ["proto_", "service_", "conn_state_"])
    cross = pd.DataFrame({"dur": df.duration, "spk": df.orig_pkts, "dpk": df.resp_pkts,
                          "sb": df.orig_bytes, "db": df.resp_bytes,
                          "tcp": df.proto_tcp, "udp": df.proto_udp})
    np.savez_compressed(f"{OUT}/cross_iot23.npz", X=cross.to_numpy(float),
                        y=(y != "Benign").astype(int), itr=itr, iva=iva, ite=ite)


def unsw():
    a = pd.read_csv(f"{D}/unsw_full/UNSW_NB15_training-set.csv")
    b = pd.read_csv(f"{D}/unsw_full/UNSW_NB15_testing-set.csv")
    df = pd.concat([a, b], ignore_index=True)
    s = stratified_sample(df.attack_cat.to_numpy(), N_TOTAL, FLOOR)
    df = df.iloc[s].reset_index(drop=True)
    y = df.attack_cat.to_numpy()
    F = df.drop(columns=["id", "attack_cat", "label", "stcpb", "dtcpb"])   # TCP base sequence numbers
    for col, top in [("proto", 8), ("service", 8), ("state", 6)]:
        keepv = F[col].value_counts().index[:top]
        v = F[col].where(F[col].isin(keepv), "other")
        F = pd.concat([F.drop(columns=[col]), pd.get_dummies(v, prefix=col).astype(float)], axis=1)
    kinds = {}
    for f in F.columns:
        if f.startswith(("proto_", "service_", "state_")): kinds[f] = "cat"
        elif f in ("dur", "sinpkt", "dinpkt", "sjit", "djit", "tcprtt", "synack", "ackdat"): kinds[f] = "temp"
        elif any(t in f for t in ("bytes", "pkts", "mean", "load", "body")): kinds[f] = "pay"
        else: kinds[f] = "other"
    itr, iva, ite = finish("unsw", F, y, kinds, ["proto_", "service_", "state_"])
    cross = pd.DataFrame({"dur": df.dur, "spk": df.spkts, "dpk": df.dpkts, "sb": df.sbytes,
                          "db": df.dbytes, "tcp": (df.proto == "tcp").astype(float),
                          "udp": (df.proto == "udp").astype(float)})
    np.savez_compressed(f"{OUT}/cross_unsw.npz", X=cross.to_numpy(float),
                        y=(y != "Normal").astype(int), itr=itr, iva=iva, ite=ite)


VEREMI_NAMES = {0: "Genuine", 1: "ConstPos", 2: "ConstOffset", 4: "RandomPos",
                8: "RandomOffset", 16: "EventualStop"}


def veremi():
    parts = []
    for i, f in enumerate(["at1", "at2", "at4", "at8", "at16"]):
        d = pd.read_csv(f"{D}/Veremi-dataset-classification_meta/Dataset/{f}.csv")
        parts.append(d if i == 0 else d[d.AttackerType != 0])   # genuine rows from one file only
    df = pd.concat(parts, ignore_index=True).dropna()
    y = df.AttackerType.map(VEREMI_NAMES).to_numpy()
    s = stratified_sample(y, N_TOTAL, FLOOR)
    df, y = df.iloc[s].reset_index(drop=True), y[s]
    dt = df.sendtime_2 - df.sendtime_1
    dx, dy = df["pos-x2"] - df["pos-x1"], df["pos-y2"] - df["pos-y1"]
    v1 = np.hypot(df["spd-x1"], df["spd-y1"]); v2 = np.hypot(df["spd-x2"], df["spd-y2"])
    rx, ry = dx - df["spd-x1"] * dt, dy - df["spd-y1"] * dt
    h1, h2 = np.arctan2(df["spd-y1"], df["spd-x1"]), np.arctan2(df["spd-y2"], df["spd-x2"])
    dh = np.angle(np.exp(1j * (h2 - h1)))
    hm = np.arctan2(dy, dx)
    F = pd.DataFrame({"dt": dt, "dx": dx, "dy": dy, "dist": np.hypot(dx, dy), "v1": v1, "v2": v2,
                      "dv": v2 - v1, "acc": (v2 - v1) / dt.clip(lower=1e-3), "rx": rx, "ry": ry,
                      "resid": np.hypot(rx, ry), "dheading": dh,
                      "move_vs_heading": np.angle(np.exp(1j * (hm - h1))),
                      "spd_x1": df["spd-x1"], "spd_y1": df["spd-y1"],
                      "spd_x2": df["spd-x2"], "spd_y2": df["spd-y2"]})
    kinds = {f: ("temp" if f == "dt" else "pay" if f in ("dist", "resid", "v1", "v2") else "other")
             for f in F.columns}
    finish("veremi", F, y, kinds, [])


def service_port(p):
    """Destination port as a service indicator: well-known and registered ports (< 49152, IANA) kept; ports in the
    dynamic/ephemeral range (49152-65535), which identify sessions rather than services, bucketed to 49152."""
    p = pd.to_numeric(p, errors="coerce").fillna(0).to_numpy(float)
    p = np.where(p < 49152, p, 49152.0)
    # label-free frequency filter: a port that recurs in fewer than 0.2% of the records (at least 30) is treated as a
    # session port, not a service, and bucketed with the ephemeral range
    v, c = np.unique(p, return_counts=True); keep = set(v[c >= max(30, 0.002 * len(p))])
    return np.array([x if x in keep else 49152.0 for x in p])


def onehot(F, col, top):
    keepv = F[col].value_counts().index[:top]
    v = F[col].where(F[col].isin(keepv), "other")
    return pd.concat([F.drop(columns=[col]), pd.get_dummies(v, prefix=col).astype(float)], axis=1)


def leakage_screen(F, y, benign, thr=0.999):
    """Drop columns whose value alone separates benign from attack (value -> majority mapping)."""
    yb = (y != benign).astype(int); out = []
    for c in F.columns:
        g = pd.DataFrame({"v": F[c].to_numpy(), "y": yb}).groupby("v")["y"].agg(["sum", "count"])
        acc = (np.maximum(g["sum"], g["count"] - g["sum"]).sum()) / len(yb)
        if acc >= thr and g.shape[0] > 1: out.append((c, round(float(acc), 4)))
    return out


TON_ID = ["src_ip", "dst_ip", "src_port", "dst_port", "dns_query", "ssl_subject", "ssl_issuer",
          "http_uri", "http_user_agent", "label"]
TON_TEXT = ["dns_query", "ssl_subject", "ssl_issuer", "http_uri", "http_user_agent"]
TON_CAT = ["proto", "service", "conn_state", "dns_AA", "dns_RD", "dns_RA", "dns_rejected", "ssl_version",
           "ssl_cipher", "ssl_resumed", "ssl_established", "http_method", "http_version",
           "http_orig_mime_types", "http_resp_mime_types", "weird_name", "weird_notice"]


def ton():
    df = pd.read_csv(f"{D}/ton/TON_IoT_Train_Test_Network.csv", low_memory=False, dtype=str)
    df = df.drop(columns=[c for c in TON_ID if c not in TON_TEXT + ["dst_port"]])   # addresses, source port, label
    n0 = len(df); df = df.drop_duplicates().reset_index(drop=True)
    print(f"ton: removed {n0-len(df)} duplicate rows of {n0}")
    s = stratified_sample(df["type"].to_numpy(), N_TOTAL, FLOOR)
    df = df.iloc[s].reset_index(drop=True)
    y = df["type"].to_numpy(); text = df[TON_TEXT]; F = df.drop(columns=["type"] + TON_TEXT)
    F["dst_port"] = service_port(F["dst_port"])
    num = [c for c in F.columns if c not in TON_CAT]
    for c in num: F[c] = pd.to_numeric(F[c].replace("-", "0"), errors="coerce").fillna(0.0)
    for c in TON_CAT: F = onehot(F, c, 8)
    kinds = {}
    for f in F.columns:
        if f.startswith(tuple(p + "_" for p in TON_CAT)): kinds[f] = "cat"
        elif f == "duration": kinds[f] = "temp"
        elif "bytes" in f or "pkts" in f or "len" in f: kinds[f] = "pay"
        else: kinds[f] = "other"
    itr, iva, ite = finish("ton", F, y, kinds, [p + "_" for p in TON_CAT], text=text)
    cross = pd.DataFrame({"dur": F.duration, "spk": F.src_pkts, "dpk": F.dst_pkts, "sb": F.src_bytes,
                          "db": F.dst_bytes, "tcp": F.get("proto_tcp", 0.0), "udp": F.get("proto_udp", 0.0)})
    np.savez_compressed(f"{OUT}/cross_ton.npz", X=cross.to_numpy(float),
                        y=(y != "normal").astype(int), itr=itr, iva=iva, ite=ite)


# Author-recommended drop list (IEEE DataPort readme) plus raw sequence/checksum/stream identifiers.
EDGE_DROP = ["frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
             "http.file_data", "http.request.full_uri", "icmp.transmit_timestamp", "http.request.uri.query",
             "tcp.options", "tcp.payload", "tcp.srcport", "tcp.dstport", "udp.port", "mqtt.msg",
             "tcp.ack_raw", "tcp.checksum", "icmp.checksum", "icmp.seq_le", "udp.stream", "dns.qry.name",
             "Attack_label"]
# Service-aware encoding: request/payload strings are encoded as text features (tcp.options, which carries raw TCP
# timestamp values that fingerprint sessions, and tcp.srcport stay dropped); destination ports become service indicators.
EDGE_TEXT = ["http.file_data", "http.request.full_uri", "http.request.uri.query", "tcp.payload", "mqtt.msg", "dns.qry.name"]
EDGE_PORT = ["tcp.dstport", "udp.port"]
if os.environ.get("EDGE_WITH_OPTS"): EDGE_TEXT = EDGE_TEXT + ["tcp.options"]   # leakage ablation only
EDGE_CAT = ["http.request.method", "http.referer", "http.request.version", "dns.qry.name.len",
            "mqtt.conack.flags", "mqtt.protoname", "mqtt.topic"]


def edge():
    df = pd.read_csv(f"{D}/edge/ML-EdgeIIoT-dataset.csv.gz", low_memory=False, dtype=str)
    # canonicalise the '0' vs '0.0' placeholder (normal and attack branches were serialised differently)
    for c in df.columns:
        if c != "Attack_type":
            df[c] = df[c].str.strip().replace({"0": "0.0"})
    n0 = len(df); df = df.drop_duplicates().reset_index(drop=True)   # exact duplicate packets (raw record)
    n1 = len(df)
    for c in EDGE_PORT: df[c] = service_port(df[c])
    df = df.drop(columns=[c for c in EDGE_DROP if c not in EDGE_TEXT + EDGE_PORT])
    num = [c for c in df.columns if c not in EDGE_CAT + EDGE_TEXT + ["Attack_type"]]
    for c in num: df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=num).reset_index(drop=True)
    print(f"edge: removed {n0-n1} duplicate raw records and {n1-len(df)} malformed rows of {n0}")
    leak = leakage_screen(df.drop(columns=["Attack_type"] + EDGE_TEXT), df["Attack_type"].to_numpy(), "Normal")
    print("edge leakage screen (dropped):", leak)
    df = df.drop(columns=[c for c, _ in leak])
    s = stratified_sample(df["Attack_type"].to_numpy(), N_TOTAL, FLOOR)
    df = df.iloc[s].reset_index(drop=True)
    y = df["Attack_type"].to_numpy(); text = df[EDGE_TEXT]; F = df.drop(columns=["Attack_type"] + EDGE_TEXT)
    cats = [c for c in EDGE_CAT if c in F.columns]
    for c in cats: F = onehot(F, c, 6)
    F.columns = [c.replace(".", "_") for c in F.columns]
    cp = [c.replace(".", "_") + "_" for c in cats]
    kinds = {}
    for f in F.columns:
        if f.startswith(tuple(cp)): kinds[f] = "cat"
        elif f.startswith(("tcp_connection", "tcp_flags_", "http_response", "dns_retransmit")): kinds[f] = "flag"
        elif "time" in f: kinds[f] = "temp"
        elif "len" in f: kinds[f] = "pay"
        else: kinds[f] = "other"
    finish("edge", F, y, kinds, cp, text=text)


if __name__ == "__main__":
    for fn in sys.argv[1:] or ["iot23", "unsw", "veremi"]:
        globals()[fn]()
