"""Download the six core datasets from public GitHub mirrors and verify them.

Usage:  python scripts/get_data.py [--dest data/raw]
Each file is checked against the SHA-256 recorded when the data were
verified against published row and class counts. A mismatch stops the script.
"""
import argparse, hashlib, os, sys, urllib.request

FILES = {
    "UNSW_NB15_training-set.csv": ("https://raw.githubusercontent.com/ushukkla/nospammers/master/UNSW_NB15_training-set.csv",
                                   "7ec02e7e44d72bd265716b33fda0c7f2188b658e3a4ae1aa2c4b306134cd818c"),
    "UNSW_NB15_testing-set.csv": ("https://raw.githubusercontent.com/ushukkla/nospammers/master/UNSW_NB15_testing-set.csv",
                                  "0ebd9eb06d53ae223fbe7948737985e851e00e9c20140508d653de4b1655fdd6"),
    "KDDTrain+.txt": ("https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
                      "1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95"),
    "KDDTest+.txt": ("https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt",
                     "fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84"),
    "heart_disease_cl.rda": ("https://raw.githubusercontent.com/coatless-rpkg/ucidata/master/data/heart_disease_cl.rda",
                             "e0155418330518a18d6453b860059ae2e4a8ab958bd5bdbee5ac6b97ec6024e5"),
    "heart_disease_hu.rda": ("https://raw.githubusercontent.com/coatless-rpkg/ucidata/master/data/heart_disease_hu.rda",
                             "9311a1f4188f2f321417e2847c59bfcad96c1a8b1e9d1619e922f550f860761a"),
    "heart_disease_ch.rda": ("https://raw.githubusercontent.com/coatless-rpkg/ucidata/master/data/heart_disease_ch.rda",
                             "84b8c706bee05fa7b0621e9402b59217e89918aaa8a1446240394a3d3a7d0dc5"),
    "heart_disease_va.rda": ("https://raw.githubusercontent.com/coatless-rpkg/ucidata/master/data/heart_disease_va.rda",
                             "04057979b4e90a780ff673849c39486586681b377bd02a62ec024a9ffbfab784"),
    "diabetic_data.csv": ("https://raw.githubusercontent.com/Tasnimekaabachi/diabetic-patients-readmission-/main/diabetic_data.csv",
                          "da21942c25a10a51a8842907ab01a8530b06232616b17d317441d592a20c4359"),
    "beans.rda": ("https://raw.githubusercontent.com/topepo/beans/main/data/beans.rda",
                  "e39a309b2d73e52e150bad22db9893cb36f737d877d5bd8979d7c430a6c65d94"),
    "covtype.data.gz": ("https://raw.githubusercontent.com/manavpatel1092/Classification-of-Forest-Cover-Type/master/covtype.data.gz",
                        "614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771"),
}


# Fresh confirmation datasets (PMLB copies on GitHub's large-file server), saved to <dest>/../pmlb
PMLB = "https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{0}/{0}.tsv.gz"
PMLB_FILES = {
    "satimage": "1ee8cf9693351db7afe68f6fc32942845caae3e1030c688efa6c5d0b24229f46",
    "soybean": "67916235a94a1123117e2b1135c6c73c2de5c053d8da1b3767679a02f5d88295",
    "ann_thyroid": "3a4434a1f86ea83db795dd5acd7576c0e782287d9d32df74eef20e29bc1c45cd",
    "dermatology": "c8852ba546e92249debecd9a897cda3f94fd10872fa13c62eb14ab40e279166e",
    "pendigits": "73294fc30c2c50bf737c954d04cca3a1be69508535d3d52e2512ec88fefaad3f",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw"))
    a = ap.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    bad = []
    for name, (url, digest) in FILES.items():
        path = os.path.join(a.dest, name)
        if os.path.exists(path) and sha256(path) == digest:
            print(f"ok (cached)  {name}")
            continue
        print(f"downloading  {name} ...", flush=True)
        urllib.request.urlretrieve(url, path)
        got = sha256(path)
        if got != digest:
            bad.append(name)
            print(f"CHECKSUM MISMATCH  {name}: {got}")
        else:
            print(f"ok           {name}  ({os.path.getsize(path) / 1e6:.1f} MB)")
    pdir = os.path.join(os.path.dirname(os.path.abspath(a.dest)), "pmlb")
    os.makedirs(pdir, exist_ok=True)
    for name, digest in PMLB_FILES.items():
        path = os.path.join(pdir, name + ".tsv.gz")
        if os.path.exists(path) and sha256(path) == digest:
            print(f"ok (cached)  pmlb/{name}")
            continue
        print(f"downloading  pmlb/{name} ...", flush=True)
        urllib.request.urlretrieve(PMLB.format(name), path)
        if sha256(path) != digest:
            bad.append("pmlb/" + name); print(f"CHECKSUM MISMATCH  pmlb/{name}")
        else:
            print(f"ok           pmlb/{name}  ({os.path.getsize(path) / 1e6:.2f} MB)")
    if bad:
        sys.exit(f"Stopped: {len(bad)} file(s) failed verification: {bad}. "
                 "Upload harbour_data.zip instead (see the guide).")
    print(f"\nAll {len(FILES) + len(PMLB_FILES)} files verified ({a.dest} and {pdir})")


if __name__ == "__main__":
    main()
