"""Build a private copy of the native shortlist with one replaceable root call."""

import argparse
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
CHALLENGE = HERE.parents[1] / "projects/pp45/challenge"
PINS = {
    "student.cpp": "eb4ab6bfc684f8e7d171fa291448a037686965d13a530c76ae9f0381a6af7cfa",
    "encode.hpp": "cacafddf6743f36449125c9a0198410744425ac68aea33e526695eca2e638db0",
    "rules.hpp": "bdafa82ff92ad34807bdd25c95100d4ec595bf36185fd4a65740a63b0252214e",
    "posterior.cpp": "ad23c23025115e6d28ce29569b38929371566a0e8a55c0bd647bec4a0cec6542",
}
HEADER = "fedc80aaf85fe0cd5c6b87c0aae832b8987a714fedea45ad454937676fed7756"


def verified(path, pin):
    data = path.read_bytes()
    if sha256(data).hexdigest() != pin:
        raise ValueError("unexpected native source")
    return data


def bridge():
    files = {k: verified(CHALLENGE / k, pin) for k, pin in PINS.items()}
    source = files["student.cpp"].decode()
    # Keep the original stable sort, cache lifetime and rollout implementation.
    # Root receives only the public encoding and the already bound parameters.
    edits = {
        "void score_samples(": """int pp45_v7_samples(float (*root)(const float*,const float*),
                       int* selected, """,
        "values[i]=student(h,pool,n,*last,his,actions[i]);": """float x[D]{};
        encode(x,h,pool,n,*last,his,actions[i]);
        values[i]=root(x,params);
        if(!std::isfinite(values[i]))return -1;""",
        "for(int i:order)for": """std::copy(order.begin(),order.end(),selected);
    for(int i:order)for""",
        "wins[i*nw+j]=res.sign;\n    }": """wins[i*nw+j]=res.sign;
    }
    return count;""",
    }
    for original, replacement in edits.items():
        if source.count(original) != 1:
            raise ValueError("unexpected shortlist implementation")
        source = source.replace(original, replacement)
    return source


def build(include, output):
    verified(include / "chalkstub/positive_mlp.hpp", HEADER)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        wrapper = folder / "shortlist.cpp"
        wrapper.write_text(bridge())
        native, kernel = folder / "native.o", folder / "root.o"
        common = ["clang++", "-O3", "-fPIC", "-c"]
        subprocess.run(
            [*common, "-std=c++17", "-ffp-contract=fast", "-I", CHALLENGE, wrapper, "-o", native],
            check=True,
        )
        subprocess.run(
            [
                *common,
                "-std=c++20",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-I",
                include,
                HERE / "v7_score.cpp",
                "-o",
                kernel,
            ],
            check=True,
        )
        subprocess.run(["clang++", "-shared", native, kernel, "-o", output], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("include", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.include, args.output)
