"""Build the README benchmark table from results/*.json."""
import json
from pathlib import Path

RESULTS = Path("results")
FILES = [
    "resnet18_subset",
    "resnet18_full",
    "zeroshot_qwen35_2b",
    "zeroshot_medgemma15_4b",
    "hemareport_novision",
    "hemareport",
    "hemareport_merged16",
]
DEPLOYED = "hemareport_merged16"


def find_agreement(data):
    for key, value in data.items():
        if "agree" in key.lower() and isinstance(value, (int, float)):
            return value
    for value in data.values():
        if isinstance(value, dict):
            found = find_agreement(value)
            if found is not None:
                return found
    return None


def num(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def pair(en, fr, fmt):
    if en is None and fr is None:
        return "-"
    return f"{fmt(en)} / {fmt(fr)}"


def main():
    lines = [
        "| Model | Params | Accuracy EN | Accuracy FR | Unknown EN / FR | Report consistency EN / FR | EN/FR agreement |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in FILES:
        path = RESULTS / f"{name}.json"
        if not path.exists():
            print("missing:", path)
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        en, fr = data.get("en"), data.get("fr")
        title = data.get("model", name)
        if name == DEPLOYED:
            title = f"**{title}** (deployed)"
        if name.startswith("resnet"):  # image-only classifier: no text output
            acc_en, acc_fr = (en or data).get("accuracy"), None
            unknown = cons = "-"
        else:
            acc_en = (en or {}).get("accuracy")
            acc_fr = (fr or {}).get("accuracy")
            pct = lambda v: "-" if v is None else f"{v * 100:.1f}%"
            unknown = pair((en or {}).get("unknown_rate"), (fr or {}).get("unknown_rate"), pct)
            cons = pair((en or {}).get("report_consistency"), (fr or {}).get("report_consistency"),
                        lambda v: num(v, 2))
        lines.append(
            f"| {title} | {data.get('params', '-')} | {num(acc_en)} | {num(acc_fr)} | {unknown} | {cons} | "
            f"{num(find_agreement(data))} |"
        )
    lines.append("")
    lines.append("Image classifiers (ResNet-18) output no text: their accuracy is shown in the EN column.")
    text = "\n".join(lines)
    (RESULTS / "benchmark_table.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
