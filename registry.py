import argparse
from datetime import date
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
GUIDE = "docs/研究方向.md"


def read(path):
    return path.read_text(encoding="utf-8-sig")


def render(root, draft=None):
    source = read(root / "docs/方向源.md")
    topics = dict(re.findall(r"^### (R\d+) (.+)$", source, re.M))
    records = {}
    for path in sorted((root / "archives").glob("*.json")):
        records[path.stem] = json.loads(read(path))
    new = None
    if draft is not None:
        number = max([int(k) for k in records] + [0]) + 1
        key = f"{number:06d}"
        new = root / "archives" / (key + ".json")
        records[key] = draft
    latest = {}
    history = []
    for key, row in records.items():
        if not re.fullmatch(r"\d{6}", key):
            raise ValueError(key)
        for field in "direction date status question result conclusion next evidence".split():
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(field)
        date.fromisoformat(row["date"])
        topic = row["direction"]
        evidence = (root / row["evidence"]).resolve()
        evidence.relative_to(root / "experiments")
        if topic not in topics or not evidence.is_file():
            raise ValueError("请检查方向编号与实验报告路径")
        latest[topic] = (key, row)
        history.append(f"### {topic} · {row['date']} · [档案 {key}](../archives/{key}.json) · [报告](<../{row['evidence']}>)\n\n"
                       f"{row['question']}\n\n{row['result']}\n\n**{row['status']}** {row['conclusion']}\n\n下一步考虑 {row['next']}")
    table = ["| 编号 | 优先级与方向 | 最近归档 | 状态 | 下一步 |", "|---|---|---|---|---|"]
    for topic, name in topics.items():
        key, r = latest.get(topic, ("", {}))
        cells = [topic, name, r.get("date", "—"), r.get("status", "待研究"), r.get("next", "见下方设计")]
        table.append("| " + " | ".join(c.replace("|", "&#124;").replace("\n", " ") for c in cells) + " |")
    body = source.replace("<!-- INDEX -->", "\n".join(table))
    return body + "\n## 归档历史（按归档顺序倒排）\n\n" + ("\n\n".join(reversed(history)) or "暂无归档。") + "\n", new


def run(root, action, draft=None):
    guide = root / GUIDE
    body, new = render(root, draft)
    if action == "check":
        if read(guide) != body:
            raise SystemExit("研究指引过期，请运行 python registry.py build")
        return
    if new:
        new.parent.mkdir(exist_ok=True)
        with new.open("x", encoding="utf-8") as f:
            json.dump(draft, f, ensure_ascii=False, indent=2)
            f.write("\n")
    guide.write_text(body, encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    actions = cli.add_subparsers(dest="action", required=True)
    for name in ("check", "build", "archive"):
        sub = actions.add_parser(name)
        if name == "archive":
            sub.add_argument("file", type=Path)
    args = cli.parse_args()
    run(ROOT, args.action, json.loads(read(args.file)) if args.action == "archive" else None)
