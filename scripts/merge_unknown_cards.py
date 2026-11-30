"""CLI tool to promote runtime-captured unknown_cards.json entries into data/cards/cards_cn.json."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.platform import configure_utf8_stdio
from src.vision.unknown_card_recorder import UnknownCardRecorder

configure_utf8_stdio()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge captured unknown cards into cards_cn.json")
    parser.add_argument("--unknown-path", type=Path, default=None, help="Path to unknown_cards.json")
    parser.add_argument(
        "--catalog-path",
        type=Path,
        default=ROOT_DIR / "data" / "cards" / "cards_cn.json",
        help="Path to cards_cn.json",
    )
    parser.add_argument("--min-seen", type=int, default=1, help="Minimum sightings before promotion")
    parser.add_argument("--dry-run", action="store_true", help="List pending entries without editing files")
    args = parser.parse_args(argv)

    recorder = UnknownCardRecorder(args.unknown_path)
    pending = recorder.list_pending(min_seen=args.min_seen)
    print(f"[INFO] 未知卡文件: {recorder.path}")
    print(f"[INFO] 待合并条目 (seen >= {args.min_seen}): {len(pending)}")
    for item in pending:
        print(
            f"  - {item['name_zh']} | {item['inferred_race']} T{item['inferred_tier']} "
            f"| seen={item['seen_count']}"
        )

    if args.dry_run:
        return 0

    merged = recorder.merge_into_catalog(args.catalog_path, min_seen=args.min_seen)
    print(f"[OK] 已合并 {merged} 张新卡到 {args.catalog_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
