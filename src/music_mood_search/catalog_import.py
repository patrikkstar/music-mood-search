"""Импорт Song Describer в каталог из локальных файлов.

Запуск из корня проекта:
    python -m music_mood_search.catalog_import --help
"""

import argparse
import asyncio
import json
from pathlib import Path

from music_mood_search.db import close_db_pool, create_db_pool
from music_mood_search.services.catalog import import_song_describer
from music_mood_search.song_describer import load_song_describer


def main() -> None:
    parser = argparse.ArgumentParser(description="Import local Song Describer metadata")
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--tags", type=Path, required=True)
    parser.add_argument(
        "--tag-groups", type=Path, default=Path("training/tag_groups.json")
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate files without accessing the DB"
    )
    args = parser.parse_args()
    try:
        dataset = load_song_describer(args.captions, args.tags, args.tag_groups)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"Invalid dataset: {exc}\n")

    if not args.dry_run:

        async def run():
            pool = await create_db_pool()
            try:
                await import_song_describer(pool, dataset)
            finally:
                await close_db_pool(pool)

        asyncio.run(run())
    print(
        json.dumps(
            {
                "dry_run": args.dry_run,
                "tracks": len(dataset.tracks),
                "descriptions": dataset.caption_count,
                "source_version": dataset.version,
            }
        )
    )


if __name__ == "__main__":
    main()
