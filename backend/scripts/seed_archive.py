"""Import reviewed records and optionally build dense vectors."""
import argparse
import asyncio
from config import settings
from db.database import Archive, load_records
from services.embeddings import model_signature
from services.retrieval import ensure_archive_vectors


async def run(path, embed=False):
    archive = Archive(settings.ARCHIVE_PATH)
    count = archive.import_records(load_records(path))
    print(f'Imported {count} reviewed assertions into {settings.ARCHIVE_PATH}')
    if embed:
        if settings.EMBEDDING_PROVIDER == 'none':
            raise SystemExit('Set EMBEDDING_PROVIDER=gemini or local before indexing.')
        updated, warning = await ensure_archive_vectors(archive)
        if warning:
            raise SystemExit(warning)
        print(f'Indexed {updated} vectors using {model_signature()}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', nargs='?', default=str(settings.ARCHIVE_SEED))
    parser.add_argument('--embed', action='store_true')
    args = parser.parse_args()
    asyncio.run(run(args.path, args.embed))
