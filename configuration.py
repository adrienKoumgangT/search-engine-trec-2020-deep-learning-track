from pathlib import Path


# --- Configuration ---

WORK = Path.cwd() / 'work'
WORK.mkdir(exist_ok=True)

DATA_DIR = WORK / 'data'
DATA_DIR.mkdir(exist_ok=True)

COLLECTION_TGZ = DATA_DIR / 'collection.tar.gz'
COLLECTION_TSV = DATA_DIR / 'collection.tsv'
PID_MAP_FILE   = DATA_DIR / 'pid_to_docid.npy'

COLLECTION_TOKENS_PKL = DATA_DIR / "collection_tokens.pkl"

LEXICON_PKL = DATA_DIR / 'lexicon.pkl'
INV_PKL = DATA_DIR / 'inv.pkl'
INDEX_PKL = DATA_DIR / 'index.pkl'
STATS_PKL = DATA_DIR / 'stats.pkl'
DOC_TABLE_PKL = DATA_DIR / 'doc_table.pkl'
POSTING_LISTS_DIR = DATA_DIR / 'posting_lists'
POSTING_LISTS_DIR.mkdir(exist_ok=True)
POSTING_LISTS_FILE = POSTING_LISTS_DIR / 'posting_list_0.tsv'


TEST_DIRECTORY = WORK / 'test'
TEST_DIRECTORY.mkdir(exist_ok=True)
TOY_COLLECTION_TSV = TEST_DIRECTORY / 'toy_collection.tsv'

TEST_LEXICON_PKL = TEST_DIRECTORY / 'lexicon.pkl'
TEST_STATS_PKL = TEST_DIRECTORY / 'stats.pkl'
TEST_DOC_TABLE_PKL = TEST_DIRECTORY / 'doc_table.pkl'
TEST_POSTING_LISTS_DIR = TEST_DIRECTORY / 'posting_lists'
TEST_POSTING_LISTS_DIR.mkdir(exist_ok=True)
TEST_POSTING_LISTS_FILE = TEST_POSTING_LISTS_DIR / 'posting_list_0.tsv'

INDEX_MEMORY_CAPACITY=200 << 20   # 600 MB

