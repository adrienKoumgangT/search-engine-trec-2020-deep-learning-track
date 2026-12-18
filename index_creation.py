from __future__ import annotations

import heapq
import time

import humanize
import os
import pickle
import psutil
from collections import Counter

from tqdm import tqdm

from configuration import COLLECTION_TOKENS_PKL, LEXICON_PKL, INV_PKL, INDEX_PKL, STATS_PKL, INDEX_MEMORY_CAPACITY, \
    POSTING_LISTS_DIR, DOC_TABLE_PKL, POSTING_LISTS_FILE

"""
The final index consists of:
• a lexicon storing, for each term, its document frequency, its collection frequency (total number
of occurrences), and the position (offset and length) of its posting list in the postings file;
• the posting lists, each holding the docids of the documents containing the term, in increasing
order, with the corresponding term frequencies;
• a document table mapping each docid to its pid and to its length;
• the collection statistics: number of documents 𝑁 and average document length |𝑑|avg.
"""
from dataclasses import dataclass


@dataclass
class LexiconEntry:
    term: str
    df: int = 0
    cf: int = 0
    position_offset:int=-1 # in bytes
    position_length:int=0 # in bytes


# ---------------------------------------------------------------------------
# Reporting helpers: one consistent format for everything the script prints
# ---------------------------------------------------------------------------
LOG_LABEL_WIDTH = 30  # width of the label column in log_stat


def log_section(title: str) -> None:
    """Prints a section header, e.g. '=== INDEXING ==='."""
    print(f"\n=== {title.upper()} ===")


def log_stat(label: str, value) -> None:
    """Prints one aligned 'label : value' line."""
    print(f"  {label:<{LOG_LABEL_WIDTH}}: {value}")


def fmt_size(num_bytes: int) -> str:
    """Bytes -> readable text, e.g. '2.22 MB'."""
    return humanize.naturalsize(num_bytes)


def fmt_duration(seconds: float) -> str:
    """Seconds -> readable text, e.g. '0h 03m 12.4s'."""
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours}h {minutes:02d}m {secs:04.1f}s"


def peak_memory_bytes() -> int:
    """Peak memory of this process in bytes (includes everything loaded in the process)."""
    try:
        import resource  # Linux / Colab: ru_maxrss is in kilobytes
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    except ImportError:  # Windows has no `resource` module: use psutil's peak working set
        mem = psutil.Process().memory_info()
        return getattr(mem, "peak_wset", mem.rss)



def create_index(passages ,memory_capacity:int = INDEX_MEMORY_CAPACITY,posting_lists_dir = POSTING_LISTS_DIR) :

    doc_table= {}

    collection_statistics={}
    total_doc_length=0

    current_size = 0

    posting_lists_count=0
    lexicon:dict[str,LexiconEntry]={}
    dictionary:dict[str,list]={}
    blocks={}  # block_path -> block_id

    term_postings_per_block={} # -> blockid:(term,posting) Keep track of the next term of the block, and it's posting list for that term of that block

    block_count=0
    start_time = time.time()
    total_postings = 0
    log_section("Indexing")
    log_stat("Passages to index", f"{len(passages):,}")
    log_stat("Block buffer limit", fmt_size(memory_capacity))


    for passage in tqdm(passages, desc='Indexing', total=len(passages)):
        docid, pid, tokens, length = passage
        # compute term frequencies in the document
        token_tf = Counter(tokens)
        total_doc_length+=length
        block_dir = posting_lists_dir / 'blocks'
        block_dir.mkdir(parents=True, exist_ok=True)

        for term,tf in token_tf.items():         # 'term' to be consistent with SPIMI in lectures


# Memory-limit is calculated as the total length of bits that the text would take on the file .
# For strings that would be len(str)

            if term not in dictionary.keys():
               dictionary[term]=[]
               current_size+=len(term)
               current_size+=1 # for '\t'

            posting_list_entry = (docid,tf)
            current_size+= 1 # for '\t'
            current_size+=len(str(docid))
            current_size+=len(str(tf))
            current_size+=1  # for ':'

            # current_size+=sys.getsizeof(posting_list_entry)
            update_term_to_lexicon(term,lexicon,tf)
            dictionary[term].append(posting_list_entry)
            total_postings += 1
            doc_table[docid]= (pid,length) # Should be the same as  document index

            if current_size>memory_capacity :
                block_count = write_block_to_disk(block_count, block_dir, blocks,
                                                                 dictionary)
                current_size=0
    if dictionary:
        write_block_to_disk(block_count, block_dir, blocks,dictionary) # Flush the remaining elements to a  block
    build_end = time.time()  # end of the block-building phase

    # MERGE step

# """
# The merge phase opens one iterator per block and performs a k-way
# merge on the sorted term streams: for each term, the posting lists from all blocks containing
# that term are concatenated to form the global posting list. Because documents within each block
# are processed in order and blocks cover disjoint document ranges, the concatenated posting
# lists are already in globally sorted docid order.
# """

    k= len(blocks)
    min_heap = []

    with open( posting_lists_dir / f'posting_list_{posting_lists_count}.tsv',mode='wb') as posting_lists_file:

        block_files ={}  # block_id -> (file)  ; to avoid opening the file repeatedly and save time

        open_block_files(block_files, blocks)

        for block_path,block_id in blocks.items():  # Initialise min-heap H with the first (term, blockid) from each block
            term,postings=read_next_block_line(block_id,block_files)
            term_postings_per_block[block_id] = (term, postings)
            heapq.heappush(min_heap,(term,block_id))

        merge_bar = tqdm(desc='Merging', unit=' terms')
        while min_heap:
            term,block_id = heapq.heappop(min_heap)
            postings  = term_postings_per_block[block_id][1]

            #The phase where all postings lists belonging to a term , is collected  from each block
            while min_heap and min_heap[0][0] == term:

                t, next_block_id = heapq.heappop(min_heap)

                 # If the term exists in blockid' , reading just the term's postings from the dict should be enough since
                # the terms were sorted when inserted to the block , and therefore the dict should contain the next one
                next_block_postings = term_postings_per_block[next_block_id][1] # to get the next (and minimum) term of the block
                postings.extend(next_block_postings)
                next_term, next_term_postings = read_next_block_line(next_block_id,block_files)
                if next_term is not None:
                    term_postings_per_block[next_block_id]=(next_term,next_term_postings)
                    heapq.heappush(min_heap,(next_term,next_block_id))

            new_term,new_postings = read_next_block_line(block_id, block_files)
            if new_term is not None:
                heapq.heappush(min_heap, (new_term, block_id))
                term_postings_per_block[block_id] = (new_term, new_postings)

            postings=sorted(postings,key=lambda x:x[0]) # sorting by docid ascending order
            write_posting_list_and_update_lexicon(term,postings,posting_lists_file,lexicon)
            merge_bar.update(1)




    merge_bar.close()
    merge_end = time.time()  # end of the merge phase
    collection_statistics['total_documents']=len(passages)
    collection_statistics['average_document_length']=total_doc_length/len(passages)

    close_block_files(block_files)

    end_time = time.time()
    log_section("Index summary")
    log_stat("Documents (N)", f"{collection_statistics['total_documents']:,}")
    log_stat("Average document length", f"{collection_statistics['average_document_length']:.2f}")
    log_stat("Total tokens", f"{total_doc_length:,}")
    log_stat("Total postings", f"{total_postings:,}")
    log_stat("Distinct terms (lexicon)", f"{len(lexicon):,}")
    log_stat("Intermediate blocks", len(blocks))
    log_stat("Time: build blocks", fmt_duration(build_end - start_time))
    log_stat("Time: merge blocks", fmt_duration(merge_end - build_end))
    log_stat("Time: total", fmt_duration(end_time - start_time))
    log_stat("Peak memory", fmt_size(peak_memory_bytes()))

    return lexicon,collection_statistics,doc_table


def open_block_files(block_files, blocks):
    for block_path,block_id in blocks.items():
        if  block_id not  in block_files:
            block_file = open(block_path, mode='r', encoding='utf-8')
            block_files[block_id] = block_file

def close_block_files(block_files):
    for _, file in block_files.items():
        file.close()
    block_files.clear()




def write_block_to_disk(block_count, block_dir, blocks, dictionary):
    block_path = block_dir / f'block_{block_count}.tsv'
    terms_sorted = sorted(dictionary.keys())
    write_block(dictionary, terms_sorted, block_path)
    tqdm.write(f"  [block {block_count:>3}] {len(terms_sorted):>9,} terms, {fmt_size(block_path.stat().st_size)}")
    blocks[block_path] = block_count
    block_count += 1
    dictionary.clear()
    return block_count


def update_term_to_lexicon(term:str,lexicon:dict[str,LexiconEntry],
    tf: int ):
    if term in lexicon.keys():
        lexicon[term].cf+=tf
        lexicon[term].df+=1
    else:
        lexicon[term]=LexiconEntry(term,1,tf)

def write_block(postings_stream: dict,terms_sorted, block_path) -> str:

    with open(block_path, mode="w", newline="\n", encoding="utf-8") as f:
        # writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        #
        for term in terms_sorted:
            postings = " ".join(f"{docid}:{tf}" for docid, tf in postings_stream[term])
            f.write(f'{term}\t{postings}\n')

    return block_path

def write_posting_list_and_update_lexicon(term: str,postings:list[tuple[int,int]], posting_list_file,lexicon:dict):

    offset = posting_list_file.tell()

    postings = " ".join(f"{docid}:{tf}" for docid, tf in postings)
    row = f'{term}\t{postings}\n'.encode()
    posting_list_file.write(row)
    length = posting_list_file.tell()-offset
    lexicon[term].position_offset=offset
    lexicon[term].position_length=length



def read_next_block_line(block_id,block_files:dict):
    """
    Reads the next term ,posting ,of the file
    :param block_id:
    :param block_files:
    :return:
    """
    # block_reader = csv.reader(block_files[block_id],delimiter="\t",
    #                                      quoting=csv.QUOTE_NONE, escapechar="\\")
    block_reader = block_files[block_id]
    # file = open(block_files[block_id])
    line  =  block_reader.readline()
    if not line:  # end of file
        return None, None
    row = line.split("\t",1)
    term = row[0]
    postings = []
    if len(row>1):
        for element in row[1].split(" "):
            docid, tf = element.split(":")
            postings.append((int(docid), int(tf)))
    return term, postings




def ensure_preprocessed() -> None:
    if not COLLECTION_TOKENS_PKL.exists():
        raise FileNotFoundError(f"Missing collections tokens: {COLLECTION_TOKENS_PKL}")


if __name__=='__main__':
    ensure_preprocessed()
    if not LEXICON_PKL.exists():

        # Quick load-back sanity check
        with open(COLLECTION_TOKENS_PKL, "rb") as f:
            collection_tokens = pickle.load(f)

        passages_collection = collection_tokens["passages"]
        log_section("Preprocessed collection")
        log_stat("Passages loaded", f"{len(passages_collection):,}")
        log_stat("Processing flags", collection_tokens.get("config"))
        print("  Sample passages:")
        for passage in passages_collection[:5]:
            docid, pid, tokens, length = passage
            print(f"    docid={docid} pid={pid} |d|={length} tokens={tokens[:10]}...")

        lexicon,collection_statistics,doc_table=create_index(passages_collection[:-1])

        with open(LEXICON_PKL, 'wb') as f:
            pickle.dump(lexicon, f)

        with open(STATS_PKL, 'wb') as f:
            pickle.dump(collection_statistics, f)

        with open(DOC_TABLE_PKL, 'wb') as f:
            pickle.dump(doc_table, f)

        # sizes are measured after the files are closed, so they are final
        log_section("Index files on disk")
        log_stat("Postings file", fmt_size(os.path.getsize(POSTING_LISTS_FILE)))
        log_stat("Lexicon", fmt_size(os.path.getsize(LEXICON_PKL)))
        log_stat("Document table", fmt_size(os.path.getsize(DOC_TABLE_PKL)))
        log_stat("Collection statistics", fmt_size(os.path.getsize(STATS_PKL)))
    else:
        log_section("Loading existing index")
        with open(LEXICON_PKL, "rb") as f:
            lex = pickle.load(f)
        log_stat("Lexicon", f"{len(lex):,} terms ({fmt_size(os.path.getsize(LEXICON_PKL))})")

        with open(DOC_TABLE_PKL, "rb") as f:
            inv = pickle.load(f)
        log_stat("Document table", f"{len(inv):,} documents ({fmt_size(os.path.getsize(DOC_TABLE_PKL))})")

        with open(STATS_PKL, "rb") as f:
            stats = pickle.load(f)
        log_stat("Documents (N)", f"{stats['total_documents']:,}")
        log_stat("Average document length", f"{stats['average_document_length']:.2f}")

    print()