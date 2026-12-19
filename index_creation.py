from __future__ import annotations

import heapq
import time

import humanize
import os
import pickle
import psutil
from collections import Counter
from pathlib import Path
from tqdm import tqdm

from configuration import COLLECTION_TOKENS_PKL, LEXICON_PKL, STATS_PKL, INDEX_MEMORY_CAPACITY, \
    POSTING_LISTS_DIR, DOC_TABLE_PKL, POSTING_LISTS_FILE, TEST_POSTING_LISTS_FILE, COLLECTION_TSV, TOY_COLLECTION_TSV, \
    TEST_POSTING_LISTS_DIR
from document_processing import iter_collection, process_text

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



def create_index(tsv_path: Path = COLLECTION_TSV ,
                                use_stopwords: bool = True,
                                use_stemming: bool = True,
                                max_lines: int | None = None,
                                memory_capacity:int = INDEX_MEMORY_CAPACITY,posting_lists_dir = POSTING_LISTS_DIR,
                                posting_lists_path:str|None|Path=None,
                 ) :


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
    log_stat("Block buffer limit", fmt_size(memory_capacity))
    # We need an approximate total for tqdm. 8,841,823 is the MS MARCO v1
    # collection passage count; if you use max_lines, clamp it.
    total_passages = 8_841_823
    if max_lines is not None:
        total_passages = min(total_passages, max_lines)



    log_stat("Passages to index", f"{total_passages}")

    lengths_sum = 0
    lengths_min: int | None = None
    lengths_max = 0

    with tqdm(total=total_passages, desc="Indexing") as bar:
        for docid, pid, tokens, length in iter_collection(
                tsv_path,
                use_stopwords=use_stopwords,
                use_stemming=use_stemming,
                max_lines=max_lines,
                report=False,  # tqdm is the progress reporter here
        ):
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
                    block_count = write_block_to_disk(block_count, block_dir, blocks,dictionary)
                    current_size=0
            bar.update(1)
        if dictionary:
            write_block_to_disk(block_count, block_dir, blocks,dictionary) # Flush the remaining elements to a  block
        build_end = time.time()  # end of the block-building phase
        lengths_sum += length
        lengths_min = length if lengths_min is None else min(lengths_min, length)
        lengths_max = max(lengths_max, length)
        bar.update(1)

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
    posting_lists_path = posting_lists_path if posting_lists_path is not None else posting_lists_dir / f'posting_list_{posting_lists_count}.tsv'
    with open( posting_lists_path,mode='wb') as posting_lists_file:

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

            #The phase where all posting lists belonging to a term , is collected  from each block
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
    collection_statistics['total_documents']=total_passages
    collection_statistics['average_document_length']=total_doc_length/total_passages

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
        lexicon[term]=LexiconEntry(1,tf)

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

    term_postings = " ".join(f"{docid}:{tf}" for docid, tf in postings)
    row = f'{term}\t{term_postings}\n'.encode()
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
    block_reader = block_files[block_id]
    line  =  block_reader.readline()
    return extract_term_postings_by_line(line)


def extract_term_postings_by_line(line):
    if not line:  # end of file
        return None, None
    row = line.split("\t", 1)
    if len(row) > 1:
        term = row[0]
        postings = []
        for element in row[1].split(" "):
            docid, tf = element.split(":")
            postings.append((int(docid), int(tf)))
    return term, postings



def read_posting_list_of_term(path,term_searching:str):
    """ Used in query-time to search the posting list of a specific term of the query"""
    with open(path,mode="rb",encoding='utf-8') as posting_file:
        if term_searching :
            lexicon={}
            with open(LEXICON_PKL, "rb") as f:
                lexicon: dict[str, LexiconEntry] = pickle.load(f)
            if term_searching not in lexicon:
                return None,None
            po = lexicon[term_searching].position_offset
            pl = lexicon[term_searching].position_length
            posting_file.seek(po)
            line = posting_file.read(pl).decode(encoding="utf-8")
            return extract_term_postings_by_line(line)[1]



def read_posting_list_file(path):
    """ Used in regression test to validate the posting list values of the toy collection"""
    posting_per_term = {}
    with open(path, mode="r", encoding='utf-8') as posting_file:
        for line in posting_file:
            term, postings = extract_term_postings_by_line(line)
            posting_per_term[term] = postings
    return posting_per_term




def compare_posting_list_files(first_path,second_path):
    first_posting_per_term = read_posting_list_file(first_path)
    second_posting_per_term = read_posting_list_file(second_path)

    for term1,term2 in zip(first_posting_per_term,second_posting_per_term):
        assert term1==term2
        for (docid1,tf1),(docid2,tf2) in zip(first_posting_per_term[term1],second_posting_per_term[term2]):
            assert docid1==docid2
            assert tf1==tf2
    print("THE POSTING FILES ARE IDENTICAL")



def test_posting_lists_values():
    ground_truth_posting_lists: dict[str, list[tuple[int, int]]] = {
        'america': [(0, 1)],
        'categori': [(4, 1)],
        'deep': [(4, 1)],
        'footbal': [(1, 2)],
        'form': [(1, 1)],
        'galician': [(3, 1)],
        'general': [(1, 1)],
        'languag': [(2, 1), (3, 1), (4, 1)],
        'larg': [(4, 1)],
        'learn': [(2, 1), (4, 1)],
        'llms': [(4, 1)],
        'mean': [(1, 1)],
        'minor': [(3, 1)],
        'model': [(4, 2)],
        'occitan': [(3, 1)],
        'state': [(0, 1)],
        'teach': [(2, 1)],
        'u': [(0, 1)],
        'unit': [(0, 1)],
        'word': [(1, 1)],
    }
    posting_per_term = read_posting_list_file(TEST_POSTING_LISTS_FILE)
    assert list(posting_per_term) == sorted(posting_per_term), "Terms are not written in sorted order"

    for term,ground_term in zip(posting_per_term,ground_truth_posting_lists): # To also keep track of the order
        assert term==ground_term , f"Term {term} of posting_per_term does not match Term {ground_term} of ground_truth_posting_lists"
        for (doc_id,tf),(doc_id_ground_truth,tf_ground_truth) in zip(posting_per_term[term],ground_truth_posting_lists[term]):
            assert doc_id == doc_id_ground_truth
            assert tf == tf_ground_truth
    assert_elements_present(posting_per_term,ground_truth_posting_lists)
    print("Posting lists do not have any extra terms not present in ground_truth_posting_lists")
    assert_elements_present(ground_truth_posting_lists,posting_per_term)
    print("No term present in ground_truth_posting_lists is missing from the Posting lists")

    print("Posting Lists passed")





def test_doc_table_values(doc_table):
    assert isinstance(doc_table, dict)
    ground_truth_doc_table: dict[int, tuple[str, int]] = {
        0: (0, 4),
        1: (1, 6),
        2: (2, 3),
        3: (3, 4),
        4: (4, 8),
    }
    # doc_table[docid] = (pid, length)  # Should be the same as  document index

    for doc_id in doc_table:
        assert doc_id in ground_truth_doc_table,f"DocId{doc_id} wrongly added to the doc_table"
        assert doc_table[doc_id][0]==ground_truth_doc_table[doc_id][0],"pid do not match"
        assert doc_table[doc_id][1] == ground_truth_doc_table[doc_id][1], "length of  do not match"
    assert_elements_present(doc_table,ground_truth_doc_table)
    print("Document table test passed")

def test_lexicon_values(lexicon):
    assert isinstance(lexicon, dict), " THE Datatype of lexicon does not match"
    ground_truth_lexicon: dict[str, LexiconEntry] = {
        'america': LexiconEntry(df=1, cf=1, position_offset=0),
        'categori': LexiconEntry(df=1, cf=1, position_offset=12),
        'deep': LexiconEntry(df=1, cf=1, position_offset=25),
        'footbal': LexiconEntry(df=1, cf=2, position_offset=34),
        'form': LexiconEntry(df=1, cf=1, position_offset=46),
        'galician': LexiconEntry(df=1, cf=1, position_offset=55),
        'general': LexiconEntry(df=1, cf=1, position_offset=68),
        'languag': LexiconEntry(df=3, cf=3, position_offset=80),
        'larg': LexiconEntry(df=1, cf=1, position_offset=100),
        'learn': LexiconEntry(df=2, cf=2, position_offset=109),
        'llms': LexiconEntry(df=1, cf=1, position_offset=123),
        'mean': LexiconEntry(df=1, cf=1, position_offset=132),
        'minor': LexiconEntry(df=1, cf=1, position_offset=141),
        'model': LexiconEntry(df=1, cf=2, position_offset=151),
        'occitan': LexiconEntry(df=1, cf=1, position_offset=161),
        'state': LexiconEntry(df=1, cf=1, position_offset=173),
        'teach': LexiconEntry(df=1, cf=1, position_offset=183),
        'u': LexiconEntry(df=1, cf=1, position_offset=193),
        'unit': LexiconEntry(df=1, cf=1, position_offset=199),
        'word': LexiconEntry(df=1, cf=1, position_offset=208),
    }

    for term in lexicon :
        assert term in ground_truth_lexicon , f"Term {term} is wrongly added to the lexicon"
        assert lexicon[term].df == ground_truth_lexicon[term].df, f"Df={lexicon[term].df} of {term} does not match the ground truth df={ground_truth_lexicon[term].df}"
        assert lexicon[term].cf == ground_truth_lexicon[term].cf, f"Cf={lexicon[term].cf} of {term} does not match the ground truth cf={ground_truth_lexicon[term].cf}"
        assert lexicon[term].position_offset == ground_truth_lexicon[term].position_offset, f"position_offset={lexicon[term].position_offset} of {term} does not match the ground truth position_offset={ground_truth_lexicon[term].position_offset}"
    assert_elements_present(lexicon,ground_truth_lexicon)
    print("Lexicon does not have any extra terms not present in ground_truth_lexicon")
    assert_elements_present(ground_truth_lexicon,lexicon)
    print("No term present in ground_truth_lexicon is missing from the lexicon")
    print("Lexicon test passed")





def pre_process_toy_collection():
    text = []
    with open(TOY_COLLECTION_TSV , mode="r") as file:
        for i,line in enumerate(file):
            text.append([i,process_text(line)[1:]])
    print(text)



def assert_elements_present(ls1,ls2):
    for e in ls1:
        assert e in ls2 , f"Element{e} is not present "

def test_index_creation(toy_collection=TOY_COLLECTION_TSV):
    lexicon,collection_statistics,doc_table=create_index(
        toy_collection,
        posting_lists_dir=TEST_POSTING_LISTS_DIR,
    )
    test_lexicon_values(lexicon)
    test_doc_table_values(doc_table)
    test_posting_lists_values()
    print("INDEX Construction TEST PASSED SUCCESSFULLY")

def test_merging_of_index(toy_collection=TOY_COLLECTION_TSV):
    """To test this  • merging: the final index built with a buffer so small that it forces several intermediate runs must
be identical to the one built with a single run
"""
    big_memory_capacity=3000<<20  #     3.1 GB  big buffer to create the index by a single block
    small_memory_capacity = 2<<3    # 16 Bytes  small buffer
    big_lexicon,collection_statistics,big_doc_table =create_index(toy_collection,memory_capacity=big_memory_capacity,posting_lists_path=TEST_POSTING_LISTS_DIR/'posting_lists_big.tsv')
    small_lexicon,collection_statistics,small_doc_table =create_index(toy_collection,memory_capacity=small_memory_capacity,posting_lists_path=TEST_POSTING_LISTS_DIR/'posting_lists_small.tsv')
    assert big_doc_table==small_doc_table , "The document tables do not match"
    import filecmp
    are_identical = filecmp.cmp(TEST_POSTING_LISTS_DIR/'posting_lists_big.tsv', TEST_POSTING_LISTS_DIR/'posting_lists_small.tsv', shallow=False)
    assert are_identical, "The posting lists file generated with small buffer is different from the posting lists file generated by a single run"
    print("INDEX Merge TEST PASSED SUCCESSFULLY")







# if __name__ == '__main__':
#     test_index_creation()
#     test_merging_of_index()


if __name__=='__main__':

    if not LEXICON_PKL.exists():


        lexicon,collection_statistics,doc_table=create_index()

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


