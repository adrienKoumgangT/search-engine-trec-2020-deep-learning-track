from __future__ import annotations

import heapq
import sys
import time
from itertools import islice

import humanize
import numpy as np
import os
import pickle
from collections import Counter

from tqdm import tqdm
from pathlib import  Path
import csv

from configuration import COLLECTION_TOKENS_PKL, LEXICON_PKL, INV_PKL, INDEX_PKL, STATS_PKL, INDEX_MEMORY_CAPACITY, \
    POSTING_LISTS_DIR, DOC_TABLE_PKL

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


def create_index(passages ,memory_capacity:int|None = INDEX_MEMORY_CAPACITY,posting_lists_dir = POSTING_LISTS_DIR) -> None:

    doc_table= {}

    collection_statistics={}
    total_doc_length=0

    current_size = 0

    posting_lists_count=0
    lexicon:dict[str,LexiconEntry]={}
    dictionary:dict[str,list]={}
    blocks=[]  # Use index=block_count as blockid

    term_postings_per_block={} # -> blockid:(term,posting) Keep track of the next term of the block and it's posting list for that term of that block

    block_count=0

    current_chunk=0
    pos=0
    #  passages: list[tuple[int, int, list[str], int]] = [] passages.append((docid, pid, tokens, length))

    start_time = time.time()


    for passage in tqdm(passages, desc='Indexing', total=len(passages)):
        docid, pid, tokens, length = passage
        # compute term frequencies in the document
        token_tf = Counter(tokens)
        total_doc_length+=length
        block_dir = posting_lists_dir / 'blocks'
        block_dir.mkdir(parents=True, exist_ok=True)

        for term,tf in token_tf.items():         # 'term' to be consistent with SPIMI in lectures

            if term not in dictionary.keys():
               dictionary[term]=[]
               current_size+=sys.getsizeof(term)

            posting_list_entry = (docid,tf)
            current_size+=sys.getsizeof(posting_list_entry)
            update_term_to_lexicon(term,lexicon,tf)
            dictionary[term].append(posting_list_entry)
            # current_chunk = get_size(dictionary)
            doc_table[docid]= (pid,length) # Should be the same as  document index
            # print(f"Size of block {block_count} is {current_size}")

            if current_size>memory_capacity :
                print(f"Size {current_size} exceeds {memory_capacity} , writting block {block_count}")
                block_count, current_size = writte_block_to_disk(block_count, block_dir, blocks, current_size,
                                                                 dictionary)
    if dictionary:
        writte_block_to_disk(block_count, block_dir, blocks, current_size,
                                                         dictionary) # Flush the remaining elements to a  block

    # MERGE step

    k= len(blocks)
    min_heap = []

    with open( posting_lists_dir / f'posting_list_{posting_lists_count}.tsv',mode='wb') as posting_lists_file:

        block_files ={}  # block_path -> (file)  ; to avoid opening the file repeatedly and save time

        open_block_files(block_files, blocks)

        for block_path in blocks:  # Initialise min-heap H with the first (term, blockid) from each block
            term,postings=read_next_block_line(block_path,block_files)
            term_postings_per_block[block_path] = (term, postings)
            heapq.heappush(min_heap,(term,block_path))

        while min_heap:
            term,block_path = heapq.heappop(min_heap)
            postings  = term_postings_per_block[block_path][1]

            while min_heap and min_heap[0][0] == term:

                t, next_block_path = heapq.heappop(min_heap)

                 # If the term exists in blockid' , reading just the term's postings from the dict should be enough since
                # the terms were sorted when inserted to the block , and therefore the dict should contain the next one
                next_block_postings = term_postings_per_block[next_block_path][1] # to get the next (and minimum) term of the block
                postings.extend(next_block_postings)
                next_term, next_term_postings = read_next_block_line(next_block_path,block_files)
                if next_term is not None:
                    term_postings_per_block[next_block_path]=(next_term,next_term_postings)
                    heapq.heappush(min_heap,(next_term,next_block_path))

            new_term,new_postings = read_next_block_line(block_path, block_files)
            if new_term is not None:
                heapq.heappush(min_heap, (new_term, block_path))
                term_postings_per_block[block_path] = (new_term, new_postings)

            postings=sorted(postings,key=lambda x:x[0])
            write_posting_list_and_update_lexicon(term,postings,posting_lists_file,lexicon)


    collection_statistics['total_documents']=len(passages)
    collection_statistics['average_document_length']=total_doc_length/len(passages)

    close_block_files(block_files,blocks)

    end_time = time.time()
    print(f"CREATING THE INDEX TOOK {end_time-start_time} seconds ")

    return lexicon,collection_statistics,doc_table


def open_block_files(block_files, blocks):
    for block_path in blocks:
        if not block_files[block_path]:
            block_file = open(block_path, mode='r', encoding='utf-8')
            block_files[block_path] = block_file

def close_block_files(block_files, blocks):
    for _, file in block_files.items():
        file.close()
    block_files.clear()




def writte_block_to_disk(block_count, block_dir, blocks, current_size, dictionary):
    block_path = block_dir / f'block_{block_count}.tsv'
    terms_sorted = sorted(dictionary.keys())
    write_block(dictionary, terms_sorted, block_path)
    block_count += 1
    blocks.append(block_path)
    dictionary.clear()
    current_size = 0
    return block_count, current_size


def update_term_to_lexicon(term:str,lexicon:dict[str,LexiconEntry],
    tf: int ):
    if term in lexicon.keys():
        lexicon[term].cf+=tf
        lexicon[term].df+=1
    else:
        lexicon[term]=LexiconEntry(term,1,tf)

def write_block(postings_stream: dict,terms_sorted, block_path) -> str:

    with open(block_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")

        for term in terms_sorted:
            postings = " ".join(f"{docid}:{tf}" for docid, tf in postings_stream[term])
            writer.writerow([term, postings])

    return block_path

def write_posting_list_and_update_lexicon(term: str,postings:list[tuple[int,int]], posting_list_file,lexicon:dir):

    offset = posting_list_file.tell()

    postings = " ".join(f"{docid}:{tf}" for docid, tf in postings)
    row = f'{term}\t{postings}\n'.encode()
    posting_list_file.write(row)
    length = posting_list_file.tell()-offset
    lexicon[term].position_offset=offset
    lexicon[term].position_length=length

def read_next_block_line(block_path:str,block_files:dir):
    """
    Reads the next term ,posting ,of the file
    :param block_path:
    :param block_files:
    :return:
    """
    # file= open(block_path)
    # file.readline()
    block_reader = csv.reader(block_files[block_path])
    row = next(block_reader, None)
    if row is None:
        return None,None
    term = row[0]
    postings = []
    for element in row[1].split(" "):
        docid, tf = element.split(":")
        postings.append((int(docid), int(tf)))
    return term, postings

def read_next_block_line(block_path:str,block_files:dir):
    """
    Reads the next term ,posting ,of the file
    :param block_path:
    :param block_files:
    :return:
    """
    block_reader = csv.reader(block_files[block_path])

    row = next(block_reader, None)
    if row is None:
        return None,None
    term = row[0]
    postings = []
    for element in row[1].split(" "):
        docid, tf = element.split(":")
        postings.append((int(docid), int(tf)))
    return term, postings

def read_term_postings_from_block(block_path,term:str,block_files:dict):
    """
    Searches for the term line by line until it finds it and then returns it's posting ,
    so it consumes the files (after ,you need to re-seek the file into position 0)
    :param block_path:
    :param term:
    :param block_files:
    :return:
    """

    block_reader = csv.reader(block_files[block_path])
    row = next(block_reader, None)
    _term = row[0]
    while term != _term :
        if row is None:
            return None
        _term = row[0]
        row = next(block_reader, None)

    postings = []
    for element in row[1].split():
        docid, tf = element.split(":")
        postings.append((int(docid), int(tf)))
    return  postings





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
        print(f"Passages collection: {len(passages_collection)}")
        print(f"Some passages:")
        for passage in passages_collection[:5]:
            docid, pid, tokens, length = passage
            print(f"Sample: docid={docid} pid={pid} |d|={length} tokens={tokens[:10]}...")

        print()
        print(f"Indexing {len(passages_collection)} passages")
        lexicon,collection_statistics,doc_table=create_index(passages_collection)

        with open(LEXICON_PKL, 'wb') as f:
            pickle.dump(lexicon, f)

            print()
            print(f'The lexicon requires {humanize.naturalsize(os.path.getsize(LEXICON_PKL))}')

        with open(STATS_PKL, 'wb') as f:
            pickle.dump(collection_statistics, f)

            print()
            print(f'The collection_statistics requires {humanize.naturalsize(os.path.getsize(STATS_PKL))}')

        with open(DOC_TABLE_PKL, 'wb') as f:
            pickle.dump(doc_table, f)
            print()
            print(f'The Document Table requires {humanize.naturalsize(os.path.getsize(DOC_TABLE_PKL))}')

            print(f"The posting files require {humanize.naturalsize(os.path.getsize(POSTING_LISTS_DIR))} ")
    else:
        print(f"Loading lexicon from {LEXICON_PKL}")
        with open(LEXICON_PKL, "rb") as f:
            lex = pickle.load(f)

        print()
        print(f"Loading document table from {DOC_TABLE_PKL}")
        with open(DOC_TABLE_PKL, "rb") as f:
            inv = pickle.load(f)

        print()
        print(f"Loading collection statistics from {STATS_PKL}")
        with open(STATS_PKL, "rb") as f:
            stats = pickle.load(f)

    print()
    for l in list(islice(lex.items(), 10)):
        print(l)


























