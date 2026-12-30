import os
import random
import re
import sys

DAMPING = 0.85
SAMPLES = 11000

# ..
def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python pagerank.py corpus")
    corpus = crawl(sys.argv[1])
    ranks = sample_pagerank(corpus, DAMPING, SAMPLES)
    print(f"PageRank Results from Sampling (n = {SAMPLES})")
    for page, score in sorted(ranks.items(), key= lambda item : item[1], reverse=True):
        print(f"  {page}: {ranks[page]:.4f}")
    ranks = iterate_pagerank(corpus, DAMPING)
    print(f"PageRank Results from Iteration")
    for page, score in sorted(ranks.items(), key= lambda item : item[1], reverse=True):
        print(f"  {page}: {ranks[page]:.4f}")


def crawl(directory):
    pages = dict()

    # Extract all links from HTML files
    for filename in os.listdir(directory):
        if not filename.endswith(".html"):
            continue
        with open(os.path.join(directory, filename)) as f:
            contents = f.read()
            links = re.findall(r"<a\s+(?:[^>]*?)href=\"([^\"]*)\"", contents)
            pages[filename] = set(links) - {filename}

    # Only include links to other pages in the corpus only
    for filename in pages:
        pages[filename] = set(
            link for link in pages[filename]
            if link in pages
        )

    return pages


def transition_model(corpus, page, damping_factor):
    d = damping_factor
    n = len(corpus)
    prob_dist = {key: float((1-d)/n) for key in corpus}
    
    links = corpus[page]
    if links:
        for link in links:
            prob_dist[link] += float(d/len(links))
    else:
        for p in corpus:
            prob_dist[p] += float(d/n)
    
    return [ val for val in prob_dist.values()]



def sample_pagerank(corpus, damping_factor, n):
    ranks = {key:0 for key in corpus}

    page = random.choice(list(corpus.keys()))

    pages = list(corpus.keys())

    for _ in range(n):
        prob = transition_model(corpus, page,damping_factor)
        page = random.choices(pages, weights=prob, k=1)[0]
        ranks[page] += 1
    
    for key in ranks.keys():
        ranks[key] /= n
    
    return ranks
    


def iterate_pagerank(corpus, damping_factor):
    n = len(corpus)
    d = damping_factor
    ranks = {key: float(1/n) for key in corpus}

    diff= float('inf')

    while(diff>0.001):
        temp_ranks = ranks.copy()
        diff = 0
        for page in corpus:
            newp = 0
            newp += (1-d)/n 
            plink = 0
            con = False
            for possible_src in corpus:
                if page in corpus[possible_src]:
                    plink += ranks[possible_src] / len(corpus[possible_src])
                    con = True
            if(not con):
                for link in corpus:
                   plink += ranks[link]/n  
            
            newp += d*plink
            diff = max(diff, abs(newp-ranks[page]))
            temp_ranks[page] = newp
        ranks = temp_ranks.copy()

    return ranks
    


if __name__ == "__main__":
    main()
