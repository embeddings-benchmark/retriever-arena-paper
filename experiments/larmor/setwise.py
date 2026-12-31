"""Setwise ranking by heapsort, as in llm-rankers: find the k best documents by asking for the best of a few at a time."""


def setwise(docs, k=10, children=2):
    """A generator that yields the documents to compare and is sent the index of the best one. Returns the k best
    documents as indices into docs, best first."""
    order = list(range(len(docs)))

    def heapify(n, i):
        while children * i + 1 < n:
            ids = [i, *range(children * i + 1, min(children * (i + 1) + 1, n))]
            best = yield [docs[order[x]] for x in ids]
            largest = ids[best] if 0 <= best < len(ids) else i
            if largest == i:
                return
            order[i], order[largest] = order[largest], order[i]
            i = largest

    n = len(order)
    for i in range(n // children, -1, -1):
        yield from heapify(n, i)
    for found, i in enumerate(range(n - 1, 0, -1), 1):
        order[i], order[0] = order[0], order[i]
        if found == k:
            break
        yield from heapify(i, 0)
    return list(reversed(order))[:k]
