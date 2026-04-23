def retrieve_context(db, query, k=3):
    docs = db.similarity_search(query, k=k)
    return '\n\n'.join([d.page_content for d in docs])