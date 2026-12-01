# BrowseComp-Plus corpus tools

Three shell commands, each taking one JSON argument (single-quote it):

  search '{"query": "...", "k": 10}'
      Search the corpus. Returns up to k results, each with a docid, a score and a
      snippet (the head of the document). k is capped at 20.

  get_document '{"docid": "12345", "start_line": 1, "num_lines": 150}'
      Read a window of one document. Long windows are cut; ask for a later
      start_line to continue.

  finish '{"answer": "..."}'
      Record the final answer (written to /app/answer.txt). Keep the answer as short as
      possible -- just the entity, number or phrase asked for. Then submit.
