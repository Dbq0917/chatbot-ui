-- Give file item rows a stable identity based on their occurrence order within
-- the file. Re-ingesting a file updates these rows in place instead of appending
-- another copy of every chunk.

alter table file_items add column if not exists chunk_index integer;

with ranked_file_items as (
  select
    id,
    row_number() over (
      partition by file_id
      order by created_at asc, id asc
    ) - 1 as chunk_index
  from file_items
  where chunk_index is null
)
update file_items
set chunk_index = ranked_file_items.chunk_index
from ranked_file_items
where file_items.id = ranked_file_items.id;

alter table file_items alter column chunk_index set not null;

create unique index if not exists file_items_file_id_chunk_index_key
  on file_items(file_id, chunk_index);

drop function if exists match_file_items_local(vector(384), int, uuid[]);
drop function if exists match_file_items_openai(vector(1536), int, uuid[]);

create or replace function match_file_items_local (
  query_embedding vector(384),
  match_count int DEFAULT null,
  file_ids UUID[] DEFAULT null
) returns table (
  id UUID,
  file_id UUID,
  chunk_index INT,
  content TEXT,
  tokens INT,
  similarity float
)
language plpgsql
as $$
#variable_conflict use_column
begin
  return query
  select
    file_items.id,
    file_items.file_id,
    file_items.chunk_index,
    file_items.content,
    file_items.tokens,
    1 - (file_items.local_embedding <=> query_embedding) as similarity
  from file_items
  where (file_id = ANY(file_ids))
    and file_items.local_embedding is not null
  order by file_items.local_embedding <=> query_embedding
  limit match_count;
end;
$$;

create or replace function match_file_items_openai (
  query_embedding vector(1536),
  match_count int DEFAULT null,
  file_ids UUID[] DEFAULT null
) returns table (
  id UUID,
  file_id UUID,
  chunk_index INT,
  content TEXT,
  tokens INT,
  similarity float
)
language plpgsql
as $$
#variable_conflict use_column
begin
  return query
  select
    file_items.id,
    file_items.file_id,
    file_items.chunk_index,
    file_items.content,
    file_items.tokens,
    1 - (file_items.openai_embedding <=> query_embedding) as similarity
  from file_items
  where (file_id = ANY(file_ids))
    and file_items.openai_embedding is not null
  order by file_items.openai_embedding <=> query_embedding
  limit match_count;
end;
$$;
