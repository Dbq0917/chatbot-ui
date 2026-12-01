import type { FileItemChunk } from "@/types"

export type EmbeddingsProvider = "openai" | "local"

export type ExistingFileItem = {
  id: string
  content: string
  tokens: number
  chunk_index?: number | null
  created_at?: string | null
  openai_embedding?: any | null
  local_embedding?: any | null
}

export type ReconciledFileItem = {
  id?: string
  file_id: string
  user_id: string
  chunk_index: number
  content: string
  tokens: number
  openai_embedding: any | null
  local_embedding: any | null
}

export type ReconcileFileItemsParams = {
  fileId: string
  userId: string
  chunks: FileItemChunk[]
  existingFileItems: ExistingFileItem[]
  embeddingsProvider: EmbeddingsProvider
  generateEmbeddings: (contents: string[]) => Promise<any[]>
}

export type ReconcileFileItemsResult = {
  rows: ReconciledFileItem[]
  deletedIds: string[]
  embeddedContents: string[]
}

const hasEmbedding = (embedding: any | null | undefined) =>
  embedding !== null && embedding !== undefined

const getEmbedding = (
  item: ExistingFileItem,
  embeddingsProvider: EmbeddingsProvider
) =>
  embeddingsProvider === "openai" ? item.openai_embedding : item.local_embedding

const compareExistingFileItems = (a: ExistingFileItem, b: ExistingFileItem) => {
  if (typeof a.chunk_index === "number" && typeof b.chunk_index === "number") {
    return a.chunk_index - b.chunk_index
  }

  if (typeof a.chunk_index === "number") {
    return -1
  }

  if (typeof b.chunk_index === "number") {
    return 1
  }

  const aCreatedAt = a.created_at || ""
  const bCreatedAt = b.created_at || ""

  if (aCreatedAt !== bCreatedAt) {
    return aCreatedAt < bCreatedAt ? -1 : 1
  }

  return a.id < b.id ? -1 : a.id > b.id ? 1 : 0
}

export async function reconcileFileItems({
  fileId,
  userId,
  chunks,
  existingFileItems,
  embeddingsProvider,
  generateEmbeddings
}: ReconcileFileItemsParams): Promise<ReconcileFileItemsResult> {
  const orderedExistingFileItems = [...existingFileItems].sort(
    compareExistingFileItems
  )

  const existingByIndex = new Map<number, ExistingFileItem>()
  const deletedIds: string[] = []
  let nextLegacyIndex = 0

  for (const item of orderedExistingFileItems) {
    let chunkIndex = item.chunk_index

    if (typeof chunkIndex !== "number") {
      while (existingByIndex.has(nextLegacyIndex)) {
        nextLegacyIndex++
      }

      chunkIndex = nextLegacyIndex
    }

    nextLegacyIndex = Math.max(nextLegacyIndex, chunkIndex + 1)

    if (existingByIndex.has(chunkIndex)) {
      deletedIds.push(item.id)
      continue
    }

    existingByIndex.set(chunkIndex, item)
  }

  for (const [chunkIndex, item] of existingByIndex) {
    if (chunkIndex < 0 || chunkIndex >= chunks.length) {
      deletedIds.push(item.id)
    }
  }

  const vectorByContent = new Map<string, any>()

  for (const item of orderedExistingFileItems) {
    const embedding = getEmbedding(item, embeddingsProvider)

    if (hasEmbedding(embedding) && !vectorByContent.has(item.content)) {
      vectorByContent.set(item.content, embedding)
    }
  }

  const vectorByChunkIndex = new Map<number, any>()
  const contentsToEmbed = new Set<string>()

  chunks.forEach((chunk, chunkIndex) => {
    const existingItem = existingByIndex.get(chunkIndex)
    const existingEmbedding =
      existingItem?.content === chunk.content
        ? getEmbedding(existingItem, embeddingsProvider)
        : null

    if (hasEmbedding(existingEmbedding)) {
      vectorByChunkIndex.set(chunkIndex, existingEmbedding)
      return
    }

    const sharedEmbedding = vectorByContent.get(chunk.content)

    if (hasEmbedding(sharedEmbedding)) {
      vectorByChunkIndex.set(chunkIndex, sharedEmbedding)
      return
    }

    contentsToEmbed.add(chunk.content)
  })

  const embeddedContents = [...contentsToEmbed]
  const generatedEmbeddings =
    embeddedContents.length > 0
      ? await generateEmbeddings(embeddedContents)
      : []

  const generatedByContent = new Map<string, any>()
  embeddedContents.forEach((content, index) => {
    generatedByContent.set(content, generatedEmbeddings[index] ?? null)
  })

  const rows = chunks.map((chunk, chunkIndex) => {
    const existingItem = existingByIndex.get(chunkIndex)
    const contentUnchanged = existingItem?.content === chunk.content
    const embedding =
      vectorByChunkIndex.get(chunkIndex) ??
      generatedByContent.get(chunk.content) ??
      null

    const row: ReconciledFileItem = {
      file_id: fileId,
      user_id: userId,
      chunk_index: chunkIndex,
      content: chunk.content,
      tokens: chunk.tokens,
      openai_embedding:
        embeddingsProvider === "openai"
          ? embedding
          : contentUnchanged
            ? existingItem?.openai_embedding ?? null
            : null,
      local_embedding:
        embeddingsProvider === "local"
          ? embedding
          : contentUnchanged
            ? existingItem?.local_embedding ?? null
            : null
    }

    if (existingItem) {
      row.id = existingItem.id
    }

    return row
  })

  return {
    rows,
    deletedIds,
    embeddedContents
  }
}

export function dedupeRetrievedFileItems<
  T extends {
    id: string
    file_id?: string | null
    chunk_index?: number | null
    openai_embedding?: any | null
    local_embedding?: any | null
  }
>(items: T[], embeddingsProvider: EmbeddingsProvider): T[] {
  const seenIds = new Set<string>()
  const seenPositions = new Set<string>()
  const dedupedItems: T[] = []

  for (const item of items) {
    if (!item) {
      continue
    }

    const embeddingField =
      embeddingsProvider === "openai" ? "openai_embedding" : "local_embedding"
    const hasEmbeddingField = embeddingField in item
    const embedding = item[embeddingField]

    if (hasEmbeddingField && !hasEmbedding(embedding)) {
      continue
    }

    const positionIdentity =
      item.file_id &&
      item.chunk_index !== null &&
      item.chunk_index !== undefined
        ? `${item.file_id}:${item.chunk_index}`
        : null

    if (
      seenIds.has(item.id) ||
      (positionIdentity !== null && seenPositions.has(positionIdentity))
    ) {
      continue
    }

    seenIds.add(item.id)

    if (positionIdentity !== null) {
      seenPositions.add(positionIdentity)
    }

    dedupedItems.push(item)
  }

  return dedupedItems
}
