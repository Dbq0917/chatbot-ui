import {
  dedupeRetrievedFileItems,
  reconcileFileItems
} from "@/lib/retrieval/reconciliation"
import type {
  ExistingFileItem,
  ReconciledFileItem
} from "@/lib/retrieval/reconciliation"
import type { FileItemChunk } from "@/types"

const fileId = "file-1"
const userId = "user-1"

const toChunk = (content: string): FileItemChunk => ({
  content,
  tokens: content.length
})

const toEmbedding = (content: string) => [content.charCodeAt(0), content.length]

const withStoredRows = (rows: ReconciledFileItem[]): ExistingFileItem[] =>
  rows.map((row, index) => ({
    ...row,
    id: row.id || `file-item-${index}`,
    created_at: `2024-01-01T00:00:0${index}Z`
  }))

describe("retrieval reingest reconciliation", () => {
  it("keeps row count stable, reuses vectors by content, and returns duplicate occurrences separately", async () => {
    const duplicateContent = "Shared reference passage."
    const originalChunks = [
      toChunk("Chapter 1: introduction."),
      toChunk(duplicateContent),
      toChunk(duplicateContent),
      toChunk("Old wording in section 4.")
    ]

    const firstEmbeddingCalls: string[][] = []
    const firstIngest = await reconcileFileItems({
      fileId,
      userId,
      chunks: originalChunks,
      existingFileItems: [],
      embeddingsProvider: "openai",
      generateEmbeddings: async contents => {
        firstEmbeddingCalls.push(contents)
        return contents.map(toEmbedding)
      }
    })

    expect(firstIngest.rows).toHaveLength(originalChunks.length)
    expect(firstEmbeddingCalls).toEqual([
      [
        "Chapter 1: introduction.",
        duplicateContent,
        "Old wording in section 4."
      ]
    ])
    expect(firstIngest.rows[1].openai_embedding).toEqual(
      firstIngest.rows[2].openai_embedding
    )

    const storedRows = withStoredRows(firstIngest.rows)
    const editedChunks = [
      toChunk("Chapter 1: introduction."),
      toChunk(duplicateContent),
      toChunk(duplicateContent),
      toChunk("New wording in section 4.")
    ]

    const reingestEmbeddingCalls: string[][] = []
    const reingest = await reconcileFileItems({
      fileId,
      userId,
      chunks: editedChunks,
      existingFileItems: storedRows,
      embeddingsProvider: "openai",
      generateEmbeddings: async contents => {
        reingestEmbeddingCalls.push(contents)
        return contents.map(toEmbedding)
      }
    })

    expect(reingest.rows).toHaveLength(editedChunks.length)
    expect(reingest.deletedIds).toHaveLength(0)
    expect(reingest.embeddedContents).toEqual(["New wording in section 4."])
    expect(reingestEmbeddingCalls).toEqual([["New wording in section 4."]])
    expect(reingest.rows.reduce((total, row) => total + row.tokens, 0)).toBe(
      editedChunks.reduce((total, chunk) => total + chunk.tokens, 0)
    )
    expect(reingest.rows[3].id).toBe(storedRows[3].id)
    expect(reingest.rows[3].content).toBe("New wording in section 4.")
    expect(reingest.rows[3].openai_embedding).toEqual(
      toEmbedding("New wording in section 4.")
    )
    expect(reingest.rows[3].openai_embedding).not.toEqual(
      storedRows[3].openai_embedding
    )

    const retrievalResults = reingest.rows.map((row, index) => ({
      ...row,
      id: row.id || `reingested-file-item-${index}`,
      file_id: fileId,
      similarity: row.content === "New wording in section 4." ? 1 : 0
    }))

    const newWordingHits = dedupeRetrievedFileItems(
      retrievalResults.filter(result => result.similarity > 0),
      "openai"
    )

    expect(newWordingHits).toHaveLength(1)
    expect(newWordingHits[0].content).toBe("New wording in section 4.")

    const duplicateHits = dedupeRetrievedFileItems(
      retrievalResults.filter(result => result.content === duplicateContent),
      "openai"
    )

    expect(duplicateHits).toHaveLength(2)
    expect(duplicateHits.map(hit => hit.chunk_index)).toEqual([1, 2])
  })

  it("drops rows without a vector for the selected provider", () => {
    const results = [
      {
        id: "file-item-1",
        file_id: fileId,
        chunk_index: 1,
        content: "Embedded content",
        tokens: 10,
        openai_embedding: [1, 0],
        local_embedding: null
      },
      {
        id: "file-item-2",
        file_id: fileId,
        chunk_index: 2,
        content: "Placeholder content",
        tokens: 10,
        openai_embedding: null,
        local_embedding: null
      }
    ]

    expect(dedupeRetrievedFileItems(results, "openai")).toHaveLength(1)
  })

  it("deletes legacy duplicate rows without embedding unchanged content again", async () => {
    const chunks = [
      toChunk("Page 1"),
      toChunk("Page 2"),
      toChunk("Page 3"),
      toChunk("Page 4")
    ]
    const legacyRows: ExistingFileItem[] = [...chunks, ...chunks].map(
      (chunk, index) => ({
        id: `legacy-file-item-${index}`,
        content: chunk.content,
        tokens: chunk.tokens,
        chunk_index: null,
        created_at: `2024-01-01T00:00:${String(index).padStart(2, "0")}Z`,
        openai_embedding: [chunk.content.length, 1],
        local_embedding: null
      })
    )

    let embeddingCalls = 0
    const reingest = await reconcileFileItems({
      fileId,
      userId,
      chunks,
      existingFileItems: legacyRows,
      embeddingsProvider: "openai",
      generateEmbeddings: async contents => {
        embeddingCalls++
        return contents.map(toEmbedding)
      }
    })

    expect(embeddingCalls).toBe(0)
    expect(reingest.rows).toHaveLength(chunks.length)
    expect(reingest.deletedIds).toHaveLength(chunks.length)
    expect(reingest.rows.reduce((total, row) => total + row.tokens, 0)).toBe(
      chunks.reduce((total, chunk) => total + chunk.tokens, 0)
    )
    expect(reingest.rows.map(row => row.content)).toEqual([
      "Page 1",
      "Page 2",
      "Page 3",
      "Page 4"
    ])
  })
})
