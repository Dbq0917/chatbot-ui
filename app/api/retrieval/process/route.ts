import { generateLocalEmbedding } from "@/lib/generate-local-embedding"
import {
  processCSV,
  processJSON,
  processMarkdown,
  processPdf,
  processTxt
} from "@/lib/retrieval/processing"
import { reconcileFileItems } from "@/lib/retrieval/reconciliation"
import type { EmbeddingsProvider } from "@/lib/retrieval/reconciliation"
import { checkApiKey, getServerProfile } from "@/lib/server/server-chat-helpers"
import { Database } from "@/supabase/types"
import { FileItemChunk } from "@/types"
import { createClient } from "@supabase/supabase-js"
import { NextResponse } from "next/server"
import OpenAI from "openai"

export async function POST(req: Request) {
  try {
    const supabaseAdmin = createClient<Database>(
      process.env.NEXT_PUBLIC_SUPABASE_URL!,
      process.env.SUPABASE_SERVICE_ROLE_KEY!
    )

    const profile = await getServerProfile()

    const formData = await req.formData()

    const file_id = formData.get("file_id") as string
    const embeddingsProvider = formData.get(
      "embeddingsProvider"
    ) as EmbeddingsProvider

    const { data: fileMetadata, error: metadataError } = await supabaseAdmin
      .from("files")
      .select("*")
      .eq("id", file_id)
      .single()

    if (metadataError) {
      throw new Error(
        `Failed to retrieve file metadata: ${metadataError.message}`
      )
    }

    if (!fileMetadata) {
      throw new Error("File not found")
    }

    if (fileMetadata.user_id !== profile.user_id) {
      throw new Error("Unauthorized")
    }

    const { data: file, error: fileError } = await supabaseAdmin.storage
      .from("files")
      .download(fileMetadata.file_path)

    if (fileError)
      throw new Error(`Failed to retrieve file: ${fileError.message}`)

    const fileBuffer = Buffer.from(await file.arrayBuffer())
    const blob = new Blob([fileBuffer])
    const fileExtension = fileMetadata.name.split(".").pop()?.toLowerCase()

    if (embeddingsProvider === "openai") {
      try {
        if (profile.use_azure_openai) {
          checkApiKey(profile.azure_openai_api_key, "Azure OpenAI")
        } else {
          checkApiKey(profile.openai_api_key, "OpenAI")
        }
      } catch (error: any) {
        error.message =
          error.message +
          ", make sure it is configured or else use local embeddings"
        throw error
      }
    }

    let chunks: FileItemChunk[] = []

    switch (fileExtension) {
      case "csv":
        chunks = await processCSV(blob)
        break
      case "json":
        chunks = await processJSON(blob)
        break
      case "md":
        chunks = await processMarkdown(blob)
        break
      case "pdf":
        chunks = await processPdf(blob)
        break
      case "txt":
        chunks = await processTxt(blob)
        break
      default:
        return new NextResponse("Unsupported file type", {
          status: 400
        })
    }

    let openai: OpenAI
    if (profile.use_azure_openai) {
      openai = new OpenAI({
        apiKey: profile.azure_openai_api_key || "",
        baseURL: `${profile.azure_openai_endpoint}/openai/deployments/${profile.azure_openai_embeddings_id}`,
        defaultQuery: { "api-version": "2023-12-01-preview" },
        defaultHeaders: { "api-key": profile.azure_openai_api_key }
      })
    } else {
      openai = new OpenAI({
        apiKey: profile.openai_api_key || "",
        organization: profile.openai_organization_id
      })
    }

    const { data: existingFileItems, error: existingFileItemsError } =
      await supabaseAdmin
        .from("file_items")
        .select("*")
        .eq("file_id", file_id)
        .order("chunk_index", { ascending: true })
        .order("created_at", { ascending: true })
        .order("id", { ascending: true })

    if (existingFileItemsError) {
      throw existingFileItemsError
    }

    const generateEmbeddings = async (contents: string[]) => {
      if (contents.length === 0) {
        return []
      }

      if (embeddingsProvider === "openai") {
        const response = await openai.embeddings.create({
          model: "text-embedding-3-small",
          input: contents
        })

        return response.data.map((item: any) => item.embedding)
      }

      return Promise.all(
        contents.map(async content => {
          try {
            return await generateLocalEmbedding(content)
          } catch (error) {
            console.error(
              `Error generating embedding for chunk: ${content}`,
              error
            )

            return null
          }
        })
      )
    }

    const reconciled = await reconcileFileItems({
      fileId: file_id,
      userId: profile.user_id,
      chunks,
      existingFileItems: existingFileItems || [],
      embeddingsProvider,
      generateEmbeddings
    })

    if (reconciled.deletedIds.length > 0) {
      const { error: deleteError } = await supabaseAdmin
        .from("file_items")
        .delete()
        .in("id", reconciled.deletedIds)

      if (deleteError) {
        throw deleteError
      }
    }

    if (reconciled.rows.length > 0) {
      const { error: upsertError } = await supabaseAdmin
        .from("file_items")
        .upsert(reconciled.rows as any, {
          onConflict: "file_id,chunk_index"
        })

      if (upsertError) {
        throw upsertError
      }
    }

    const totalTokens = reconciled.rows.reduce(
      (acc, item) => acc + item.tokens,
      0
    )

    await supabaseAdmin
      .from("files")
      .update({ tokens: totalTokens })
      .eq("id", file_id)

    return new NextResponse("Embed Successful", {
      status: 200
    })
  } catch (error: any) {
    console.log(`Error in retrieval/process: ${error.stack}`)
    const errorMessage = error?.message || "An unexpected error occurred"
    const errorCode = error.status || 500
    return new Response(JSON.stringify({ message: errorMessage }), {
      status: errorCode
    })
  }
}
