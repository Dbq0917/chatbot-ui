import { generateLocalEmbedding } from "@/lib/generate-local-embedding"
import { processDocX } from "@/lib/retrieval/processing"
import { reconcileFileItems } from "@/lib/retrieval/reconciliation"
import type { EmbeddingsProvider } from "@/lib/retrieval/reconciliation"
import { checkApiKey, getServerProfile } from "@/lib/server/server-chat-helpers"
import { Database } from "@/supabase/types"
import { FileItemChunk } from "@/types"
import { createClient } from "@supabase/supabase-js"
import { NextResponse } from "next/server"
import OpenAI from "openai"

export async function POST(req: Request) {
  const json = await req.json()
  const { text, fileId, embeddingsProvider, fileExtension } = json as {
    text: string
    fileId: string
    embeddingsProvider: EmbeddingsProvider
    fileExtension: string
  }

  try {
    const supabaseAdmin = createClient<Database>(
      process.env.NEXT_PUBLIC_SUPABASE_URL!,
      process.env.SUPABASE_SERVICE_ROLE_KEY!
    )

    const profile = await getServerProfile()

    if (embeddingsProvider === "openai") {
      if (profile.use_azure_openai) {
        checkApiKey(profile.azure_openai_api_key, "Azure OpenAI")
      } else {
        checkApiKey(profile.openai_api_key, "OpenAI")
      }
    }

    let chunks: FileItemChunk[] = []

    switch (fileExtension) {
      case "docx":
        chunks = await processDocX(text)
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
        .eq("file_id", fileId)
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
      fileId,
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
      .eq("id", fileId)

    return new NextResponse("Embed Successful", {
      status: 200
    })
  } catch (error: any) {
    console.error(error)
    const errorMessage = error.error?.message || "An unexpected error occurred"
    const errorCode = error.status || 500
    return new Response(JSON.stringify({ message: errorMessage }), {
      status: errorCode
    })
  }
}
