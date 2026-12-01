import { Tables } from "@/supabase/types"
import { ChatPayload, MessageImage } from "@/types"
import { encode } from "gpt-tokenizer"
import { getBase64FromDataURL, getMediaTypeFromDataURL } from "@/lib/utils"

const SOURCES_TRUNCATED_MARKER =
  "[Context truncated: some retrieved sources were removed to fit the context limit.]"
const HISTORY_TRUNCATED_MARKER =
  "[Context truncated: earlier conversation history was removed to fit the context limit.]"

// A coarse, conservative per-image allowance. Vision tokens are model
// specific and not measurable with gpt-tokenizer, so every image is charged
// the same flat cost and therefore participates in the single token budget.
const IMAGE_TOKEN_COST = 1000

const buildBasePrompt = (
  prompt: string,
  profileContext: string,
  workspaceInstructions: string,
  assistant: Tables<"assistants"> | null
) => {
  let fullPrompt = ""

  if (assistant) {
    fullPrompt += `<INJECT ROLE>\nYou are not an AI. You are ${assistant.name}.\n</INJECT ROLE>\n\n`
  }

  fullPrompt += `Today is ${new Date().toLocaleDateString()}.\n\n`

  if (profileContext) {
    fullPrompt += `User Info:\n${profileContext}\n\n`
  }

  if (workspaceInstructions) {
    fullPrompt += `System Instructions:\n${workspaceInstructions}\n\n`
  }

  fullPrompt += `User Instructions:\n${prompt}`

  return fullPrompt
}

export async function buildFinalMessages(
  payload: ChatPayload,
  profile: Tables<"profiles">,
  chatImages: MessageImage[]
) {
  const { chatSettings, workspaceInstructions, assistant } = payload

  const BUILT_PROMPT = buildBasePrompt(
    chatSettings.prompt,
    chatSettings.includeProfileContext ? profile.profile_context || "" : "",
    chatSettings.includeWorkspaceInstructions ? workspaceInstructions : "",
    assistant
  )

  const CHUNK_SIZE = chatSettings.contextLength
  const builtChatMessages = buildChatMessages(payload)
  const sourceSections = buildSourceSections(builtChatMessages)

  const systemMessage = {
    role: "system",
    content: BUILT_PROMPT
  }

  // One ledger for the whole outgoing package: system instructions, long
  // term memory/profile context, retrieval sources and conversation history
  // all draw from the same remaining budget.
  let remainingTokens = CHUNK_SIZE - estimateMessageTokens(systemMessage)

  const sourcesTruncatedMarkerTokens = estimateMessageTokens({
    role: "system",
    content: SOURCES_TRUNCATED_MARKER
  })
  const historyTruncatedMarkerTokens = estimateMessageTokens({
    role: "system",
    content: HISTORY_TRUNCATED_MARKER
  })

  // Markers are charged only when truncation actually happens, so a package
  // that fits without truncation never loses budget to placeholder notes.
  const reserveMarker = (markerTokens: number) => {
    remainingTokens -= markerTokens
  }

  // First trim history against the shared budget, oldest first. The newest
  // message (the current turn, usually a user message plus a pending
  // assistant placeholder) is mandatory and is always preserved, even if it
  // alone exceeds the nominal budget.
  const keptMessages: BuiltChatMessage[] = []
  let droppedHistory = false

  for (let index = builtChatMessages.length - 1; index >= 0; index--) {
    const message = builtChatMessages[index]
    const candidate = toWireMessage(
      message,
      sourceSections.get(message),
      chatImages
    )
    const messageTokens = estimateMessageTokens(candidate)

    if (message.isProtected || messageTokens <= remainingTokens) {
      remainingTokens -= messageTokens
      keptMessages.unshift(message)
      continue
    }

    if (!droppedHistory) {
      reserveMarker(historyTruncatedMarkerTokens)
    }
    droppedHistory = true
  }

  // Sources share the same cap as history. With history settled, trim source
  // sections (oldest message first, then individual sources) until the whole
  // package fits. Sources are always dropped before the latest user message.
  let sourcesTruncated = false

  let packageTokens = keptMessages.reduce(
    (total, keptMessage) =>
      total +
      estimateMessageTokens(
        toWireMessage(keptMessage, sourceSections.get(keptMessage), chatImages)
      ),
    0
  )

  for (const message of keptMessages) {
    const sourceEntry = sourceSections.get(message)

    if (!sourceEntry) {
      continue
    }

    while (sourceEntry.sections.length > 0) {
      if (packageTokens <= remainingTokens) {
        break
      }

      const beforeTokens = estimateMessageTokens(
        toWireMessage(message, sourceEntry, chatImages)
      )
      // Drop the oldest source first; newer, more relevant sources survive.
      sourceEntry.sections.shift()

      if (sourceEntry.sections.length === 0) {
        sourceSections.delete(message)
      }

      const afterTokens = estimateMessageTokens(
        toWireMessage(message, sourceSections.get(message), chatImages)
      )

      packageTokens -= beforeTokens - afterTokens
      if (!sourcesTruncated) {
        reserveMarker(sourcesTruncatedMarkerTokens)
      }
      sourcesTruncated = true
    }

    if (packageTokens <= remainingTokens) {
      break
    }
  }

  const truncationNotes: string[] = []

  if (sourcesTruncated) {
    truncationNotes.push(SOURCES_TRUNCATED_MARKER)
  }

  if (droppedHistory) {
    truncationNotes.push(HISTORY_TRUNCATED_MARKER)
  }

  let finalMessages = keptMessages.map(message =>
    toWireMessage(message, sourceSections.get(message), chatImages)
  )

  const noteMessages = truncationNotes.map(note => ({
    role: "system",
    content: note
  }))

  finalMessages = [...noteMessages, ...finalMessages]

  finalMessages.unshift(systemMessage)

  return finalMessages
}

function countTextTokens(value: unknown): number {
  if (typeof value !== "string" || value.length === 0) {
    return 0
  }

  return encode(value).length
}

// Token accounting for one fully built message. Every part that actually
// leaves on the wire is charged here: text parts, images and tool calls.
// Anything not listed here would otherwise be silently missing from the
// single shared token budget.
function estimateMessageTokens(message: {
  role: string
  content: unknown
  tool_calls?: unknown
  tool_call_id?: unknown
  name?: unknown
}): number {
  let tokens = 4

  tokens += countTextTokens(message.role)
  tokens += countTextTokens(message.tool_call_id)
  tokens += countTextTokens(message.name)

  if (typeof message.content === "string") {
    tokens += countTextTokens(message.content)
  } else if (Array.isArray(message.content)) {
    for (const part of message.content) {
      if (!part || typeof part !== "object") {
        tokens += countTextTokens(String(part))
        continue
      }

      const contentPart = part as Record<string, unknown>

      if (contentPart.type === "image_url") {
        tokens += IMAGE_TOKEN_COST
        continue
      }

      if (typeof contentPart.text === "string") {
        tokens += countTextTokens(contentPart.text)
      }

      if (contentPart.type) {
        tokens += countTextTokens(String(contentPart.type))
      }
    }
  }

  if (Array.isArray(message.tool_calls)) {
    for (const toolCall of message.tool_calls) {
      tokens += countTextTokens(JSON.stringify(toolCall))
    }
  }

  return tokens
}

function resolveImageUrl(path: string, chatImages: MessageImage[]): string {
  if (path.startsWith("data")) {
    return path
  }

  const chatImage = chatImages.find(image => image.path === path)
  return chatImage?.base64 || ""
}

interface BuiltChatMessage {
  role: string
  content: string | unknown[]
  imagePaths: string[]
  sources: Tables<"file_items">[]
  isProtected: boolean
}

// Sources are attached to the message that actually owns them instead of
// being pasted onto the previous message, so reopening a chat never lets the
// model answer a new turn with the previous turn's provenance.
function buildChatMessages(payload: ChatPayload): BuiltChatMessage[] {
  const { chatMessages, chatFileItems, messageFileItems } = payload

  const latestMessageIndex = chatMessages.length - 1
  const latestUserMessageIndex = (() => {
    for (let index = chatMessages.length - 1; index >= 0; index--) {
      if (chatMessages[index].message.role === "user") {
        return index
      }
    }

    return -1
  })()

  // The current turn consists of the latest user message plus any pending
  // assistant placeholder that follows it. Both are mandatory and survive
  // history trimming.
  const protectedMessageIndexes = new Set<number>()

  if (latestUserMessageIndex !== -1) {
    for (
      let index = latestUserMessageIndex;
      index <= latestMessageIndex;
      index++
    ) {
      protectedMessageIndexes.add(index)
    }
  }

  return chatMessages.map((chatMessage, index) => {
    const fileItems = chatMessage.fileItems
      .map(fileItemId =>
        chatFileItems.find(chatFileItem => chatFileItem.id === fileItemId)
      )
      .filter(item => item !== undefined) as Tables<"file_items">[]

    return {
      role: chatMessage.message.role,
      content: chatMessage.message.content,
      imagePaths: chatMessage.message.image_paths,
      sources:
        index === latestUserMessageIndex
          ? // Sources for the current turn follow the latest user message,
            // not the pending assistant placeholder. Newly retrieved sources
            // come first so truncation drops older persisted sources first.
            [...messageFileItems, ...fileItems]
          : fileItems,
      isProtected: protectedMessageIndexes.has(index)
    }
  })
}

function buildSourceSections(
  messages: BuiltChatMessage[]
): Map<BuiltChatMessage, { header: string; sections: string[] }> {
  const sectionsByMessage = new Map<
    BuiltChatMessage,
    { header: string; sections: string[] }
  >()

  for (const message of messages) {
    if (message.sources.length === 0) {
      continue
    }

    const sections = message.sources.map(
      item => `<BEGIN SOURCE>\n${item.content}\n</END SOURCE>`
    )

    sectionsByMessage.set(message, {
      header: `You may use the following sources if needed to answer the user's question. If you don't know the answer, say "I don't know."`,
      sections
    })
  }

  return sectionsByMessage
}

function renderSourceText(
  sourceEntry: { header: string; sections: string[] } | undefined
): string {
  if (!sourceEntry || sourceEntry.sections.length === 0) {
    return ""
  }

  return `${sourceEntry.header}\n\n${sourceEntry.sections.join("\n\n")}`
}

function toWireMessage(
  message: BuiltChatMessage,
  sourceEntry: { header: string; sections: string[] } | undefined,
  chatImages: MessageImage[]
) {
  const sourceText = renderSourceText(sourceEntry)
  const textContent = sourceText
    ? `${message.content}\n\n${sourceText}`
    : message.content

  if (message.imagePaths.length === 0) {
    return {
      role: message.role,
      content: textContent
    }
  }

  return {
    role: message.role,
    content: [
      {
        type: "text",
        text: textContent
      },
      ...message.imagePaths.map(path => ({
        type: "image_url",
        image_url: {
          url: resolveImageUrl(path, chatImages)
        }
      }))
    ]
  }
}

function adaptSingleMessageForGoogleGemini(message: any) {
  let adaptedParts = []

  let rawParts = []
  if (!Array.isArray(message.content)) {
    rawParts.push({ type: "text", text: message.content })
  } else {
    rawParts = message.content
  }

  for (let i = 0; i < rawParts.length; i++) {
    let rawPart = rawParts[i]

    if (rawPart.type == "text") {
      adaptedParts.push({ text: rawPart.text })
    } else if (rawPart.type === "image_url") {
      adaptedParts.push({
        inlineData: {
          data: getBase64FromDataURL(rawPart.image_url.url),
          mimeType: getMediaTypeFromDataURL(rawPart.image_url.url)
        }
      })
    }
  }

  let role = "user"
  if (["user", "system"].includes(message.role)) {
    role = "user"
  } else if (message.role === "assistant") {
    role = "model"
  }

  return {
    role: role,
    parts: adaptedParts
  }
}

function adaptMessagesForGeminiVision(messages: any[]) {
  // Gemini Pro Vision cannot process multiple messages
  // Reformat, using all texts and last visual only

  const basePrompt = messages[0].parts[0].text
  const baseRole = messages[0].role
  const lastMessage = messages[messages.length - 1]
  const visualMessageParts = lastMessage.parts
  let visualQueryMessages = [
    {
      role: "user",
      parts: [
        `${baseRole}:\n${basePrompt}\n\nuser:\n${visualMessageParts[0].text}\n\n`,
        visualMessageParts.slice(1)
      ]
    }
  ]
  return visualQueryMessages
}

export async function adaptMessagesForGoogleGemini(
  payload: ChatPayload,
  messages: any[]
) {
  let geminiMessages = []
  for (let i = 0; i < messages.length; i++) {
    let adaptedMessage = adaptSingleMessageForGoogleGemini(messages[i])
    geminiMessages.push(adaptedMessage)
  }

  if (payload.chatSettings.model === "gemini-pro-vision") {
    geminiMessages = adaptMessagesForGeminiVision(geminiMessages)
  }
  return geminiMessages
}
